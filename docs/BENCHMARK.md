# Placement Benchmark - run_bench.js

[English](BENCHMARK.md) | [简体中文](BENCHMARK.zh-CN.md)

> Status: **landed 2026-09-09**. Measures how much VRAM residency of C1
> (per-layer dense), C2 (global dense) and the expert pool improves throughput,
> singly or combined, and compares against the stock upstream llama.cpp.
>
> Related: `docs/DENSE_PLACEMENT.md` (`--dense-placement`), `docs/ROUTE_B_GPU_PHASE.md`
> (expert pools / `--expert-pools`), `tools/run_export.js` (same spec model),
> `docs/TEST_FLOW.md`.

## 1. Metrics

`llama-server` reports its own `timings`; the runner reads two numbers:

- **pp** = prompt processing (prefill), `timings.prompt_per_second`.
- **tg** = token generation (decode), `timings.predicted_per_second`.

Two task kinds:

- **single**: request 1 = **cold** (includes cold expert load from disk), then
  `warmup` requests are discarded, then `repeat` requests are measured and the
  **median** is reported. Uses `/completion` with `cache_prompt=false`, so every
  repeat re-prefills the whole prompt.
- **jsonl**: chained multi-turn via `/v1/chat/completions` with
  `cache_prompt=true`. Every turn is one JSONL record + one console line; a
  final summary record carries the aggregate. `prompt_tokens` is that turn's
  **increment** (prefix is reused, visible as `cache_n`), not the cumulative
  context length.

The same methodology drives route B and the stock upstream binary.

## 2. Runner

`tools/run_bench.js` reuses the `run_specs` model/engine/task cartesian product
and `${VAR}` env expansion from `run_export.js`.

```bash
node tools/run_bench.js --models <spec[,...]> --engines <spec[,...]> --tasks <spec[,...]>
                        [--port N] [--health-timeout S] [--out FILE] [--dry-run]
```

- Env: `SM_BENCH_PORT` (default 8994), `SM_BENCH_OUT` (default
  `benchmark/results/bench_<ts>.jsonl`).
- One server process per run (placement is a process-level argument).
- A failed run (health timeout, early exit, request error) is recorded as a
  `FAIL` row and the batch **continues** - this is what makes the matrix
  capacity-aware.
- Every run stores a `server_log_tail` for offload / OOM diagnosis.
- Results are appended line by line, so partial batches survive.

## 3. Spec structure

Four disjoint, orthogonal spec categories (under `tools/run_specs/`):

| Category | Location | Keys |
| :------- | :------- | :--- |
| flavor   | `tools/run_specs/flavors/` | `flavor`, `bin` &#124; `binPath`, `hasExport?` |
| model    | `tools/run_specs/models/`  | `model`, `modelPath`, `modelCtx?`, `draft?`, `pool?` |
| engine   | `tools/run_specs/engines/` | `engine`, `extra?` (pure placement topologies, decoupled from binaries) |
| task     | `tools/run_specs/tasks/`   | `input`, `taskCtx?`, plus single/jsonl/prefill fields below |

### Context negotiation & parameter deduplication
- **Dual-context negotiation**: `effectiveCtx = Math.min(model.modelCtx ?? 4096, task.taskCtx ?? 4096)`. Eliminates context overflow warnings while respecting model training limits.
- **Parameter deduplication**: `-c`, `--fit`, `--temp` are deduplicated cleanly across runner base flags and engine specs.
- **Conditional export**: `--export-dir` is passed ONLY when `flavor.hasExport === true` AND task is a prefill evaluation (`feed.type === 'prefill'`). Chat and generation tasks never pass `--export-dir`, avoiding export buffer synchronization overhead.

Engine = placement arguments:
- route B: `extra = ["--expert-backend","--expert-pools","RAM:${pool}[,Vulkan0:N]","--dense-placement","C1:<dev>,C2:<dev>"]`
- stock: `extra = ["--n-gpu-layers","<N>"]`

Task fields:
- single: `prompt` | `promptFile`, `promptRepeat?`, `nPredict?`, `warmup?`,
  `repeat?`, `ctx?`, `threads?`
- jsonl: `feed:{type:"jsonl", path, maxTurns}`, `nPredict?`, `ctx?`, `threads?`
- prefill: `feed:{type:"prefill", path?, tokens?}`, `nPredict?`, `ctx?`, `threads?`.
  `path` is a JSON array of chat messages; it is flattened to plain text and sent
  via `/completion` (model-agnostic, so tool-call templates do not break it).
  `tokens` is a synthetic-filler fallback. `ctx` auto-sizes to fit the prompt
  unless set; capped by `modelCtx`.

## 4. Placement matrix (`tools/run_specs/engines/`)

All route-B engine specs strictly define placement topology; `${pool}` comes from the model spec. Target binary is selected via `--flavor <name>` (e.g. `StreamMoE`, `StreamMoE_dump`).

| Spec                   | `--dense-placement`     | `--expert-pools`           |
| :--------------------- | :---------------------- | :------------------------- |
| `place-cpu.json`       | `C1:RAM,C2:RAM`         | `RAM:${pool}`              |
| `place-c1.json`        | `C1:Vulkan0,C2:RAM`     | `RAM:${pool}`              |
| `place-c2.json`        | `C1:RAM,C2:Vulkan0`     | `RAM:${pool}`              |
| `place-exp2.json`      | `C1:RAM,C2:RAM`         | `RAM:${pool},Vulkan0:2048` |
| `place-exp5.json`      | `C1:RAM,C2:RAM`         | `RAM:${pool},Vulkan0:5120` |
| `place-c1-exp2.json`   | `C1:Vulkan0,C2:RAM`     | `RAM:${pool},Vulkan0:2048` |
| `place-c2-exp2.json`   | `C1:RAM,C2:Vulkan0`     | `RAM:${pool},Vulkan0:2048` |
| `place-c1c2.json`      | `C1:Vulkan0,C2:Vulkan0` | `RAM:${pool}`              |
| `place-c1c2-exp2.json` | `C1:Vulkan0,C2:Vulkan0` | `RAM:${pool},Vulkan0:2048` |
| `place-c1c2-exp1.json` | `C1:Vulkan0,C2:Vulkan0` | `RAM:${pool},Vulkan0:1024` |
| `place-c2-exp5.json`   | `C1:RAM,C2:Vulkan0`     | `RAM:${pool},Vulkan0:5120` |
| `place-c1c2-exp5.json` | `C1:Vulkan0,C2:Vulkan0` | `RAM:${pool},Vulkan0:5120` |

Stock upstream: `stock-cpu.json` (`-ngl 0`), `stock-vulkan.json` (`-ngl 99`),
both via `binPath: ${SM_UPSTREAM_BIN}`.

Tasks: `bench.json` (~1k-token prompt), `bench_long.json` (~4k via
`promptRepeat`), the existing `en.json` / `cn.json` multi-turn sets, and the
prefill tasks `prefill10000.json` (full chat snapshot, ~9-10k) and
`prefill3000.json` (~3k slice of the same snapshot, fits olmoe's 4096 ctx).

## 5. Private env (machine paths stay out of the repo)

`private/` is gitignored. `private/env.bat` sets model paths,
`SM_UPSTREAM_BIN` (stock Vulkan build), `SM_PREFILL_10K` (the ~10.4k-token chat
snapshot for `prefill10000`) and `SM_BENCH_OUT`; `private/bench.bat` loads it and
calls the runner. The committed template is `scripts/sm_env.example.bat`.

## 6. Result schema (`benchmark/results/*.jsonl`, gitignored)

- single: `{kind:"single", cold, warmup[], steady[], median:{prompt_n,prompt_tps,decode_tps}, server_log_tail}`
- jsonl: one `{kind:"turn", turn, prompt_tokens, prompt_tps, decode_tps, gen_n, cache_n}`
  per turn, then `{kind:"summary", turns, total_prompt_tokens, total_gen_tokens,
avg_decode_tps, median_decode_tps, avg_prompt_tps, server_log_tail}`

## 7. Examples

```bat
rem stock GPU vs CPU on olmoe
private\bench.bat --models tools\run_specs\models\olmoe.json ^
  --engines tools\run_specs\engines\stock-cpu.json,tools\run_specs\engines\stock-vulkan.json ^
  --tasks tools\run_specs\tasks\bench.json

rem gemma placement: all-CPU baseline vs C1+C2+2G experts in VRAM
private\bench.bat --models tools\run_specs\models\gemma.json ^
  --engines tools\run_specs\engines\place-cpu.json,tools\run_specs\engines\place-c1c2-exp2.json ^
  --tasks tools\run_specs\tasks\bench_long.json
```

## 8. Notes and early findings

- RX590 8GB (~7GB usable): gemma C1+C2 = 2.46GB fits; deepseek C1 = 9.9GB does
  not, so `C1:Vulkan0` rows are expected to `FAIL` (recorded, batch continues).
  Run dense rows on gemma and C2/expert rows on deepseek.
- Dense on a GPU re-enables `op_offload` (~1.3GB Vulkan compute buffer); that
  counts against the same VRAM budget as the expert pool.
- 2026-09-09 smoke (olmoe, 8-token decode): stock CPU 52.5 tg vs stock Vulkan
  43.5 tg. `-lv 4` confirmed `offloaded 17/17 layers to GPU` (3961 MiB on
  Vulkan0), so the GPU path is real; a tiny decode is launch-overhead bound.
  Use `bench.json` / `bench_long.json` for representative numbers.
- **`llama-server` `--cache-ram` budget**: upstream `llama-server` defaults to
  `--cache-ram 8192` (8 GiB host RAM prompt cache, allocated lazily). It has no
  impact on single-session / single-prompt benchmarks, but in memory-constrained
  multi-session runs you should pass `--cache-ram 0` (or a small MiB cap) so
  cached snapshots do not grow by up to 8 GiB outside `--expert-pools`.

## 9. Findings log

### 2026-09-09 - olmoe (1B-7B), en.json 10 turns, RX590 8GB

Average over 10 turns (tg = decode tok/s, pp = prefill tok/s):

| engine          |            tg |            pp | placement                              |
| :-------------- | ------------: | ------------: | :------------------------------------- |
| stock-cpu       |         42.38 |         102.3 | upstream, CPU                          |
| stock-vulkan    |         41.32 |         221.9 | upstream, all layers Vulkan0           |
| place-cpu       |         40.00 |         171.5 | route B baseline (dense + experts RAM) |
| place-c2        | 36.87 / 36.54 | 143.7 / 144.6 | C2 on Vulkan0 (run twice)              |
| place-c1        |         19.50 |         188.4 | C1 on Vulkan0                          |
| place-c1c2      |         20.26 |         195.8 | C1+C2 on Vulkan0                       |
| place-exp2      |         27.03 |         101.3 | experts 2G VRAM                        |
| place-exp5      |         25.42 |         140.9 | experts 5G VRAM                        |
| place-c2-exp2   |         28.00 |         101.0 | C2 + 2G experts                        |
| place-c2-exp5   |         26.21 |         145.8 | C2 + 5G experts                        |
| place-c1-exp2   |         16.69 |         111.4 | C1 + 2G experts                        |
| place-c1c2-exp1 |         17.77 |         143.5 | C1+C2 + 1G experts                     |
| place-c1c2-exp2 |         17.12 |         109.1 | C1+C2 + 2G experts                     |
| place-c1c2-exp5 |         16.39 |         160.5 | C1+C2 + 5G experts                     |

Tentative reading (NOT a conclusion):

- **Prefill clearly benefits from the GPU**: stock 102 -> 222 pp, C1+C2 196 pp.
- **Decode does not on this model**: the RX590 is at/below the 16-thread CPU
  (stock 41.3 vs 42.4), and both C1-on-VRAM and expert-pool-on-VRAM show large
  decode losses (C1 40 -> ~20; experts 40 -> 25-27; combined 40 -> 16-17).
- Suspected causes: GPU decode is not faster for a 1B-active model, plus
  cross-device/sync/move overhead in the route B VRAM pool path; dense C1 on a
  GPU re-enables `op_offload`.
- **Next: re-test with gemma** (larger dense + heavier experts, C1+C2 fit in
  VRAM) before drawing any conclusion.

### 2026-10-26 - where decode time goes (TMR + Vulkan launch probe, RX590)

Method: `StreamMoE_dump_dbg` (`STREAM_MOE_TEMP`) with `STREAM_MOE_TMR=1`,
`STREAM_MOE_TIER2_DEBUG=1`, `STREAM_MOE_TMP_PREWARM=1`; olmoe, `-p hi -n 24`,
16 threads. TEMP-gated timers: `eval` (whole delegate call), `head`,
`dense_tail`, `fused_tail_head` (per call, decode bucket).

Per-token decomposition (ms, 23 decode tokens, 16 layers):

| config | eval | head | fused tail+head | MoE closure (burst) | of which `tail_sync` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| place-cpu | 20.6 | 0.4 | 5.5 (15 x 0.37) | 12.7 (16 x 0.79) | - |
| place-c1 (C1 on GPU) | 75.7 | 2.7 | 49.3 (15 x 3.29) | 21.2 (16 x 1.33) | - |
| place-exp5 (experts on GPU) | 60.0 | 1.1 | 19.4 (15 x 1.29) | 37.3 (16 x 2.33) | 31.6 (16 x 1.98) |
| place-c1c2-exp5 | 80.8 | 40.8 (16 x 2.55) | - (Tier-2 fuses tail) | 40.1 (16 x 2.50) | 31.6 |

Launch probe (`diagnostics/vk_launch_probe.cpp`,
`build.bat harness StreamMoE vk_launch_probe`, graph = N small F32 adds):

| N nodes in one graph | Vulkan0 (ms) | CPU (ms) |
| ---: | ---: | ---: |
| 1 | 0.20 | 0.003 |
| 8 | 0.51 | 0.010 |
| 38 | 2.13 | 0.039 |
| 76 | 4.02 | 0.077 |
| 38 ops as 38 one-node graphs | 6.65 | 0.363 |
| async enqueue only (38 nodes) | 0.42 | 0.28 |

Reading:

- One Vulkan graph submission costs **~0.17 ms + ~51 us per node** on this
  driver; splitting 38 ops into 38 submissions costs 3.1x (6.65 vs 2.13 ms).
- Route-B runs 2 device graphs per layer (head ~46 nodes; MoE+tail ~35-60).
  At ~51 us/node that is 2.5-3.3 ms per graph, which is exactly what the TMR
  buckets show. The software structure is not the bottleneck - the per-node
  dispatch is.
- Stock-vulkan's 41 t/s is also dispatch-bound here (~11 us/node enqueue), so
  the RX590 Vulkan ceiling for this model is roughly 20-40 t/s even with zero
  host breaks.
- Consequence: on this GPU, decode is faster on the CPU (place-cpu 39 t/s) for a
  1B-active model; GPU placement pays off for prefill (pp 383.6 at
  c1c2-exp5 vs 177.8 on CPU) but not for decode.
- A P100/CUDA target must be measured with the same probe before optimizing the
  break structure: at ~3 us/node the current 2 graphs/layer cost ~0.3 ms and the
  streaming design is fine; if it is still tens of us, per-(layer, stage) CUDA
  graph capture/replay is the structural answer.
- Relay batches (`dispatch_relay_batch`, TMR `relay`): place-c1 0.133 ms/batch x
  33/token = **4.4 ms/token** (6% of 74.3); place-c1c2-exp5 0.009 ms/batch = 0.14
  ms/token (same-device, no relays). Relay syncs matter only for cross-device
  dense placement, not for the VRAM-pool path.
