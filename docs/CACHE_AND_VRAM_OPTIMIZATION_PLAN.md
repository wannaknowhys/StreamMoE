# StreamMoE Cache Policy, VRAM Capacity & Prefill Optimization Plan

> Created: 2026-12-11  
> Baseline Hardware: Single `Tesla P100-PCIE-16GB` (PCIe Gen3 x16, ~8.3 GB/s H2D), `127.91 GB` RAM, `Qwen4-35B-A3B UD-Q4_K_XL` (41 MoE layers x 256 experts = 10,496 experts, ~2.0 MB/expert).  
> Reference Trace: `temp/qwen4_ids.bin` (`50.3 MB`, full 28-step DSH session `session-6241b555-fd7a-4465-b9b8-834e868f1c62`, 14K -> 69K context, `209K+` layer records).

## 1. Root-Cause Findings (Verified from Code & Telemetry)

### 1.1 Why VRAM Hit Rate Was Stuck Near Random (~54%)
1. **No reactive hit-driven RAM->VRAM promotion**: `scheduler.cpp` only promotes via speculative `maybe_prefetch_ahead` (Path A).
2. **Aggressive `promo_scale` amortization penalty (`scheduler.cpp:2076`)**: From live `~/.stream_moe/hw_profile.json` (`CUDA0`: `8.13 us/MB` bw, `120.8 us/MB` H2D; `CPU`: `26.46 us/MB` bw), a 2 MB decode expert has `net_save ~ 61 us` vs `0.5 * t_dma ~ 121 us`, giving `promo_scale ~ 0.40`. This treats every promotion as single-use and suppresses residency convergence.
3. **Short decay half-life + cross-layer normalization distortion (`expert_stats.cpp`)**: `ema_scores_` half-life is ~2 tokens (`0.70`), `adaptive_scores_` half-life is ~64 tokens (`0.989228`), and `get_combined_prob` divides by a **global** `max_adaptive_score_` across all layers.
4. **Markov scale mismatch**: `score_next_layer_markov` returns unnormalized raw count sums while `alloc_or_evict` compares `[0, 1]` probabilities.

### 1.2 Offline Trace Simulation Results (`temp/qwen4_ids.bin`)
- **ubatch mix**: With `--draft-mtp`, decode runs mostly as `n_t = 4` (`avg n_active = 20.6/256`); prefill runs as `n_t = 128` (`avg n_active = 150.6/256`, strongly skewed to the same hot experts).
- **Do NOT freeze Prefill**: Freezing Prefill drops Prefill hit rate by `-24.5%` (`89.5% -> 65.0%`).
- **Target policy (`Decayed-LFU`, `hl = 1024-2048` tokens, `margin = 1.10-1.15`, reactive promotion)**:
  - At `55%` VRAM: **`90.5%` overall / `93.8%` Decode+Verify / `89.5%` Prefill**, PCIe move/hit **`0.13%-0.24%`** (matches Strata `89-97% + 0.1-0.3% PCIe`).
  - At `40%` VRAM (RTX 3060 12GB class): **`81.4%` overall / `86.5%` Decode+Verify**.
  - Constrained RAM (`25-35%` exclusive L2) cuts SSD reads by **75-80%** vs `RAM = 0`.

### 1.3 VRAM Footprint & CUDA Intermediate Buffer Audit
- **Compact interval reuse is ALREADY ON** (`route_b_chain.cpp:656, 766`): `carryN` and per-layer `scratch` use `pack_interval()` by default and reuse across layers (`max(layer)`). Intermediate compute buffers are NOT the VRAM bottleneck.
- **Where VRAM actually went** (`14,451 / 16,384 MiB` used, `1,837 MiB` free):
  - `--expert-pools CUDA0:7168` (`7.0 GiB`, conservative — `1.8 GiB` left unused).
  - `--dense-placement C1:CUDA0,C2:CUDA0,KV:RAM`: `C2` (`token_embd`, `output`/`lm_head`, `output_norm`, `rope_freqs`) sits in VRAM (~1.5-2.5 GiB on Qwen4) despite running only once per step.

---

## 2. Step-by-Step Optimization Checklist

### Phase 1: VRAM Expert Cache Policy (Highest ROI, Code Change)
- [x] **1.1 Add per-layer long-horizon Decayed-LFU score in `expert_stats.cpp`**
  - Half-life ~`1024-2048` tokens (periodic/lazy decay, O(1) amortized), tracked cleanly alongside existing stats.
  - Remove global `max_adaptive_score_` distortion; keep scores comparable across layers for global pool allocation.
- [x] **1.2 Add reactive hit-driven RAM->VRAM promotion in `scheduler.cpp`**
  - Triggered on RAM-hit / telemetry batches for all `n_t` (both Prefill and Decode+Verify).
  - Use admission hysteresis (`cand_score > victim_score * 1.12`) and rate-limited async H2D moves so steady-state PCIe move rate stays `< 0.3%`.
  - Decouple residency/eviction (Decayed-LFU + Recency tie-break) from short-horizon `L -> L+1` Markov prefetch.
  - Remove/relax single-use `promo_scale` penalty and `0.88` artificial GPU share cap when VRAM slots are available for hot residents.
- [x] **1.3 Re-benchmark 28-step DSH replay (`temp/replay_dsh_dump.py`)** — Done (`1774.5s` vs `1853.6s` baseline, `-79.1s`; decode `tg` `18.05 -> 20.07 t/s` `+11.2%`, last-10 `tg` `17.44 -> 19.64 t/s` `+12.6%`; `CUDA0` hit `66.59%` avg / `82.6%` on step 28; prompt flat at `58.27 t/s` with `200.88s` disk stalls due to NINE replication in `RAM:14336`)
  - Verify `CUDA0` hit rate jumps from `~54%` to `85-95%` and compare wall time / prefill t/s / decode t/s against baseline (`1853.6s`).

### Phase 2: Maximize VRAM Expert Pool (`C2:RAM` + Tighter `CUDA0` Pool)
- [x] **2.1 Test `--dense-placement C1:CUDA0,C2:RAM,KV:RAM`** — Done (freed `905 MiB` VRAM: `14451 -> 13546 MiB` at `CUDA0:7168`; 13K steady prefill `87.95 t/s`, 384-tok decode `23.29 t/s`, `pin=100.0%`)
  - Measure exact VRAM freed by moving `C2` (`token_embd` + `lm_head`) to RAM and verify Decode/Prefill latency impact.
- [x] **2.2 Scale `--expert-pools CUDA0:<MiB>` up toward P100 ceiling (~`10240-11264 MiB`, ~50-55% experts)** — Done (`CUDA0:9216` is P100 1M-ctx ceiling at `15807 MiB` peak / `481 MiB` free; `CUDA0` hit jumped `58.4% -> 71.6%`, 13K prefill `87.95 -> 89.97 t/s`; also verified `--ple-cache direct` matches native PLE on prefill `89.97 vs 90.12 t/s` while saving ~10.7 GB RAM & faster warmup/decode)
  - Measure hit rate and decode speed gain vs `CUDA0:7168`.

### Phase 3: Prefill Batch Sizing (`-b` / `-ub` Sweep)
- [x] **3.1 Benchmark `-ub 128` vs `-ub 256` vs `-ub 512` (with `-b 512 / 1024 / 2048`)** — Done (`CUDA0:6144,RAM:16384,C2:RAM,ple-cache direct`, 11.7K steady prefill): `-ub 128` `87.29 t/s` (`12.7 GB` VRAM), `-ub 256` `95.61 t/s` (`+9.5%`, `14.2 GB`), `-ub 512` `96.67 t/s` (`+10.7%`, warmup `+17.5%`, CUDA compute buffer already spills to host), `-ub 1024` OOM crash (`15.3 GB` idle), `-ub 2048` full fallback (`55.26 t/s`), `-ub 4096` OOM (`22.8 GB` CUDA + `103.8 GB` `STREAMMOE_HOST` compute buffer!)
  - Measure Prefill t/s gain (more tokens amortized per active expert weight read) and `route_b_chain` scratch VRAM delta.
- [x] **3.2 Fix QSA `LIGHTNING_INDEXER` / `TOP_K_MASK` device anchoring & fail-fast on arena OOM (`route_b_chain.cpp`)** — Done: `CUDA0` arena at `-ub 4096, -c 1048576` dropped `8.4x` (`22,822 MiB -> 2,703 MiB` Main, `2,130 MiB` Draft `L40`), `0` OOMs and `0/0` graph reallocs across `-ub 512 / 1024 / 2048 / 4096` (`91.62 -> 75.60 -> 50.42 -> 25.70 t/s` steady prefill).
- [x] **3.3 [Task A] Profile & root-cause `O(ub^2)` prefill slowdown (`-ub 512 -> 1024 -> 2048 -> 4096`)** — Done (`src/backend/minigraph_exec.cpp`):
  - Root cause: `build_scatter_plan()` ($O(n_t^3)$ arithmetic-run greedy search across ~16 rounds/layer) took `81,802.5 ms` (`65.6%` of 124.7s prefill at `nt=3685`) and emitted `104,157` `GGML_OP_ACC` graph nodes (`18,075.2 ms` CPU OpenMP overhead), plus $O(|\text{pins}|)$ `pin_slot()` linear scan inside `n_active * width`.
  - Fix: replaced per-round scatter with $O(n_{\text{active}} \log n_{\text{active}})$ ascending sort + host C++ scatter-add for CPU rounds, `GGML_OP_GET_ROWS + ADD_INPLACE + SET_ROWS` (3 ops/round, or 1 `ADD_INPLACE` when `tok_full`) on `SET_ROWS`-capable GPU backends, and $O(1)$ `slot_by_exp[]` table.
  - Verified (`-c 1048576 -np 2`, `CUDA0:6144,RAM:16384`, 4,609-tok steady): `moe_build` `81,802.5 -> 3,178.9 ms` (`25.7x`), CPU graph nodes `104,157 -> 3,536` (`29.5x`); steady prefill `ub=512: 106.94 t/s`, `ub=1024: 116.92 t/s` (`+54.7%`), `ub=2048: 120.82 t/s` (`2.40x`), `ub=4096: 112.72 t/s` (`4.39x`).
- [x] **3.4 [Task B] Audit & eliminate unnecessary `CUDA0` `xfer` overhead at `-ub 4096` (`1,098 MiB` Main / `1,258 MiB` Draft)** — Done (`src/backend/route_b_chain.cpp`):
  - Root cause: QSA `kpool_cache.gather_key_gate` (`GGML_OP_GET_ROWS` from KV cache on `CPU(host)`, `1,024 MiB` at `n_kv=1M`) ran its pooling mini-chain (`CONT -> ADDx3 -> SCALE -> RMS_NORM -> MUL -> ROPE`) on `CUDA0` before `SET_ROWS` scattered `256 MiB` back to `CPU(host)`, wasting `~1.5 GiB` VRAM per model.
  - Fix: `kv_gather_chain` keeps KV-sourced `GET_ROWS` (excluding `USAGE_WEIGHTS` such as `C2:RAM` `token_embd`) and downstream pooling ops on the KV device (`CPU(host)`).
  - Verified (`-c 1048576 -ub 4096`): `CUDA0` arena `need` dropped `2,703 -> 1,829 MiB` Main (`-874 MiB`) and `2,132 -> 936 MiB` Draft `L40` (`-1,196 MiB`, total `-2.02 GiB`); `CUDA0:6144` now runs cleanly at `-ub 4096` (`11,365 MiB` idle / `14,343 MiB` peak, `2.0 GiB` headroom on 16 GiB P100) and saves `2.4–2.9 GiB` peak VRAM across `ub=512..2048`.
- [x] **3.5 [Task C] Eliminate MoE dispatch, CPU-round allocation, and mixed-fold PCIe overhead (`mix_split.cpp`, `minigraph_exec.cpp`)** — Done (`build.bat llamalibs StreamMoE` exit 0, coherent output `'The capital of France is Paris.'`): `128K KV:CUDA0` steady prefill `224.63 -> 324.45 t/s` (`+44.4%`, peak VRAM `15,595 MiB`), `1M KV:RAM ub=2048` `120.82 -> 187.76 t/s` (`+55.4%`, peak `10,918 MiB`), `1M KV:RAM ub=4096` `112.72 -> 201.07 t/s` (`+78.4%`, peak `13,152 MiB`, `ub=4096` now beats `ub=2048`)
  - Fix 1 (`mix_split.cpp`): remove dead `order` sort and `ks_of` vector-of-vectors (`~327K` heap allocs/ubatch at `ub=4096`); use flat `hit_count` + `ks_flat` and reused `active`/`bucket`.
  - Fix 2 (`minigraph_exec.cpp` `bucket_source_leaf`): cache per-layer D2H host copies of GPU-resident source leaves (`cur`) in `chain_ctx_t` so CPU rounds copy `cur` once per layer instead of 8x (`10.7 GB -> 1.34 GB` PCIe D2H at `ub=4096`).
  - Fix 3 (`minigraph_exec.cpp` `bind_owned`): 64-byte-aligned bump-allocate CPU-round temporaries out of pre-sized `exec_scratch_t::f32` (falling back to `ggml_backend_buft_alloc_buffer` only on overflow) instead of per-tensor `VirtualAlloc`/free.
  - Fix 4 (`minigraph_exec.cpp`): replace `std::vector<float> zeros(acc_sz, 0.0f)` + `ggml_backend_tensor_set` with `ggml_backend_tensor_memset(t.acc, 0, 0, acc_bytes)`.
  - Fix 5 (`minigraph_exec.cpp`): skip `std::sort` on `sp_order` when `b.t_round` is already sorted; on mixed single-GPU + CPU layers with contiguous same-device `moe_out`, upload `c.acc_d` directly to `moe_out` and run 1-node GPU `ggml_add_inplace(moe_out, t.acc)` instead of D2H `t.acc` + host `layer_fold` + H2D `moe_out`.
- [x] **3.6 [Task D] 3-in-1 Shared Device Scratch Arena (`route_b_chain.cpp`, `moe_backend.cpp`, `minigraph_exec.cpp`)** — Done (`build.bat llamalibs StreamMoE` exit 0, 4-model matrix all coherent & 0 OOM): `Qwen4 128K KV:CUDA0 + MTP` now runs `CUDA0:8192` cleanly (`idle=14,035 / peak=15,673 MiB`, previously OOM at `8192` and `15,933 MiB` at `7168` -> `~1.28 GiB` net VRAM saved; steady `306.19 t/s`, decode `18.90 t/s`, `acc=89/112`); `OLMoE` (`peak +34 MiB`, `tg=65.66 t/s`), `Gemma4-26B` (`peak +97 MiB`), and `DeepSeek-V4-Flash` (`CUDA0:2048,RAM:71680`, `idle=14,834 / peak=14,862 MiB`, `peak +28 MiB`, `hi_2 tg=3.01 t/s` with `CUDA0:16.6%` hits from `1.45%` experts)
  - Share one per-device CUDA scratch buffer across Main `route_b_chain` and Draft (`L40`) `route_b_chain` (with generation-checked rebind on `route_b_begin_ubatch()` for `graph_reuse` safety).
  - Carve `minigraph_exec` MoE `t.arena` out of the unused tail of `route_b_chain`'s `scratch` window `[off_scratch + align128(lb), off_scratch + scratch_size)` when it fits, and share fallback MoE `arena`/`stage` across Main & Draft by physical `ggml_backend_dev_t`.
  - Frees ~`1.5-2.6 GiB` VRAM without lowering `-ub`, allowing `CUDA0` expert pool expansion toward `9.5-10.5 GiB`.
- [x] **3.7 Collapse `mix_split` ~11.4 rounds/layer into 2 rounds/layer (1 GPU + 1 CPU)** — Done (`minigraph_exec.cpp`, `build.bat llamalibs StreamMoE` exit 0; Device pool coalesced per-token with width rounded to `ggml-cuda` `mm_ids_helper` fast-path `{2,4,6,8,10,16,32}` and unused slots padded with `id=-1`, avoiding `mm_ids_helper<0>` 1/32-warp cliff & preserving `dedup_bcast=true`; CPU pool flattened to `width=1` with zero-copy `append_expert_fold` + direct C++ scatter-add): `Qwen4 128K KV:CUDA0 + MTP CUDA0:8192` rounds `10.65 -> 1.98/L`, steady prefill `306.19 -> 421.80 t/s` (**`+37.8%`**, `91.7%` of Strata!), warmup `203.43 -> 248.29 t/s` (`+22.1%`), decode `tg 18.90 -> 22.26 t/s` (**`+17.8%`**, `acc=90/108`), `pp 269.72 -> 321.04 t/s` (`+19.0%`), peak VRAM `15,673 -> 15,129 MiB` (**`-544 MiB`**); `Qwen4 1M -np 2 KV:RAM CUDA0:6144` peak VRAM `ub=2048` `10,918 -> 10,410 MiB` (`-508 MiB`, `181.95 t/s`), `ub=4096` `13,152 -> 12,145 MiB` (**`-1,007 MiB`**, `191.04 t/s`); `OLMoE` (`pp512=454.10 t/s`, `1.87/L`) & `Gemma-4-26B` (`pp1024=207.51 t/s`, `1.72/L`) coherent.
  - Replace rectangle-peeling (`w x n_active` multi-round loop) with single-round flat/padded or grouped dispatch per pool (1 GPU round + 1 CPU round per layer) to cut `MUL_MAT_ID` launches, `cur` gathers, and `SET_ROWS` scatters by ~5-6x.
- [x] **3.8 Decode / MTP Verify fast-path (`n_t <= 8`)** — Done (`minigraph_exec.cpp`, `build.bat llamalibs StreamMoE` exit 0): fixed `c.acc_d` over-zeroing bug (was zeroing full `16-32 MiB` prefill capacity on every decode layer instead of `acc_bytes` and now skips completely on `single_dev_target`/`direct_out`), reduced decode `t.gf` capacity `4096 -> 512`, reused `thread_local` scratch buffers + stack `pool_rcnt[16]` in coalescing, and eliminated 2 redundant CUDA syncs per mixed layer via async `tensor_set_async` + `graph_compute_async` in `gpu_folded`. With `C1:CUDA0,C2:CUDA0,KV:CUDA0` (`CUDA0:8192`, `idle=14,775 / peak=15,870 MiB`): `Qwen4 128K + MTP` steady prefill **`452.84 t/s`** (`98.4%` of Strata!), decode **`25.75 t/s`** (post-prefill) / **`26.82 t/s`** (warm turn2, **`~30.2 t/s`** ex-SSD-stall, **`+42%`** vs 3.6 `18.90 t/s`). `Qwen4 1M -np 2 KV:RAM` bumped `CUDA0:6144 -> 7168`: `ub=2048` `187.48 t/s` (`peak=11,429 MiB`), `ub=4096` **`203.60 t/s`** (`peak=13,165 MiB`).
  - Skip CPU wake and `c.acc_d` zeroing on `single_dev_target` layers; reuse fixed-topology decode minigraphs (updating pointers/indices in place instead of per-layer `ggml_init` + graph rebuild) and reduce redundant host-side `ggml_backend_synchronize` across consecutive GPU-only layers.
- [x] **3.9 Faster cold-start / dynamic hot-expert RAM->VRAM promotion convergence** — Done (`scheduler.cpp`): (1) fixed `alloc_or_evict` `last == 0` guard so it only protects genuinely prefetched slots (`prefetched_slot_[s] == 1`) instead of pinning cold unused `.est` warmup experts (`lfu == 0`) in VRAM forever; (2) fixed `maybe_prefetch_ahead` Path A hysteresis rejection (`break -> continue`) since `top_e[]` is ranked by Markov `p_use` rather than LFU; (3) raised reactive promotion caps (`MAX_REACTIVE_IF 8 -> 12`, `per_layer_cap 8/4 -> 12/8`) while keeping `admit_margin = 1.12`. `CUDA0` hit rate on `Qwen4 128K` (`CUDA0:8192`) converges to **`89.2%`** by turn 2 (`82.2%` on turn 1).
  - Relax H2D promotion rate cap during cold-start / burst windows while keeping steady-state PCIe move rate `< 0.3%`, so `CUDA0` hit rate converges rapidly to the `85-92%` steady ceiling instead of lingering at `~43%` on short sessions.

### Phase 4: Constrained-RAM / Multi-Tier & Cleanup
- [x] **4.1 Verify exclusive VRAM -> RAM demotion & admission filter under limited RAM (`RAM` < remaining experts)**
  - Converted `Qwen4-35B-A3B-UD-Q4_K_XL` to single-file GGUF v3 (`33.75 GiB`, `42.0s`) and ran the full 28-step DSH 66K replay with `CUDA0:8192,RAM:6144` (`14 GB` total pool = `68.5%` of `20.4 GB` experts): completed in **`942.8s`** (`1.88x` faster than Task 1.3 `1774.5s` despite `<50%` RAM), holding **`94.40%` pin hit rate** (`CUDA0: 78.7%` avg / `86.5%` step 28, `RAM: 15.7%`), `23.51 t/s` decode, `156.7 t/s` prefill, confirming clean VRAM->RAM demotion without cold-SSD thrashing.
  - Also A/B-tested `-ub 512` + `CUDA0:9600,RAM:24576` (`692.7s`, `CUDA0` hit `+5.2 pp` to `80.9%` / `89.3%`, peak VRAM `15,881 MiB`): per-step MTP latency improved `-3.7%` (`98.3 -> 94.7 ms/vf`) at `-9.2%` prefill cost, diagnosing fixed per-layer host sync + mixed CPU tail rounds as the remaining decode gap vs Strata.
- [x] **4.2 Clean up temporary trace scripts / keep `STREAM_MOE_DUMP_IDS` clean & documented, update `docs/QWEN4_35B_A3B_BENCHMARK.md`**
  - Removed temporary Phase 1–4 bench/probe/patch scripts and `50 MB` `qwen4_ids.bin` trace dump from `temp/`; documented `STREAM_MOE_DUMP_IDS` in `docs/CLI_PARAMETERS.md` and `docs/CLI_PARAMETERS.zh-CN.md`; added Section 10 to `docs/QWEN4_35B_A3B_BENCHMARK.md`.
