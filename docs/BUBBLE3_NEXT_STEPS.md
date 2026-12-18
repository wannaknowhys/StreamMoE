[English](BUBBLE3_NEXT_STEPS.md) | [简体中文](BUBBLE3_NEXT_STEPS.zh-CN.md)

# Bubble #3 Follow-Up & Next Optimization Steps

## Status Summary
- **Bubble #3 (VRAM/RAM eviction & promotion thrashing)**: Resolved in commits `3916045` and `d18d820` via adaptive capacity-pressure gating, asymmetric cushion clean-copy D2H, and BDP-scaled `move_worker` inflight pipeline with H2D/D2H quota isolation. Live 5-step DSH wall time dropped from `129.2 s` to `111.4 s` (`-13.8%`), with steady-state Steps 2-5 SSD misses reduced from `343-780` to `6-18`.

## 1. `drain_htod` Polling & Cross-Stream Synchronization (`src/backend/scheduler.cpp`)
- **Observation (`nsys_b1fix.sqlite`)**: In Gap #2 (`25.54 ms`, `rel=[1043.59, 1069.13] ms`), after `tid=36400` (`global_expert_scheduler::begin_htod`) issues `s15` H2D copies, `drain_htod()` + `worker_loop()` (`src/backend/scheduler.cpp:1574-1600`, `3290-3291`) spins with `std::this_thread::yield()`, firing >110 `cudaEventQuery` calls in `140 us`.
- **Root Cause**:
  - All per-device async copies in `stmoe_routeb_cuda_dma.frag` share a single FIFO `cudaStream_t`, yet `drain_htod()` polls every pending expert from `tokens[0]` forward on every `yield()` tick.
  - Deferring `await.wait()` via `cudaStreamWaitEvent` is non-trivial because `settle_loaded(t)` immediately recycles `t->staging` (pinned host memory in `load_pool_`); doing so safely requires a cross-backend (CUDA + Vulkan) deferred-reclaim queue, while steady-state Steps 2-5 now have only 6-18 SSD misses per turn.
- **Actionable `src/` Fix**:
  1. Poll `it->tokens.back()` first in `drain_htod()` and track a `busy_pool_mask` to short-circuit subsequent queued experts on the same FIFO device pool.
  2. Throttle `drain_htod()` polling in `worker_loop()` to `>= 30 us` when the prior poll settled nothing and no new DIO completed (avoiding Windows `sleep_for` 15.6 ms timer granularity while cutting `cudaEventQuery` traffic by ~25x).

## 2. PLE Direct-Read Overhead & Generality (`src/pool/ple_cache.*`, `src/backend/moe_backend.cpp`)
- **Observation (5-step DSH `rel_dsh5_cu10752_adaptive.log`)**: Under `--ple-cache direct`, PLE DIO accounts for **`4,431 ms`** across 5 steps (`2794.2 / 284.8 / 383.1 / 436.8 / 532.2 ms`, ~`1.1 ms/vf` in decode).
- **Root Causes**:
  1. **Wasted 16x sync D2H in `stream_moe_prefetch_ple_nodes()` (`src/backend/moe_backend.cpp:486-508`)**: In `direct_mode_`, `stream_moe_prefetch_ple_nodes()` still calls synchronous `ggml_backend_tensor_get(nd->src[1], ...)` for every PLE node in the graph, then passes the combined IDs to `ple_cache::prefetch_rows()`, which immediately returns `true` and discards them.
  2. **Per-layer serial DIO + heap churn (`src/pool/ple_cache.cpp:749-935`)**: Each PLE layer runs its own synchronous DIO round-trip (16 serial stalls per ubatch on Qwen4; 2 serial stalls on DeepSeek-V4.1 Engram) and allocates 6 local `std::vector`s per call.
- **Model-Agnostic `src/` Fix (Qwen4 PLE, DeepSeek-V4.1 Engram, Gemma4, HY-V4)**:
  1. Guard `stream_moe_prefetch_ple_nodes()` to only read `src[1]` tensors that are already materialized graph inputs (`GGML_OP_NONE`, walking through `VIEW`/`RESHAPE`), preventing stale reads on any model with dynamically computed indices.
  2. Reuse all scratch vectors as `ple_cache` members (zero per-call heap allocations in both cached and direct modes).
  3. Support ubatch-scoped batched direct-read prefetch in `direct_mode_`: deduplicate & sort unique `row_id`s across all PLE nodes in the graph, fetch them in **one** 4KB-coalesced async DIO pass into a bounded transient buffer (capped at `16 MiB` so large-row models like DeepSeek-V4.1 Engram `264 B/row` at huge `n_t` never spike RAM), and serve `exec_get_rows_direct()` from that buffer by `row_id` lookup with automatic per-row DIO fallback for any unbatched IDs.

## 3. `s13:mc(32768) -> s16/s13` (`draft-mtp` Target/Draft Handoff, `third_party/llama.cpp`)
- **Observation (`nsys_b1fix.sqlite`)**: Across the `10933.07 ms` decode window, `s13:mc(32768) -> s16/s13` accounted for **`599.72 ms`** of `>0.5 ms` GPU idle gaps (`s13->s16:mc(4)` `308.41 ms`, `s13->s16:mc(16)` `179.30 ms`, `s13->s13` `112.01 ms`).
- **Root Cause**:
  - `s13:mc(32768)` corresponds to `4 tokens x 2048 x fp32 = 32768 B`; `s16:mc(16)` and `s16:mc(4)` are `ctx_dft` `process()` (4 verify tokens) and `draft()` (3x serial 1-token steps).
  - Alternating `ctx_dft` between `n_tokens=4` and `n_tokens=1` triggers ~2 `ggml_backend_sched` graph resets/reallocs per verify step (`perf_review_brief.md`), compounded by synchronous `llama_set/get_embeddings_nextn_rows()` and per-step CPU sampling syncs in `common/speculative.cpp`.
- **Next Step**:
  - Re-profile both cold (Step 1) and warm (Step 2+) Release runs with `nsys` after landing items #1 and #2 to measure the remaining `s13 -> s16` gap before deciding whether to patch vendored `third_party/llama.cpp`.

## 4. HEAD (`4dc87e7`) Warm `dsh5` `nsys` Profile & Decode GPU Idle Bubble Anatomy

Captured on `Qwen4-35B-A3B-UD-Q4_K_XL` (`CUDA0:11520,RAM:24576`, `--spec-type draft-mtp`, `temp/prefill_p3b_dsh5_warm.sqlite`, Ryzen 9 5950X + 128 GB DDR4-3600 + RTX 5070 Ti 16 GB).

### 4.1 Overall Time Split
- **Prefill Step 1 (cold 13.9K, wall `41,197.8 ms`)**: Kernel union `60.0%` (`24,723.7 ms`), Memcpy union `8.2%` (`3,394.7 ms`, H2D `30.54 GB @ 12.6 GB/s`, D2H `12.81 GB @ 12.9 GB/s`), GPU active `66.1%`, Idle `33.9%` (`13,948.6 ms`).
- **Prefill Steps 2–5 (warm 8.0K, wall `19,523.0 ms`)**: Kernel union `87.5%` (`17,078.2 ms`), Memcpy union `4.1%` (`793.3 ms`), GPU active `89.9%`, Idle `10.1%` (`1,962.9 ms`).
- **Decode Steps 1–5 (5×64 tok, wall `8,555.0 ms`)**: Kernel union `64.7%` (`5,536.3 ms`), Memcpy union `17.3%` (`1,477.0 ms`, H2D `13.79 GB / 1,192.7 ms @ 11.6 GB/s`, D2H `3.38 GB / 280.2 ms @ 12.1 GB/s`), GPU active `73.6%`, **Idle `26.4%` (`2,256.6 ms`, 366,789 gaps)**.
- **`-1` Sentinel Overhead Verification**: Confirmed zero GEMM/GEMV waste in `third_party/llama.cpp/ggml/src/ggml-cuda/{mmid.cu, mmvq.cu, mmq.cu}`; peripheral ops (`mm_ids_helper` `0.9%`, `quantize_mmq_q8_1` `0.3%`) total `< 1–2%` wall.

### 4.2 Decode GPU Idle Bubble Breakdown (`2,256.6 ms` total; `>= 20 us` = `1,957.1 ms`, of which `78.0%` / `1,527.4 ms` is pure CPU C++ outside CUDA Runtime API)
1. **`> 25 ms` Giant Stalls (15 gaps, `536.4 ms`, `23.8%` of idle, `6.3%` of wall)**:
   - **Type A (9 gaps, `268.1 ms`, `26–39 ms` each)**: CPU graph/layout rebuild on `n_tokens` transitions (`1 -> 4` at `+82..92 ms` of D1–D5; `4 -> 2/3` near end of D1–D4).
   - **Type B (6 gaps, `268.3 ms`, `29–72 ms` each)**: End-of-turn recurrent-state (Gated DeltaNet) checkpointing in `llama-server` (`D1/D3/D4` last ~150 ms), hitting `third_party/llama.cpp/ggml/src/ggml-cuda/batch-copy.cu:58,79` (`cudaHostRegister ~2.7 ms` / `cudaHostUnregister ~1.1 ms`) + `D2D(704K/840K)`.
2. **Per-Layer Routing Roundtrip (`< 1 ms`, `~550 ms`)**: `D2H->H2D < 1 ms` `309.0 ms` (4,749 calls, avg `65.1 us`), `H2D_SMALL->quantize_q8_1/k_bin_bcast` `215.1 ms` (3,741 calls), `scale_f32->D2H_SMALL` `80.2 ms` (4,075 calls).
3. **`1–10 ms` Medium Stalls (193 gaps, `350.3 ms`)**: `D2H(32K)->H2D(4B)` `121.6 ms` (64 calls, avg `1.9 ms`), `topk_moe_cuda->H2D(32K)` `68.5 ms` (31 calls, avg `2.2 ms`).
4. **Inter-Expert H2D DMA Gaps (`~275 ms`)**: `H2D_EXPERT(>=256K)->H2D_EXPERT` `182.0 ms` (5,183 gaps, avg `35.1 us`) + small/expert H2D alternating gaps `93.6 ms`.
5. **Sub-20 us Launch Floor + CUDA Graph Rebuild (`~510 ms`)**: `< 20 us` gaps `299.4 ms` (353,380 gaps); inside `>= 20 us` gaps: `cudaGraphLaunch` `108.4 ms`, `cudaGraphInstantiate` `93.2 ms`, `cudaGraphExecDestroy`/`Destroy` `19.6 ms`.

### 4.3 Deep Dive on Bubble #1 (`H2D_EXPERT -> H2D_EXPERT`, `182.0 ms`) — Root Cause Confirmed
- **Stream & Thread Attribution (`temp/analyze_h2d_expert_gaps2.py`)**:
  - **`s15 -> s15` (`tid=15784`, `expert_scheduler::move_worker_main()`)**: **`170.0 ms`** (`93.4%` of the `182.0 ms`, 3,675 gaps, avg `46.3 us`, p50 `21.4 us`, p90 `133.0 us`, across `16,557` H2D column transfers).
  - **`s14 -> s14` (`tid=29584`, main-thread scratch-slot DMA)**: only **`5.4 ms`** (803 gaps, p50 `1.3 us`).
- **Critical-Path Verification (`temp/analyze_h2d_enclosing.py`)**:
  - `100%` of the `171.85 ms` `s15 -> s15` gaps sit inside `< 10 ms` main-stream (`s14`) compute stalls (`< 0.5 ms`: `70.1 ms`; `0.5–2 ms`: `94.0 ms`; `2–10 ms`: `7.8 ms`; total enclosing `s14` stalls `~490 ms`, dominated by `s14:ck8_32768 -> s14:ck1_4/2048` and `s14:ck1_384 -> quantize_q8_1`), confirming `s15` RAM->VRAM promotion starvation is **directly on Decode's critical path**.
- **Exact Mechanism (`patches/route-b/common/stmoe_routeb_cuda_dma.frag:253, 349-355`)**:
  - The RAM expert pool (`RAM:24576`) is pageable (unpinned), so `stmoe_cuda_host_ptr_is_pinned(host_ptr)` returns `false`, routing every `s15` H2D column through the 64 MiB pinned bounce ring with a **single-threaded `std::memcpy(bounce_ptr, host_ptr, bytes)`** (`line 353`).
  - Measured producer vs consumer (`temp/analyze_memcpy_vs_pcie.py`):
    - `589,824 B`: CPU `memcpy` p50 `49.1 us` (`12.0 GB/s`, avg `60.7 us`, p90 `112.4 us`) vs PCIe H2D p50 `46.8 us` (`12.6 GB/s`, avg `49.9 us`).
    - `720,896 B`: CPU `memcpy` p50 `63.6 us` (`11.3 GB/s`, avg `75.6 us`, p90 `122.4 us`) vs PCIe H2D p50 `56.7 us` (`12.7 GB/s`, avg `59.2 us`).
    - `860,160 B`: CPU `memcpy` p50 `74.1 us` (`11.6 GB/s`, avg `85.3 us`, p90 `132.5 us`) vs PCIe H2D p50 `67.4 us` (`12.8 GB/s`, avg `70.1 us`).
  - Because single-thread `std::memcpy` (`11.3–12.0 GB/s`) + per-column CUDA API overhead (`cudaPointerGetAttributes` ×2, redundant double `stmoe_cuda_advance_bounce_head_locked` calling `cudaEventQuery`, per-column `cudaEventRecord`) is **slower than PCIe DMA (`12.7 GB/s`)**, the bounce-ring pipeline cannot hide `memcpy` behind PCIe DMA and starves the GPU copy engine by `31–41 us` per column (`~170 ms` across D1–D5).

### 4.4 Bubble #1 Resolution: Option A vs Option B Verification (`optA_dsh5.sqlite`, `optB_dsh5.sqlite`)
- **Option A (3-way parallel bounce `memcpy` — rejected; API hygiene kept in `9580f58`)**:
  - Adding 2 spinning helper threads for `>= 256 KiB` bounce copies did **not** speed up `720,896 B` copy time (`p50 63.6 us -> 65.4 us`) and regressed `s15` H2D bandwidth (`12.13 -> 11.11 GB/s`), Prefill (`41.2s -> 42.2s`), and Decode (`9.05s -> 9.13s`).
  - **Hardware reason**: Dual-channel DDR4-3600 (~45–48 GB/s real max) is already 100% saturated by 1 core + PCIe DMA under 3–4× bounce-ring DRAM amplification (read RAM + RFO read bounce + write bounce + PCIe read bounce). Only the zero-downside CUDA API cleanups (single-GPU `device == 0` cache, removing duplicate `stmoe_cuda_advance_bounce_head_locked`, unlocking `pool.mtx` during D2H `memcpy`) were committed (`9580f58`).
- **Option B (Page-locking the RAM expert pool via `cudaHostRegister` — landed)**:
  - Exposed `expert_scheduler::ram_pool_mem()` / `ram_pool_size()` (`src/backend/scheduler.h`) and registered the RAM pool once at init in `src/server/route_b_inject.cpp` when a CUDA pool is active and the pool fits within a safe host-RAM budget (`<= 50%` physical RAM and `> rsz + 4 GiB` available; `STREAM_MOE_PIN_RAM_POOL=0/1` override), with automatic bounce-ring fallback on failure and deterministic `stmoe_dev_host_unregister` in `~model_pool_t()`.
  - **Measured on `Qwen4-35B-A3B-UD-Q4_K_XL` (`CUDA0:11520,RAM:24576`, 128 GB Windows 11)**:
    - Startup registration: `20,928.0 MiB` pinned in **`737 ms`**.
    - `nsys` (`optB_dsh5.sqlite` vs `prefill_p3b_dsh5_warm.sqlite`):
      - `s15 -> s15` GPU idle gaps: **`171.85 ms` -> `15.83 ms` (`-90.8%`)**, avg **`46.7 us` -> `1.8 us`**.
      - `720,896 B` CPU producer gap: p50 **`63.6 us` -> `1.4 us`**, p90 **`122.4 us` -> `2.6 us`**; GPU gap p50 **`19.2 us` -> `1.4 us`**.
      - `s15` H2D bandwidth: `12.13 -> 12.54 GB/s`; total Decode GPU idle: **`2,719.4 ms` -> `2,422.5 ms` (`-296.9 ms`, `30.1% -> 27.1%`)**.
    - Standalone `dsh5` (`bench_p2_dsh5.py base8`, no `nsys`): Warm Decode Steps 2–5 improved from `49.9 / 38.2 / 43.3 / 41.2` (avg `43.15 t/s`) to **`52.3 / 42.9 / 46.3 / 47.3` (avg `47.20 t/s`, `+9.4%`)**; Warm Prefill Steps 2–5 improved from `371.9` to **`378.5 t/s` (`+1.8%`)**.

### 4.5 Per-Layer Routing Roundtrip & CUDA Graph Rebuild Fixes (`719e32a`, `49d76ce`, `d2feee2`)

All three optimizations stay strictly inside `src/backend/minigraph_exec.cpp` (zero edits to `third_party/llama.cpp`) and were verified on `Qwen4-35B-A3B-UD-Q4_K_XL` (`CUDA0:11520,RAM:24576`, `--spec-type draft-mtp`, `dsh5`).

- **Step 1 — Async Next-Layer Routing `ids` D2H Prefetch (`719e32a`)**:
  - Issued async `D2H(3104)` of the next layer's routing `ids` right before `ggml_backend_synchronize(t.be)` on pure-GPU and mixed-fold paths when `out_fused_head_next && single_dt == &t`, consuming the prefetched pinned buffer in `host_image()`.
  - `nsys` (`optB_dsh5.sqlite` -> `step1_dsh5.sqlite`):
    - `cudaStreamSynchronize` total calls: `24,508 -> 20,897` (**`-3,611` syncs eliminated**).
    - `s14:scale_f32 -> s14:D2H(3104)`: p50 **`17.41 -> 4.83 us`**, sum **`69.71 -> 19.60 ms` (`-71.9%`)**.
    - Net end-to-end `scale_f32 -> next H2D`: p50 **`56.00 -> 52.77 us` (`-3.23 us/layer`)**, sum **`238.00 -> 230.87 ms` (`-7.13 ms`)** because the first sync wakeup (~11 us) and `unpin`/timing bookkeeping (~7 us) shifted to after `D2H`.
- **Step 2A + 2B — Fixed Full-Width Decode P3-A & Monotonic `cgraph->uid` (`49d76ce`, `-32` net lines)**:
  - **2A**: Kept fixed full width `w_eff = n_k` with `-1` sentinels in `raw_slot` on Decode P3-A (collapsing mixed layers to one cached graph per `(layer, mode, n_t)` and eliminating `w_idx` H2D + `k_get_rows_float`), and aligned `use_host_w` in-place by `raw_slot[q] >= 0`.
  - **2B**: Added `next_p3a_graph_uid()` (monotonic non-zero `std::atomic<uint64_t>`) for cached `pgf` (when `cacheable && c.owned.empty()`) and `gf_fold`, enabling `ggml-cuda.cu:3172, 3589` to take the O(1) `cgraph->uid == graph->uid` fast path.
  - `nsys` (`step1_dsh5.sqlite` -> `step2_dsh5.sqlite`):
    - `H2D(*)->q8_1` `GRAPH_LAUNCH` `cpu_pre_p50`: **`21.2 -> 1.9 us` (`-91.0%`)**, `gap_p50` **`35.1 -> 26.3 us`**, sum **`98.53 -> 69.87 ms`**.
    - `H2D(32768)->k_bin_bcast` `GRAPH_LAUNCH` `cpu_pre_p50`: **`21.0 -> 1.9 us` (`-91.0%`)**, `gap_p50` **`12.9 -> 4.3 us`**, sum **`18.85 -> 10.47 ms`**.
    - Fragmented `H2D(*)->q8_1` sizes (`496/480/464/468`): **`395 -> 0`**.
    - `k_get_rows` calls / GPU time: `15,414 / 110.93 ms` -> **`14,098 / 100.50 ms` (`-1,316` calls, `-10.43 ms`)**.
    - `cudaStreamBeginCapture` / `cudaGraphInstantiate`: `676 / 572` -> **`573 / 483` (`-15.6%`)**.
    - Step 2 target gaps (`H2D(*)->q8_1` + `H2D(32768)->k_bin_bcast`): **`402.05 -> 356.59 ms` (`-45.46 ms`)**.
- **Step 2C — Per-Slot Persistent Backing Buffers Across `build_id` Rebuilds (`d2feee2`, `+64 / -2`)**:
  - `ggml-cuda.cu:3162` keys its CUDA graph cache by `cgraph->nodes[0]`. Previously, each `++g_build_id` allocated a new `pctx` before freeing the old one, drifting `nodes[0]` and forcing `cudaGraphInstantiate` (`~262 us`) plus delayed 10s-eviction `Destroy` spikes.
  - Added `moe_backing` / `fold_backing` in `p3a_graph_cache_t` (`prepare_moe_backing()` / `prepare_fold_backing()`) to free the old `pctx`, zero the persistent `std::vector<uint8_t>`, and rebuild in place so `nodes[0]` stays pinned to the same address across `build_id` changes.
  - `nsys` (`step2_dsh5.sqlite` -> `step2c_dsh5.sqlite`):
    - Total `cudaGraphInstantiate` / CPU: `483 / 126.86 ms` -> **`208 / 59.22 ms` (`-56.9%`)**.
    - Warm reuse steps **D2–D5** `cudaGraphInstantiate`: `368 / 93.87 ms` -> **`92 / 26.19 ms` (`-75.0%`, `-67.68 ms`)**.
    - `cudaGraphExecUpdate`: `194 / 4.42 ms` -> **`457 / 15.52 ms`** (`82.5%` succeeded in place without re-instantiation).
    - `cudaGraphExecDestroy`: `187 / 13.11 ms` -> **`80 / 8.84 ms` (`-57.2%`)**; D4 eviction spike eliminated.
    - Step 2 target gaps total: **`402.05 -> 356.59 -> 304.81 ms` (`-97.24 ms`, `-24.2%` vs Step 1)**.
- **Standalone `dsh5` Progression (`bench_p2_dsh5.py base8`, no `nsys`)**:
  - Step 1 (`719e32a`): `wall_s = 78.6s`, Decode Steps 3–5 `40.6 / 42.5 / 43.6 t/s`.
  - Step 2A+2B (`49d76ce`): `wall_s = 77.0–77.8s`, Decode Steps 3–5 `40.2 / 46.0 / 41.4` and `37.4 / 44.0 / 47.2 t/s`.
  - Step 2C (`d2feee2`): **`wall_s = 76.4–76.8s`**, Decode Steps 3–5 `38.4 / 47.2 / 44.9` and **`40.2 / 45.2 / 50.5 t/s`**.

### 4.6 Next-Stage Triage (#1a, #1b, #3) & Step 3B Backlog
- **#1b (`s36:D2D(720896)`, 4× `30–42 ms = 138.1 ms`) — Closed (Outside Decode Hot Path)**:
  - All four occurrences (`50.3414s / 55.9651s / 63.3089s / 69.5096s` in `step2c_dsh5.sqlite`) happen *after* the last `mul_mat_vec_q` of D2–D5 (`50.256s / 55.894s / 63.226s / 69.428s`) during `create_checkpoint` (`server-context.cpp:2725`). No impact on Decode `t/s`.
- **#3 (`draft-mtp` handoff & sampling sync, `~280 ms`) — `-bs` Blocked by Grammar**:
  - `176.86 ms` is CPU `common_sampler_sample` on 4× FP32 logits (`3,973,120 B` D2H); `~105 ms` is upstream `ctx_dft` per-token dispatch.
  - Tested `LLAMA_ARG_BACKEND_SAMPLING=1` (`-bs`) on `d2feee2`: `wall_s = 77.1s`, Decode 1–5 `47.9 / 50.4 / 43.2 / 44.1 / 42.5 t/s`; server logged `W common_sampler_init: backend sampling is not compatible with grammar, disabling` (`common/sampling.cpp:430`) on all 5 steps. No flag-level workaround for tool-calling/grammar workloads.
- **#1a (`n_tokens` Transition Stalls, D2–D6 14× `23.88–36.23 ms`, `~421 ms`) — Root Cause in `src/backend/route_b_chain.cpp`**:
  - Measured with `STREAM_MOE_CHAIN_TIME=1` on `base8`: normal Main Decode rebuild (`n_nodes=6864`) takes **`18–28 ms`** (`verify 1.0–2.0 ms` + `assign 16.8–26.0 ms`: `collect 0.8–1.1 ms`, `mid 6.4–11.5 ms`, `layout 9.1–15.4 ms`, `post 0.05–0.20 ms`).
  - **Step 3A (Landed)**: Flattened `route_b_chain.cpp` hot paths using `flat_ptr_map_t<V>`, dense node IDs (`0..N-1`), bitmasks, `uint8_t` device IDs, epoch-stamped reusable scratch arrays, shared CSR consumer adjacency, zero-alloc `name_layer_suffix`, `std::move(plans)`, and shared `collect_chain` between `verify` and `assign`.
    - Measured (`STREAM_MOE_CHAIN_TIME=1` on `base8`, normal Main `n_nodes=6864` Decode rebuilds): **`18–28 ms` -> `~6.18 ms` p50 (~3.7× faster)** — `verify` `1.0–2.0 -> 0.642 ms`, `collect` `0.8–1.1 -> 0.001 ms`, `mid` `6.4–11.5 -> 2.458 ms`, `layout` `9.1–15.4 -> 3.024 ms`, `post` `0.05–0.20 -> 0.003 ms`; normal Draft `n_nodes=170/171` `~0.52 -> 0.206 ms`.
    - Also exposed the borrow-spike count across 5 steps: 15× Main (`layout p50 = 19.10 ms`, max `57.2 ms`) and 9× Draft (`layout p50 = 22.66 ms`, max `41.2 ms`).
  - **Step 3B (Landed — Eliminate Main/Draft Prefill Borrow Ping-Pong)**:
    - **Root Cause**: During multi-ubatch prefill, self-MTP Draft (`n_nodes=171`) also enters `layout_arena` with `n_tok=2048` and `want_borrow=true` (`req ~861–868 MiB`, growing `+2.1 MiB/ubatch` with KV length), colliding with Main's `1428.8 MiB` borrow (`carry1/sync/scratch/xfer/moe_base/moe_bump`). Because `can_reuse` enforced `req_sum * 4 >= ab.total_bytes * 3` and re-borrows requested only the current caller's `reg_sizes`, Main and Draft continuously synchronized `CUDA0` and overwrote each other's borrow on every prefill ubatch.
    - **Fix (`src/backend/route_b_chain.cpp`, `+41 / -10`)**: (1) Dropped the `3/4` mid-prefill shrink threshold in `can_reuse` so sequential Main + Draft prefill ubatches sharing the same `expert_scheduler` reuse active grants whenever all `reg_sizes[r] <= ab.grants[r].size`; (2) on expansion within the same scheduler, take the monotonic element-wise union `max(reg_sizes[r], ab.grants[r].size)` with `max(12.5%, 32 MiB)` growth headroom on expanding regions (falling back to exact `reg_sizes` if the union exceeds `max_pct`); (3) scoped `release_device_borrow(D, caller_sched)` to the owning scheduler while still returning all borrowed slots immediately upon decode entry (`n_tok <= resident_ub`).
    - **Measured (`base8` + `STREAM_MOE_CHAIN_TIME=1`)**: Draft (`170/171`) borrow spikes **`9 -> 0`** (`layout p50 = 0.126 ms`, max `0.259 ms`); Step 1 mid-prefill Main spikes (`build=9..16`) **`8 -> 0`** (mid-prefill `n_tok=1928` re-borrow/eviction eliminated); Step 1 Prefill **`46.27 s (301.4 t/s)` -> `42.30 s (329.7 t/s)` (`-4.0 s / +9.4%`)**; bare 5-step `wall_s = 76.5 s`, Decode Steps 1–5 `47.8 / 53.7 / 40.9 / 47.6 / 50.0 t/s`.
### 4.7 Candidate A (`s14:D2H(3104) -> s14:H2D(*)`, `220.4 ms` Decode Gap) — Step 4A Landed & A2/A4 Backlog
- **Micro-Timing Dissection (`base8`, 4,558 Decode layers; `L=4000` sub-breakdown = `333.04 ms`)**:
  - `pure_cpu_cpp` (`cudaStreamSynchronize` return -> next `cudaMemcpyAsync`, `133.6 ms` in `step2c_dsh5.sqlite`, `p50=27.7 us`, `p90=66.5 us`) is dominated by two regions in `exec_layer_burst_chain_buckets`: `S7_bucket_prep` (`190.55 ms`, `p50=6.2 us`, `p90=153.9 us`) and `S8_p3a_and_graph` (`169.99 ms`, `p50=12.8 us`, `p90=105.7 us`), while `post_sync`, `cmeta`, `host_image` (prefetched), `ids+publish`, and `pin_layer` hit fast paths (`~0.1–2.1 us` p50 each).
  - Sub-breakdown at `L=4000`:
    1. **A1 — `S7a1_scratch_memcpy`**: **`128.47 ms`** (`n=854`, `21.4%` of Decode layers; `p50=131.1 us`, `p90=271.4 us`, `p99=379.4 us`). Even though `66dc281` auto-pins the RAM expert pool (`20928.0 MiB` via `stmoe_dev_host_register`) and `m.ram_slot` stays pinned until post-sync `unpin`, `scratch_dma` still copied every RAM-miss expert via single-thread CPU `std::memcpy` into `g_pinned_scratch_h2d` before `ggml_backend_tensor_set_async`.
    2. **A2 — `S8b_p3a_miss` (Backlog)**: **`95.46 ms`** (`n=922 / 4000 = 23.1%` miss rate; `p50=88.0 us`, `p90=222.6 us`, `p99=294.6 us`; vs `S8a_p3a_hit` `1.1 us` p50 / `3.60 ms` total). Rebuilds `ggml_cgraph` and mints a new `pgf->uid` (~23 full-model rebuilds across 5 steps), also feeding downstream `cudaGraphInstantiate` stalls (Candidate C).
    3. **A3 — Mixed-layer CPU build before GPU submit + uncached `std::getenv`**: `S8d_rounds_cpu` = **`15.19 ms`** (`n=1469`, `p50=9.9 us`) built `gf_cpu` before submitting already-ready `p3a_dt->gf`, plus 7 uncached `std::getenv()` calls per layer inside `exec_layer_burst_chain_buckets` (Windows UCRT lock + linear env scan).
    4. **A4 — Pure-GPU Tier2 relays (Backlog)**: `~9.7 us` p50 (`~25 ms` steady-state across 2,531 pure-GPU layers) inside `L5175–5184` (`fix_layer_input_layouts` + `dispatch_tier2_relays_from_list`).
- **Step 4A (Landed — A1 Zero-Copy Scratch DMA + A3 Hot-Path `getenv` Cache & Mixed-Layer Early GPU Submit)**:
  - Exposed `ram_pool_pinned()` / `set_ram_pool_pinned(bool)` on `expert_scheduler` (`src/backend/scheduler.h`), set `true` in `src/server/route_b_inject.cpp` when `stmoe_dev_host_register(rp, rsz)` succeeds.
  - In `src/backend/minigraph_exec.cpp`: (1) skipped `g_pinned_scratch_h2d` allocation and host `std::memcpy` in `scratch_dma` (Wave 0 and `tl_extra_waves`) when `sched.ram_pool_pinned()` is true, DMAing directly from the pinned RAM pool slot (retaining staging fallback when auto-pin is off/failed); (2) cached all hot-path `std::getenv` flags in `exec_layer_burst_chain_buckets` as `static const`; (3) submitted `p3a_dt->gf` before CPU-round graph construction on mixed `p3a_active && has_cpu_round` layers (`tl_extra_waves.empty()`, safe because CPU device-leaf D2H is deferred in `c.deferred_d2h`).
  - **Measured (`bench_p2_dsh5.py base8`, bare)**: `cli_rc=0, has_error=false`, `Done 5 steps in 70.0s` (`wall_s=76.7s`); Decode Steps 1–5 **`49.6 / 55.3 / 43.5 / 48.2 / 43.8 t/s`** (Steps 1–4 up from `47.8 / 53.7 / 40.9 / 47.6 t/s`); Prefill Steps 3–5 `383.2 / 399.6 / 393.1 t/s`.
- **Step 4B (Landed — A2 `p3a_miss` Rebuild Cost Optimization: Uninitialized Right-Sized Backing + Flat `seed_fusion_use_counts`)**:
  - **Root-Cause Probe (`STREAM_MOE_A2_DIAG=1` on `base8`, `T=4500` Decode layers)**: `hits=3526`, `misses=974 (21.6%)`, total miss CPU `83.41 ms`. `cold=221`, `key_mismatch=753` (`build_id=711`, `ex=695`, `moe_out=469`, `arena=491`, `build_only=7`, `other_key=35`, `stage_fail=0`). Almost all mismatches stem from genuine whole-graph rebuilds (`ex`/`moe_out`/`arena` pointer changes), so relaxing key matching is unsafe; the real win is cutting per-miss rebuild cost:
    - `M1_prepare_backing`: **`52.29 ms` (62.7%)** (`p50=27.7 us`, `p90=145.2 us`, `max=233.8 us`) — hardcoded `512 KiB` floor caused Windows `VirtualAlloc` + 128-page zero-fill faults on 221 cold slots and 512 KiB `std::memset` on 753 warm misses, even though `ggml_init` / `ggml_new_graph_custom` / `ggml_new_tensor_impl` self-initialize all allocated objects.
    - `M4_tail_fix_store`: **`22.65 ms` (27.2%)** (`p50=24.2 us`, `p90=42.7 us`) — `seed_fusion_use_counts` used `thread_local std::unordered_map` (per-node heap alloc/free on every miss under MSVC STL).
    - `M3_chain_fold`: `8.02 ms` (`p50=8.0 us`); `M2_init_new_graph`: `0.45 ms` (`p50=0.4 us`).
  - **Fix (`src/backend/minigraph_exec.cpp`, `+103 / -23`)**:
    1. Replaced `std::vector<uint8_t>` backing in `p3a_graph_cache_t` (`moe_backing` / `fold_backing`) with uninitialized `raw_buf_t` (`std::unique_ptr<uint8_t[]>`), removed full-buffer `std::memset` in `prepare_moe_backing` / `prepare_fold_backing`, dropped the artificial `512 KiB` / `256 KiB` floors to `ggml_graph_overhead_custom(gf_cap, false) + (256|64) * ggml_tensor_overhead() + 4096u`, and defensively zeroed only `pgf->use_counts` (`~4 KiB`, `< 0.2 us`).
    2. Replaced `thread_local std::unordered_map` in `seed_fusion_use_counts` with a generation-stamped flat open-addressed table (`local_use_map_t`, O(1) reset, zero heap allocations).
  - **Measured (`bench_p2_dsh5.py base8`, 2 runs)**: `cli_rc=0, has_error=false`; Run 1 `Done 5 steps in 70.5s` (`wall_s=76.7s`, Decode 1–5 `47.3 / 53.0 / 40.5 / 47.7 / 45.0 t/s`); Run 2 **`Done 5 steps in 69.5s` (`wall_s=76.2s`, Decode 1–5 `43.7 / 55.8 / 42.3 / 48.4 / 50.1 t/s`)**.
### 4.8 Candidate B (`s14:topk_moe_cuda -> s14:H2D(32768)`, `143.32 ms -> 5.08 ms`) — Landed
- **Root Cause (`[PLE_DIAG]` probe + `step2c_dsh5.sqlite`)**:
  - In Decode (`n_tokens <= 4`), `moe_backend.cpp` (`set_inputs`) skipped `ple_cache::prefetch_rows_waves` whenever `matched.size() < 2 && combined.size() <= 128`, leaving all Decode PLE row misses to fall back to synchronous Direct-IO (`prefetch_rows_waves` -> `sync DIO`) inside `ple_row_gather` after Graph #1's `cudaStreamSynchronize`.
  - `[PLE_DIAG]` also uncovered a latent state bug in `ple_cache.cpp`: `prefetch_prompt_waves` during Prefill left stale `cached_prompt_active_ = 1` with unconsumed waves (e.g. `consumed=4/7` after Step 1 prefill, `0/2` after Step 3 prefill), which caused `only_if_idle=true` to silently drop 100% (95/95) of Decode async prefetches.
  - `[PLE_DIAG]` further confirmed the Steps 4–5 spike root cause: cache occupancy was only 8% (`used=213,279 / 2,669,102`, `evict=0`, `decay=0`, `deq=8–22 us`), and bare sync DIO in Steps 4–5 was `0.35–0.89 ms` (normal 16–64 random 4 KB NVMe reads); the earlier `2.5–4.0 ms` nsys spikes were DRAM-less NVMe (`Fanxiang S500PRO`) latency jitter under nsys disk flush contention.
- **Fix (Option A v2 — `src/backend/moe_backend.cpp` `+3 / -1`, `src/pool/ple_cache.cpp` `+19 / -1`, `+22 / -2` total)**:
  1. `src/backend/moe_backend.cpp`: Removed the `matched.size() < 2 && combined.size() <= 128` skip for cached mode (`!b.cache->is_direct_mode()`), keeping `direct_mode_` unchanged so cached Decode waves fire async PLE prefetch during `set_inputs` and overlap NVMe DIO with Layer 0 GPU Graph #1 (`~571 us`).
  2. `src/pool/ple_cache.cpp` (`prefetch_rows_waves`): For `!direct_mode_ && total <= kAsyncDirectThreshold` (`128u`), added a `< 1 us` read-only cache hit check under `mutex_` (returning `true` immediately without waking `prefetch_thread_` when all valid rows hit); on any miss, call `enqueue_cached_waves(ids, wave_counts, n_waves, /*is_prompt=*/false, /*only_if_idle=*/false)` so small Decode waves cleanly supersede stale Prefill prompt state.
- **Measured (`step2c_dsh5.sqlite` -> `optA_ple_dsh5.sqlite`, exact same nsys flags)**:
  - `s14:topk_moe_cuda -> s14:H2D(32768)`: **`143.32 ms` -> `5.08 ms` (`-138.24 ms`, `-96.5%`, `n=95 -> 96`)**; `min: 0.047 -> 0.033 ms`, **`p50: 0.940 -> 0.047 ms` (20×)**, **`p90: 3.539 -> 0.066 ms` (53.6×)**, **`max: 8.491 -> 0.261 ms` (32.5×)**.
  - Per-step sum / avg: Step 1 `15.47 -> 1.19 ms` (`0.859 -> 0.070 ms`), Step 2 `8.98 -> 0.83 ms` (`0.561 -> 0.052 ms`), Step 3 `13.27 -> 1.13 ms` (`0.632 -> 0.051 ms`), Step 4 `46.67 -> 0.87 ms` (`2.456 -> 0.046 ms`), Step 5 `58.94 -> 1.07 ms` (`2.807 -> 0.048 ms`). Zero stall shifted before Graph #1 (`set_inputs` -> `cudaGraphLaunch` #1 = `44 us`, was `61 us`).
  - **Bare `bench_p2_dsh5.py base8` (2 clean runs, `cli_rc=0, has_error=false`)**: Run 1 `wall_s=77.6s` (Decode 3–5 `41.6 / 49.0 / 42.1 t/s`); Run 2 **`wall_s=74.4s` (new best, down from `76.2–76.7s`)**, Prefill Steps 3–5 `396.4 / 394.9 / 388.7 t/s`, Decode Steps 3–5 `40.3 / 49.0 / 48.1 t/s`.
- **Remaining Decode Bubble Backlog (`optA_ple_dsh5.sqlite`: Decode GPU busy `6351.5 ms`, all-stream idle `<50ms` `1348.8 ms`)**:
  1. **New Finding #1 (`s13:D2H(40) -> s14:H2D(16)`, `154.69 ms`, `n=91`, `p50=0.830 ms`, `p90=1.003 ms`, `max=24.482 ms`)** (plus `#8 s13:D2H(40) -> s14:H2D(12)` `33.59 ms` on `n_tokens` rebuilds): CUDA runtime trace at `p50` shows `14×` `cudaStreamSynchronize`, `cudaStreamWaitEvent`, then a **`~691 us` pure CPU gap** before Main verify `set_inputs`. Probe whether this `~691 us` lies in `StreamMoE` hooks or upstream `llama.cpp` `llama_decode` prep.
  2. **Known #3 (`s13:D2H(32768) -> s16:H2D(4)`, `152.91 ms` + related `~98.9 ms`)**: CPU `common_sampler_sample` with grammar + `ctx_dft` draft steps (`-bs` disabled by grammar).
  3. **Remaining Candidate A (`s14:D2H(3104) -> s14:H2D(*)`, `105.72 ms` total across H2D `384/4/589824`, down from `220.4 ms`)**: Includes **Step 4C (A4 — Pure-GPU `~9.7 us` Tier2 relay overhead, `~25 ms`)** in `minigraph_exec.cpp`.
  4. **CUDA Graph Dispatch & Update Floor**: `s14:H2D(384) -> s14:quantize_q8_1` (`104.96 ms`, `n=2148`, `p50=28 us`, `cudaGraphLaunch` + small H2D staging) and `s14:H2D(32768) -> s14:k_bin_bcast` (`50.30 ms`, `n=575`, `cudaGraphInstantiate` / `cudaGraphExecUpdate` tail).
  5. **PCIe RAM-Miss Expert DMA Tail (`s15:H2D(860160) -> s14:H2D(4/2048)`, `46.45 ms`)**: Physical PCIe transfer tail for RAM-resident experts.
### Step 4C (A4 — Graph-Persistent `xfer` Slot for Read-Only `GGML_TENSOR_FLAG_INPUT` Leaves) — Done
- **Root Cause**: On every pure-GPU recurrent layer (`30/40` layers in `Qwen4-35B-A3B`), `rs_s_copy` and companion read-only `GGML_TENSOR_FLAG_INPUT` leaves are written once in `set_inputs` per forward pass, yet `route_b_chain.cpp` only had 2 per-layer overwritten `xfer` slots (`TAIL` / `LAYER_FRONT`), causing `shell_for` to key on `(p, dev_id, stage, layer)` and emit `H2D(4) -> H2D(36) -> H2D(4)` relays on every layer (`n=987 / 33.94 ms` for `s14:D2H(3104) -> s14:H2D(4)`, and `22,512` tiny `<=512B` H2D launches across Decode).
- **New Finding #1 Closure (Read-Only Audit)**: Dissected `s13:D2H(40) -> s14:H2D(16/12)` (`n=94 / 188.28 ms`): `9` outliers `>= 5 ms` (`117.49 ms`, 62.4%) are `n_tokens` graph rebuilds (`#1a`) + 1× upstream `output_reserve(4)` `cudaFreeHost`/`cudaMallocHost` (`10.42 ms`); the `85` steady-state gaps (`70.78 ms`, `p50=0.795 ms`) spend `~691 us` pure CPU entirely inside upstream `third_party/llama.cpp` between `llama-context.cpp:2497` and `llama-context.cpp:1986` (`StreamMoE` hooks take `< 1 us`). Closed as upstream / `#1a`.
- **Fix (Option A — `src/backend/route_b_chain.cpp`, `+54 / -15`)**:
  1. Added `is_persistent_input_leaf(r)` (`GGML_OP_NONE`, `view_src == nullptr`, `GGML_TENSOR_FLAG_INPUT`, `!GGML_TENSOR_FLAG_OUTPUT`, `!node_idx.find_ptr(r)`).
  2. Deduped persistent input leaves in `shell_for` on `(p, dev_id)` across all layers/stages (hoisting `stage` to `ROUTE_B_XFER_LAYER_FRONT` if a same-first-layer `TAIL` consumer preceded a `LAYER_FRONT` consumer via `shell_relay_idx`), emitting a single `g_relays` entry at the first consuming layer.
  3. Extended `plan.xfer` layout with a 3rd non-overwritten sub-region `[persist_base = stride[0] + stride[1] .. persist_base + align_up(persist_bytes)]`.
- **Measured (`optA_ple_dsh5.sqlite` -> `step4c_a4_dsh5.sqlite`, same nsys flags)**:
  - `s14:D2H(3104) -> s14:H2D(4)` (all-stream idle): **`n=987 / 33.94 ms` -> `n=0 / 0.00 ms` (-100%)**.
  - Decode `s14` tiny H2D (`<=512B`): **`22,512` (`38.27 ms` DMA) -> `6,757` (`9.40 ms` DMA) (-15,755 launches, -70.0%)** (`H2D(4)`: `5937 -> 205`, `-96.5%`; `H2D(32)`: `5000 -> 664`, `-86.7%`; `H2D(36)`: `2977 -> 102`, `-96.6%`).
  - Decode total span (busy + idle `<50ms`): **`7809.6 ms` -> `7616.7 ms` (`-192.9 ms`, `-2.47%`)**.
  - Bare `bench_p2_dsh5.py base8` (2 clean runs, `cli_rc=0, has_error=false`, exact KV cache lengths `15487 / 17606 / 19333`): Run 1 `wall_s=76.8s` (Decode 3–5 `42.7 / 48.5 / 47.3 t/s`); Run 2 `wall_s=77.1s` (Decode 3–5 `42.3 / 43.5 / 43.2 t/s`).
