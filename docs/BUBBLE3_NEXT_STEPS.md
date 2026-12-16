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
