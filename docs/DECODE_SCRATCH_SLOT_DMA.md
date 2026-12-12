[English](DECODE_SCRATCH_SLOT_DMA.md) | [简体中文](DECODE_SCRATCH_SLOT_DMA.zh-CN.md)

# Decode-Time Tail Scratch-Slot DMA Design

> **Status**: Design finalized (pending code implementation and verification)
> **Scope**: Decode / small-batch MoE layers (`n_t <= 8`) hitting a primary GPU device pool with a few RAM misses (`1 <= k <= n_scratch`)

---

## 1. Motivation & Baseline

In StreamMoE's mixed execution path (`src/backend/minigraph_exec.cpp`), when a decode or small-batch MoE layer (`n_t` active tokens) hits most experts on a primary GPU pool (`single_dev_target` candidate) while `k` experts sit only in RAM:

1. Normal mixed execution splits the layer across GPU and CPU subgraphs (`single_dev_target == false`), breaking Tier-2 `[MoE(L) + Tail(L)]` whole-layer fusion.
2. Each RAM miss incurs extra host synchronization, CPU bucket dispatch, and cross-device scatter/merge overhead (`~15-20 ms/vf` mixed-execution long-tail tax on Qwen4-35B-A3B decode where baseline reaches `~98.3 ms/vf`, per [`QWEN4_35B_A3B_BENCHMARK.md`](QWEN4_35B_A3B_BENCHMARK.md)).
3. Meanwhile, permanent cache promotion (`promote_expert_nine`) is intentionally gated by long-horizon LFU (`hl = 2048` in `src/pool/expert_stats.cpp`) and `admit_margin = 1.12` so one-off decode misses do not thrash steady-state hot VRAM slots.

**Core Idea**: Reserve a small number of **transient tail SoA slots** at the end of the primary device subpool. When a small batch (`n_t <= 8`) has `1 <= k <= n_scratch` RAM misses and hardware cost modeling shows H2D DMA + GPU compute beats CPU in-place compute + mixed split overhead, the compute thread asynchronously copies those `k` experts from pinned RAM into the tail scratch slots via `ggml_backend_tensor_set_async`, executes all experts in a **single GPU `MUL_MAT_ID`**, and preserves `single_dev_target == true` without disturbing the scheduler's permanent residency directory.

---

## 2. Tail Scratch SoA Slot Storage & Triple Caps

### 2.1 Co-Located SoA Tail Slots

Each device subpool `subpool_t` (`src/backend/scheduler.h`) owns resident SoA column memory covering `n_slots` scheduler-managed slots (`[slot_begin, slot_begin + n_slots)`). By extending the SoA column allocation stride from `n_slots * col_stride` to `(n_slots + n_scratch) * col_stride`:

- Resident experts occupy local indices `[0, n_slots)`.
- Transient decode scratch experts occupy local indices `[n_slots, n_slots + n_scratch)`.
- Both resident experts and staged RAM experts share the exact same base pointer and `col_stride`, allowing `exec_layer_burst_chain_buckets` to set `w3d->ne[2] = sp->n_slots + sp->n_scratch` and run one GPU `MUL_MAT_ID` without allocating an extra graph or merging across devices.

Scratch slots are allocated **only** on single-chunk device subpools (or the primary chunk when a subpool uses multiple chunks) where GPU execution is supported; CPU/RAM subpools set `n_scratch = 0`.

### 2.2 Minimum Pool Size Threshold & Triple Cap

Tiny test pools or heavily constrained subpools must not lose scarce permanent slots or fail pool allocation due to scratch overhead:

1. **Minimum pool threshold**: If `n_total < 32` (for example 2, 5, or 16 total slots in unit-test or extreme memory setups), `n_scratch = 0` (feature disabled for that subpool).
2. **Triple cap** (when `n_total >= 32`):
   $$n_{\text{scratch}} = \min\!\left(K_{\max},\; \left\lfloor 0.05 \cdot n_{\text{total}} \right\rfloor,\; \left\lfloor \frac{32\text{ MiB}}{S_{\text{exp}}} \right\rfloor\right)$$
   where:
   - $K_{\max} = 8$ (caps per-layer decode misses worth staging),
   - $0.05 \cdot n_{\text{total}}$ bounds capacity sacrifice to at most 5% of total slots,
   - $\lfloor 32\text{ MiB} / S_{\text{exp}} \rfloor$ bounds absolute VRAM overhead per subpool (using single-expert byte size $S_{\text{exp}}$; if `S_exp > 32 MiB`, `n_scratch = 0`).

Examples:
- Qwen4-35B-A3B (`S_exp ≈ 1.8 MiB`) on a large GPU pool: $\lfloor 32 / 1.8 \rfloor = 17$, capped at $K_{\max} = 8$ slots (`~14 MiB`).
- DeepSeek (`S_exp ≈ 12.8 MiB`): capped at $\lfloor 32 / 12.8 \rfloor = 2$ slots (`~25.6 MiB`).
- Tiny unit test pool (`n_total = 2`, `5`, or `16`): `n_total < 32` -> `n_scratch = 0`.

---

## 3. Ownership Boundary & Pinning Lifecycle

### 3.1 Strict Scheduler vs. Compute Thread Separation

- **`expert_scheduler` (`slots_`, `dir_`, `alloc_or_evict`, `move_worker`)**:
  - Sees **only** `[slot_begin, slot_begin + n_slots)`.
  - `slot_count` / permanent residency accounting, eviction scoring, reactive promotion, and lookahead prefetch never allocate, read, write, or evict `[n_slots, n_slots + n_scratch)`.
- **Compute thread (`exec_layer_burst_chain_buckets` in `src/backend/minigraph_exec.cpp`)**:
  - Sole writer and consumer of `[n_slots, n_slots + n_scratch)`.
  - Writes transient staged slot indices `n_slots + j` directly into the local token/expert mapping table for that layer invocation, bypassing `subpool_of_slot` (which only indexes scheduler-managed global slots).
  - Never enters staged `(layer, expert)` pairs into `dir_` as device-resident replicas.

### 3.2 Source RAM Pinning Reuse

Source experts in RAM must stay pinned until the async H2D copy and subsequent GPU compute finish:

- The normal layer execution path already acquires `pin_layer()` handles (`pins`, keeping `refcount >= 1` on source RAM slots) and releases them (`unpin`) only **after** `ggml_backend_synchronize(t.be)` completes at layer end.
- Decode scratch-slot DMA reuses these existing `pins` handles directly: because `pin_layer()` protects every resolved RAM source slot across `ggml_backend_tensor_set_async(...)` -> `ggml_backend_graph_compute_async(...)` -> `ggml_backend_synchronize(t.be)`, the scheduler/evictor cannot reclaim or overwrite a source RAM slot mid-DMA.

---

## 4. Transport (`ggml_backend_tensor_set_async`) & Concurrency Control

### 4.1 Stream-Ordered Async Copy

Each staged RAM expert requires copying its SoA columns (`col_0`, `col_1`, ..., e.g. gate/up/down weights) from the pinned host slice (`col_slice_ptr`) into `(n_slots + j) * col_stride` of the device subpool's column tensor:

- Calls `ggml_backend_tensor_set_async(t.be, col_tensor, src_host_ptr, dst_byte_offset, col_bytes)` per SoA column.
- **Why `ggml_backend_tensor_set_async`**:
  - **CUDA** (`ggml_backend_cuda_set_tensor_async`): issues `cudaMemcpyAsync(..., cudaMemcpyHostToDevice, cuda_ctx->stream())` directly on the backend's compute stream.
  - **Vulkan** (`ggml_backend_vk_set_tensor_async`): enqueues via `ggml_backend_vk_set_tensor_2d_async` ahead of compute on the Vulkan backend queue/command buffer.
  - **Strict FIFO ordering without extra events**: because copies and `ggml_backend_graph_compute_async` execute in-order on the same backend stream/queue, GPU kernels in `MUL_MAT_ID` observe completed weights with zero extra synchronization primitives and zero lock/bounce-ring contention against `move_worker`'s dedicated async DMA stream.

### 4.2 Atomic `scratch_busy` Guard & Lock-Free Fallback

Because `subpools_` is stored in `std::vector<subpool_t>` (which can reallocate during initialization and move elements), raw `std::atomic<bool>` cannot be embedded directly inside `subpool_t`. Each `subpool_t` therefore holds a movable handle (such as `std::unique_ptr<std::atomic<bool>>` initialized alongside `n_scratch`, or a parallel array indexed by subpool index):

- **Acquire (non-blocking)**: `!scratch_busy->exchange(true, std::memory_order_acquire)`.
- **Hold across sync**: Managed by an RAII guard whose lifetime spans `ggml_backend_tensor_set_async`, `ggml_backend_graph_compute_async`, and `ggml_backend_synchronize(t.be)`.
- **Release (`store(false, std::memory_order_release)`)**: Executed **only after `ggml_backend_synchronize(t.be)` returns** (including error/early-return paths that synchronize before releasing). Never release immediately after enqueuing async work, or another concurrent slot/stream could overwrite the tail slots while the first GPU command buffer is still reading them.
- **Contention fallback**: If `exchange(true)` returns `true` (another slot/request already holds the subpool's scratch region), **never spin or wait**—immediately fall back to the normal mixed GPU+CPU in-place path (`build_mix_plan`).

---

## 5. Trigger Gate & Interaction with `hw_profile_store` / `expert_stats`

### 5.1 Four-Part Trigger Gate (Evaluated Before `build_mix_plan`)

All four conditions must hold to take the decode scratch-slot DMA path:

1. **Batch size bound**: `n_t <= 8` (decode / tiny speculative verify batches).
2. **Topology match**: Only one GPU target subpool has resident hits for this layer, all remaining missing experts (`1 <= k <= sp->n_scratch`) live in RAM, and no other non-RAM device pools participate in the layer (preserving `single_dev_target == true`).
3. **Hardware cost model gate (`hw_profile_store`)**:
   $$T_{\text{dma}}(k \cdot S_{\text{exp}}) + T_{\text{gpu}}(k, n_t) < T_{\text{cpu}}(k, n_t) + T_{\text{mixed\_overhead}}$$
   where:
   - $T_{\text{dma}}(k \cdot S_{\text{exp}})$ is predicted by `hw_profile_store::predict_dma_ns(dev, k * S_exp)` (reflecting observed PCIe H2D throughput and `50 us` floor),
   - $T_{\text{gpu}}(k, n_t)$ and $T_{\text{cpu}}(k, n_t)$ come from `hw_profile_store::predict_expert_work_ns_unlocked(...)` (or equivalent helper),
   - $T_{\text{mixed\_overhead}} \approx 0.35\text{ ms}$ models the fixed cross-device synchronization, CPU bucket dispatch, and `[MoE + Tail]` fusion break cost avoided by staying single-device.
4. **Concurrency guard acquired**: `!sp->scratch_busy->exchange(true, std::memory_order_acquire)`.

If any condition fails, execution proceeds transparently along the existing `build_mix_plan` path.

### 5.2 Orthogonal to `expert_stats` (`lfu_scores_`, `hl = 2048`)

- Decode scratch-slot DMA is purely a **short-term execution transport optimization**.
- It does **not** alter how `expert_stats_tracker` records token activations (`lfu_scores_` with `hl = 2048` decay, `adaptive_scores_` with `hl ≈ 64`, `ema_scores_`, `markov_counts_`) and does **not** promote scratch experts into `dir_`.
- Steady-state VRAM residency remains governed exclusively by `alloc_or_evict` / `maybe_promote_reactive` / `maybe_prefetch_ahead`.

### 5.3 Profile Anti-Pollution Rule

When `exec_layer_burst_chain_buckets` takes the decode scratch-slot DMA path, **do not call `sched.record_compute_sample(...)`** for that layer.

Because `ggml_backend_tensor_set_async` is queued on the same backend stream right before `ggml_backend_graph_compute_async`, the measured `dev_wall_ns` (`sync_t1 - submit_t0`) includes H2D copy latency for `k` experts. Feeding that inflated wall time into `hw_profile_store::record_compute` would corrupt `compute_ns_per_tok_mb` and `base_overhead_ns`, distorting `optimal_dev_work_share` and future trigger gates.

---

## 6. Decode Sync/Graph Overhead & Phased Implementation Order

### 6.1 Root-Cause Breakdown of Fixed Per-Layer Overhead (`~45-50 ms/vf`)

On Qwen4-35B-A3B (`40` main + `3` MTP = `43` layers), the `~45-50 ms/vf` fixed scheduling and host-sync overhead ([`QWEN4_35B_A3B_BENCHMARK.md`](QWEN4_35B_A3B_BENCHMARK.md) §10.3) equals `~1.05-1.16 ms/layer`. Source inspection across `src/backend/minigraph_exec.cpp` and `third_party/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu` isolates three concrete contributors:

1. **Hidden synchronous `cudaStreamSynchronize` calls (`4-7/layer`, `~180-300/vf`)**:
   - Upstream CUDA buffer operations (`ggml_backend_cuda_buffer_memset_tensor`, `ggml_backend_cuda_buffer_set_tensor`, and `ggml_backend_cuda_buffer_get_tensor`) each call `cudaStreamSynchronize(cudaStreamPerThread)`.
   - Even with 100% VRAM hits and zero CPU rounds, a single layer triggers:
     - **Router ID readback**: `host_image` calls `ggml_backend_tensor_get_async` + `ggml_backend_synchronize(be)` (`+1` hard sync, starting GPU idle bubble).
     - **Synchronous `t.acc` zeroing**: `minigraph_exec.cpp` calls `ggml_backend_tensor_memset(t.acc, 0, 0, acc_bytes)` when `arena_map == nullptr` (CUDA), including unnecessarily when `direct_out == true` (`!direct_out && single_dev_target && ...` falls into the `else` branch) (`+1` hard sync).
     - **Synchronous control-plane leaf uploads**: `bucket_upload_leaf` uses `tensor_write_host` (`ggml_backend_tensor_set`), issuing `1-4` sequential hard syncs per GPU round (`ids_leaf`, plus `cur` gather indices, routing weight gather indices, and `SET_ROWS` scatter indices when not `tok_full`/`cell_full`/`direct_out`) (`+1` to `+4` hard syncs).
     - **Layer-end synchronization & Tier-2 break fallback**: `ggml_backend_synchronize(t.be)` at layer end (`+1` hard sync); when mixed CPU+GPU execution breaks Tier-2 fusion, `exec_fused_tail_and_head` -> `run_dense_subgraph` -> `ggml_backend_graph_compute` adds another host sync (`+1` hard sync).
2. **CUDA Graph 0% hit rate & wasted compatibility checks**:
   - `ggml-cuda.cu` keys graphs by `cgraph->nodes[0]` pointer (`ggml_cuda_graph_get_key`) and requires identical node/src `data`, `ne`, and `nb` across two consecutive warmup calls before capture (`ggml_cuda_graph_update_required`).
   - Rebuilding `t.gf` via `ggml_new_graph_custom` + `ggml_new_tensor_*` on every layer changes `nodes[0]` per layer, forcing `~1,200+` individual kernel launches/vf (`43 layers * ~30 ops`) plus wasted `ggml_cuda_graph_check_compability` and per-node `memcpy`/`memcmp` property scans.
3. **Host-side serial bubble while GPU is idle**:
   - Between `host_image` sync and `ggml_backend_graph_compute_async`, GPU sits idle while the host runs `pin_layer`, `build_mix_plan`, per-layer container allocations (`std::vector`, `std::unordered_map`, `std::unordered_set`), `select_relays` scans over `route_b_relays()`, and the synchronous `bucket_upload_leaf` calls above.

### 6.2 Phased Implementation Order

1. **Phase 1 — Async Control-Plane Uploads & Sync Elimination (`src/backend/minigraph_exec.cpp`)** *(lowest risk, foundation for Phase 2)*:
   - Skip `t.acc` allocation/zeroing when `direct_out == true`.
   - Replace synchronous `ggml_backend_tensor_memset` on small decode `t.acc` with stream-ordered async zeroing on `t.be` (avoiding `cudaStreamPerThread` + `cudaStreamSynchronize`).
   - Replace per-leaf synchronous `bucket_upload_leaf` (`tensor_write_host`) with pinned-staging (`g_pinned_h2d`) stream-ordered `ggml_backend_tensor_set_async` coalesced into a single contiguous slice of `t.stage` right before `ggml_backend_graph_compute_async`, cutting `3-5` hard syncs/layer down to `0` before compute.
   - Trim host-side serial bubble overhead (index `route_b_relays()` by layer instead of scanning every call; reuse `thread_local` scratch containers).
2. **Phase 2 — Decode-Time Tail Scratch-Slot DMA (`src/backend/scheduler.h/.cpp`, `src/backend/minigraph_exec.cpp`)** *(builds directly on Phase 1)*:
   - Implement §§2–5 of this document (`n_total >= 32` + triple cap, strict scheduler boundary, `pin_layer()` reuse, per-column `ggml_backend_tensor_set_async`, atomic `scratch_busy` RAII guard, `hw_profile_store` gate, anti-pollution skip of `record_compute_sample`).
   - Restores `single_dev_target == true` and Tier-2 `[MoE(L) + Tail(L) + Head(L+1)]` fusion, eliminating both the `~15-20 ms/vf` mixed CPU tail tax and the extra `exec_fused_tail_and_head` sync—leaving **1 `host_image` sync + 1 batched async submission per GPU layer**.
3. **Phase 3 — Fixed-Topology Decode Graph Reuse & Native CUDA Graph Capture** *(medium/long-term ceiling)*:
   - Persist per-`(layer, n_t)` `ggml_context` + `ggml_cgraph` for steady decode shapes (such as `n_t = 1` or MTP `n_t = 4`) with fixed `w3d->ne[2] = n_slots + n_scratch` and invariant `stage`/`arena` offsets and `ggml_tensor*` addresses.
   - Refresh only dynamic buffer contents (`ids_slot`, staged scratch expert weights) via `ggml_backend_tensor_set_async` without changing node pointers or tensor shapes, enabling `ggml-cuda` native CUDA Graph capture and replay of `[MoE(L) + Tail(L) + Head(L+1)]` (`~1,200+` individual kernel launches/vf down toward `~43` `cudaGraphLaunch` calls/vf).

### 6.3 Build & Profiling Strategy

- **Do not pre-compile `StreamMoE_dump_dbg` for a pre-change timer baseline**: the Phase 1 and Phase 2 bottlenecks are directly verified in source and already anchored by the `~98.3 ms/vf` baseline in [`QWEN4_35B_A3B_BENCHMARK.md`](QWEN4_35B_A3B_BENCHMARK.md) (`STREAM_MOE_TMR` in existing dbg builds also currently buckets `n_t == 1` as decode while sending MTP `n_t = 4` into `*_pre`).
- **Implement Phase 1 + Phase 2 together, then compile once**: land both phases cleanly (optionally widening `#ifdef STREAM_MOE_TEMP` `STREAM_MOE_TMR` decode checks from `n_t == 1` to `n_t <= 8` in passing), run a single synchronized `.\build.bat llamalibs dual` (updating `StreamMoE`, `StreamMoE_dump`, and `upstream_dump` together), and run regression + decode benchmarks.
- **Defer dbg / `nsys` profiling until after Phase 1 + Phase 2**: only build `StreamMoE_dump_dbg` (`STREAM_MOE_TMR=1`) or capture an `nsys` timeline afterwards if fine-grained millisecond accounting is needed before starting Phase 3.

---

## 7. Verification Plan (Post-Implementation)

After implementation (and synced `.\build.bat llamalibs dual` build), verify against existing StreamMoE gates:

1. **Unit tests**: Verify `n_scratch == 0` when `n_total < 32`, triple cap arithmetic for small/large `S_exp`, atomic `scratch_busy` contention fallback, and `slots_` / `dir_` invariant isolation.
2. **Numerical baseline**: Run `baseline_regression/run_baseline.bat` and `tools/run_export.js` ensuring Gemma 129-token prefill cosine gate (`>= 90%` tokens with `cos >= 0.99`) and mixed-pool smoke test (`tools/smoke_cli.js`) pass unchanged.
3. **Decode benchmark**: Compare decode throughput and host sync / graph break fraction on Qwen4-35B-A3B under memory-constrained `RAM + GPU` pools (with `--cache-ram 0`) against the [`QWEN4_35B_A3B_BENCHMARK.md`](QWEN4_35B_A3B_BENCHMARK.md) baseline (`~98.3 ms/vf`), confirming reduced mixed-execution stalls and stable `hw_profile.json` calibration.
