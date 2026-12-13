[English](DECODE_SCRATCH_SLOT_DMA.md) | [简体中文](DECODE_SCRATCH_SLOT_DMA.zh-CN.md)

# Decode-Time Tail Scratch-Slot DMA Design

> **Status**: Phase 1 & Phase 2 implemented and verified (`c0e7fd7`); **P3-A** implemented (`249b5a3`) + Pascal CUDA Graph gate enabled in `patches/streammoe-macros.patch`; **P3-B** deferred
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

1. **Phase 1 — Async Control-Plane Uploads & Sync Elimination (`src/backend/minigraph_exec.cpp`)** *(Completed, `c0e7fd7`)*:
   - Skips `t.acc` allocation/zeroing when `direct_out == true`.
   - Replaces synchronous `ggml_backend_tensor_memset` on small decode `t.acc` (`<= 256 KiB`) with stream-ordered async zeroing (`g_pinned_zero`) on `t.be` (avoiding `cudaStreamPerThread` + `cudaStreamSynchronize`).
   - Replaces per-leaf synchronous `bucket_upload_leaf` (`tensor_write_host`) with dedicated pinned-staging (`g_pinned_stage_h2d`) stream-ordered `ggml_backend_tensor_set_async` coalesced into a contiguous slice of `t.stage` right before `ggml_backend_graph_compute_async`, cutting `3-5` hard syncs/layer down to `0` before compute.
   - Trims host-side serial bubble overhead (indexes `route_b_relays()` by layer and reuses `thread_local` scratch containers), improving Qwen4 DSH 28-step MTP decode latency from `98.13` to `90.53 ms/vf` (`-7.7%`).
2. **Phase 2 — Decode-Time Tail Scratch-Slot DMA (`src/backend/scheduler.h/.cpp`, `src/backend/minigraph_exec.cpp`)** *(Completed, `c0e7fd7`)*:
   - Implemented §§2–5 of this document (`n_total >= 32` + triple cap, strict scheduler boundary, `pin_layer()` reuse, per-column `ggml_backend_tensor_set_async` via dedicated `g_pinned_scratch_h2d`, atomic `scratch_busy` RAII guard, `hw_profile_store` gate, anti-pollution skip of `record_compute_sample`).
   - Added full-group residency guard (`reg.n_slots >= g_total_experts` reserves `0` scratch slots, restoring Qwen4 MTP `group 3` to full `256/256` slots) and `hw_profile`-adaptive `n_scratch` reservation (`should_reserve_decode_scratch_slots`, auto-gating off on P100 PCIe 3.0 + 16-core DDR4 where parallel CPU in-place compute beats PCIe H2D and restoring all `14,600` resident slots).
3. **Phase 3 — Fixed-Topology Decode Graph Persistence & Native CUDA Graph Capture** *(Split into P3-A + deferred P3-B)*:
   - **P3-A — Fixed-Topology Decode Graph Persistence & Native CUDA Graph Capture (Pure-GPU + ~80% Mixed Layers)** *(Completed, `249b5a3` + `patches/streammoe-macros.patch`)*:
     - **Batch Gate & Prefill Skipping (`n_t <= 8`)**: Gated strictly by `n_t <= 8` (aligned with `MMVQ_MAX_BATCH_SIZE = 8` and Phase 2, covering standard `n_t = 1` decode and `n_t = 2..8` MTP / speculative verify). All `n_t > 8` prefills skip P3-A completely and remain on compact token-subset `build_mix_plan` (prefill is compute-bound, `n_t` varies across prompts, and padding to `[w_cap, n_t]` would inflate intermediate memory and compute). Ultra-short prefills (`n_t <= 8`) require no dedicated `is_prefill` flag: `ggml-cuda` requires 2 consecutive property-identical calls (`warmup_complete`) before `cudaStreamBeginCapture`, so one-shot short prompts pay zero capture tax, and any topology change relative to decode increments `route_b_build_id()` to automatically invalidate the cache entry.
     - **Unified Fixed-Width `w_cap` + `ids_slot = -1` Layout (Covering Pure-GPU & ~80% Mixed Layers)**: On P100 mixed pools (`CUDA0:8192,RAM:24576`), ~80.6% of decode layers run mixed GPU+CPU; persisting only `single_dev_target` would leave ~80% of layers uncaptured. P3-A fixes the persisted GPU MoE graph to `[w_cap, n_t]` (`w_cap = n_k(layer)`, `w3d->ne[2] = sp->n_slots + sp->n_scratch`, `tok_full == true`):
       - **Pure-GPU layers (`single_dev_target == true`)**: persist one fused `[MoE(L) + Tail(L) + Head(L+1)]` (or `[MoE(L) + Tail(L)]` when head cannot fuse) `ggml_context` + `ggml_cgraph` writing directly to `moe_out`.
       - **Mixed layers (`GPU + CPU`)**: persist two separate fixed-topology GPU graphs:
         1. **GPU `MoE(L)` graph** at fixed `[w_cap, n_t]` writing into fixed-address `t.acc` (no sparse `SET_ROWS` scatter needed since `n_active == n_t`, and direct fold overwrite eliminates `t.acc` pre-zeroing). CPU-assigned (or future pruned) slots are filled with `ids_slot = -1`, `ids_exp = 0` (and `weight = 0.0f` when host-staged weights are used): `ggml-cuda` `mmvq.cu` natively checks `if (id < 0)` and writes `0.0f` immediately with zero HBM2 weight reads and zero MACs, while CPU `build_mix_plan` natively ignores `e < 0`.
         2. **Dense `[Tail(L) + Head(L+1)]` graph** executed after CPU completes RAM experts and merges into `moe_out`, reusing a persistent `ggml_cgraph` whose `nodes[0]` and `plan_tail->tail` / `plan_head_next->head` tensor pointers remain invariant while `llama_context` reuses the graph (`res->can_reuse(gparams)`).
     - **Cache Key, Epoch Invalidation, Stage Layout & `uid` Safety**:
       - Invalidate and replace in-place per `(layer, mode)` whenever `route_b_build_id()` changes (incremented on every `layout_arena()` / graph rebuild) or when `subpool`, `dev_buf`, `w_cap`, `n_t`, or `moe_out->data` changes—retaining only the active generation so varying prompt lengths never accumulate stale graphs.
       - Freeze `t.stage` offsets (fixed offset for `ids_slot`, plus optional fixed offset for future host-rewritten `weights` / `ids_exp`), refreshing only buffer bytes via `g_pinned_stage_h2d` + `ggml_backend_tensor_set_async` before `ggml_backend_graph_compute_async`.
       - Leave `cgraph->uid = 0` unless every node and `src[j]` (`data`, `ne`, `nb`, `op_params`) is proven invariant across steps within the same `build_id`, so `ggml_cuda_graph_update_required` safely catches any KV/position metadata changes in `Head(L+1)`.
       - **Backend generality**: Fixed-topology reuse is backend-agnostic and Vulkan-safe (`ids_slot = -1` already passes RX 590 Vulkan0 smoke at `c0e7fd7`); CUDA Graph capture occurs transparently inside `ggml-cuda`.
     - **Compatibility with Future Dynamic Routing / Eq. 4**: Per-`(layer, n_t)` fixed `w_cap` + `ids_slot = -1` + optional fixed `t.stage` weight slot natively supports static per-layer $k_l$ + Eq. 4 and dynamic `top_p` ($r(t) \in [k_{\min}, k_{\max}]$ with `w_cap = k_max`).
   - **P3-B — Deferred: Device-Side `dev_slot_table[L][E]` Lookup Kernel** *(evaluate only if post-P3-A profiling shows per-layer `host_image` readback + host lookup bubble remains significant, e.g., > 10–15 ms/vf)*:
     - Maintain a GPU-resident residency table `dev_slot_table[n_layer][n_expert]` (`~41 KiB` for Qwen4) updated on scheduler promote/evict (`local_slot >= 0` for VRAM hit, `-1` for RAM miss).
     - Run a lightweight CUDA lookup kernel to map `selected_experts -> ids_slot` on GPU (mathematically lossless: GPU skips `-1` via `mmvq`, CPU still computes RAM misses; 100%-VRAM-hit layers can avoid host wakeup).
     - Lossy device-aware gating (dropping cold RAM experts) is explicitly **out of scope / deferred** to preserve deterministic, cache-state-independent reproducibility; if ever explored later, it belongs in this same kernel with mandatory per-token core protection (`rank < k_core` or $p_i \ge \tau_{\text{must}}$ never dropped) and raw-router-only `expert_stats` telemetry to prevent scheduler starvation.

### 6.3 Build & Profiling Strategy

- **Do not pre-compile `StreamMoE_dump_dbg` for a pre-change timer baseline**: the Phase 1 and Phase 2 bottlenecks are directly verified in source and already anchored by the `~98.3 ms/vf` baseline in [`QWEN4_35B_A3B_BENCHMARK.md`](QWEN4_35B_A3B_BENCHMARK.md) (`STREAM_MOE_TMR` in existing dbg builds also currently buckets `n_t == 1` as decode while sending MTP `n_t = 4` into `*_pre`).
- **Implement Phase 1 + Phase 2 together, then compile once**: land both phases cleanly (optionally widening `#ifdef STREAM_MOE_TEMP` `STREAM_MOE_TMR` decode checks from `n_t == 1` to `n_t <= 8` in passing), run a single synchronized `.\build.bat llamalibs dual` (updating `StreamMoE`, `StreamMoE_dump`, and `upstream_dump` together), and run regression + decode benchmarks.
- **Defer dbg / `nsys` profiling until after Phase 1 + Phase 2**: only build `StreamMoE_dump_dbg` (`STREAM_MOE_TMR=1`) or capture an `nsys` timeline afterwards if fine-grained millisecond accounting is needed before starting Phase 3.

### 6.4 P3-A+ Hot-Path Metadata Caching & Host Overhead Elimination (`H1–H9`)

Fine-grained `STREAM_MOE_TMR=1` profiling on P100 (`CUDA0:8192,RAM:24576`, `temp=0`, `--spec-type draft-mtp`, `4c369ea`) measured exact decode waterfalls across Workload A (3-turn short ctx: `eval_dec = 81.67 ms/vf`) and Workload B (DSH 5-step `14k–22k` ctx: `eval_dec = 82.28 ms/vf`):
- **GPU compute**: `~50–53 ms/vf` (`gpu_fold_th_exec_dec 28.32 / 31.10`, `gpu_pure_sync_dec 9.13 / 9.64`, `head_dec 7.25 / 7.53`, `eval_tail_&_ple 4.61 / 5.05`).
- **CPU MoE compute (overlapped with GPU `MoE(L)`)**: `cpu_moe_dec = 13.56 / 13.88 ms/vf` (~83% mixed layers).
- **Router ID readback (P3-B target)**: `router_read_dec = 0.47–0.48 ms/vf` (`0.011 ms/layer`), confirming **P3-B remains deferred**.
- **Host preparation & dispatch overhead (`~12–14 ms/vf`)**: `chain_rounds_dec = 4.42–4.52`, `gpu_fold_th_prep_dec = 3.57–3.63`, `relay_dec = 1.89–2.06`, `burst_host_self = 1.93–2.00`, `pin_dec = 2.15` (warm DSH).

To reclaim host-side orchestration tax cleanly across all MoE models without altering numerical behavior:

1. **H1 — Defer & elide Tier-2 incoming relay host sync (`skip_h2d_sync_dev`)**: Pass `dev_name` to `dispatch_relay_batch(..., dev_name)` in `dispatch_tier2_incoming_relays`, and only dispatch Tier-2 incoming relays after P3-A graph lookup/build succeeds right before submitting `t.gf` / `fentry.gf` (eliminating `40+` hidden `cudaStreamSynchronize` barriers per verify step while keeping `g_pinned_h2d` race-free). Also reuse `thread_local` flat containers inside `dispatch_relay_batch`.
2. **H2 — Cache Tier-2 fusion checks & pre-filtered relay lists in `g_p3a_cache`**: Cache `p3a_tier2_meta_t` per `(chain_key, layer, next_layer, be)` (validated by `build_id`, `moe_out_same_dev`, `plan_tail`, `plan_head_next`, `graph_cap`, `base_nodes`), storing `tier2_fusion_check_t` plus static `incoming_relays` / `outgoing_relays` vectors so hits skip `is_segment_on_device`, `ggml_backend_supports_op`, `std::unordered_set` allocations, and `select_relays` scans.
3. **H3 — Cache MoE closure geometry metadata in `g_p3a_cache`**: Cache `p3a_closure_meta_t` per `(chain_key, layer)` (validated by `build_id`, `ex`), precomputing `lsum`, `max_out`, `ids`, `d_out`, `d_in`, `ext_ref`, `n_per_slot`, `extra_per_active_f32`, `moe_out`, `moe_out_host`, `moe_out_contiguous`, and `zero_safe` once per graph rebuild instead of repeating 7 linear/$O(N^2)$ scans per layer.
4. **H4 — Static `ggml_backend_dev_t` `SET_ROWS` capability cache**: Cache `ggml_backend_dev_supports_op(..., GGML_OP_SET_ROWS)` per backend device instead of allocating 4 probe tensors per layer.
5. **H5 — Replace per-layer `std::unordered_map<uint32_t, ...>` with flat `thread_local` vectors & lazy `gf_cpu`**: Replace `dev_targets`, `pool_bump`, `hw_dev_tok_hits`, `hw_dev_submit_t0`, `hw_dev_probed`, `hw_dev_n_exp` with a single `thread_local` flat slot vector, allocate `gf_cpu` lazily only when `has_cpu_round == true` (cap `512` for `n_t <= 8`), and reuse `thread_local` `dev_accs`/`accs`.
6. **H6 — Reuse `thread_local` containers across `exec_moe_closure`, `moe_exec_mul_mat_id`, and `exec_dense_head`**: Reuse `ids_host`, `ids_compact`, `keys`, `pins`, `layers`, `active_layers`, `executed_relays`, and pass `plan->head` by `const &` without copying.
7. **H7 — Key `p3a_slot_id_t` by `n_t` & inline `uploads`**: Include `uint8_t n_t` in `p3a_slot_id_t` (avoiding MTP verify-length eviction) and store up to 16 `p3a_stage_upload_t` items in a fixed `std::array<p3a_stage_upload_t, 16>` inside `p3a_moe_entry_t` so `find_moe` performs zero heap allocations.
8. **H8 — Fast-path `sched.register_pool_device_name`**: Guard per-layer calls with a lightweight `thread_local` `(sched, pool_mask)` check.
9. **H9 — Direct `t.acc_buf` / `t.acc_data` storage**: Store `acc_buf` / `acc_data` on `device_target_t` and skip `ggml_new_tensor_2d(ctx, ...)` on P3-A hits.

### 6.5 Follow-Up Track: VRAM Pool Budget Sweep & Decode Adaptive Promotion Tuning

Compared against Strata (`strata-q4-lite 0.1.77`) on P100 Qwen4-35B-A3B (`54–60 t/s` DSH average with `11.28 GiB` / `5,799` VRAM slots + aggressive `every 2 steps / 192 swaps / decay 0.92` reaching `94–97%` hit rate):
- **Step A (Hardware-bound parameter check)**: After `P3-A+` (`H1–H9`), sweep `CUDA0` expert pool size on P100 (`CUDA0:10240,RAM:24576` and `CUDA0:10752,RAM:24576`, checking peak VRAM headroom below 16 GiB) on DSH 5-step replay to measure mixed-layer reduction (`83% -> ~25-40%`) and `cpu_moe_dec` collapse.
- **Step B (Decode adaptive promotion tuning)**: Evaluate offline trace simulation / analytical tuning of `maybe_promote_reactive` (`admit_margin = 1.12`, promotion cadence, half-life `hl`) to understand how much faster decode residency converges without thrashing.

---

## 7. Verification Plan (Post-Implementation)

After implementation (and synced `.\build.bat llamalibs dual` build), verify against existing StreamMoE gates:

1. **Unit tests**: Verify `n_scratch == 0` when `n_total < 32`, triple cap arithmetic for small/large `S_exp`, atomic `scratch_busy` contention fallback, and `slots_` / `dir_` invariant isolation.
2. **Numerical baseline**: Run `baseline_regression/run_baseline.bat` and `tools/run_export.js` ensuring Gemma 129-token prefill cosine gate (`>= 90%` tokens with `cos >= 0.99`) and mixed-pool smoke test (`tools/smoke_cli.js`) pass unchanged.
3. **Decode benchmark**: Compare decode throughput and host sync / graph break fraction on Qwen4-35B-A3B under memory-constrained `RAM + GPU` pools (with `--cache-ram 0`) against the [`QWEN4_35B_A3B_BENCHMARK.md`](QWEN4_35B_A3B_BENCHMARK.md) baseline (`~98.3 ms/vf`), confirming reduced mixed-execution stalls and stable `hw_profile.json` calibration.
4. **P3-A & Pascal CUDA Graph verification (2026-12-13, completed)**:
   - **Unit & RX 590 Vulkan0 checks**: `.\build.bat test StreamMoE` (`check_tensor_data`: 100 files, 0 violations; `8/8` ctest pass) and `node tools/smoke_cli.js` (Vulkan0 + RAM mixed pool, 6.29s PASS, coherent output).
   - **Determinism / Parity (OLMoE P100, `n=64`, `temp=0, top_k=1`)**: `GGML_CUDA_DISABLE_GRAPHS=1` vs Pascal CUDA Graphs ON produced **`EXACT MATCH: True`** for both Pure-GPU (`CUDA0:8192`) and Mixed (`CUDA0:1536,RAM:8192`).
   - **Capture stability (`GGML_CUDA_GRAPH_DEBUG=1`, P100 Qwen4-35B-A3B)**: `disabling CUDA graphs: 0`; non-MTP `llama-cli` settled to **0 steady-state resets / 0 update failures** (`143` warmup completes); MTP `ctx_tgt` (all 41 layers, `n_t = 4`) captured with **0 steady-state resets / 0 update failures** (`ctx_dft` 1-layer MTP draft resets twice per step as upstream alternates draft step length).
   - **Same-binary back-to-back P100 A/B speedup (`CUDA0:8192,RAM:24576`, vs `GGML_CUDA_DISABLE_GRAPHS=1`)**:
     - `llama-cli` (`n_t = 1`, `c=4096`): **`12.0 -> 13.0 t/s`** (`83.3 -> 76.9 ms/tok`, **`-6.4 ms/step` / `+8.3%`**).
     - `llama-server` MTP (`n_t = 4`, Turn 2+3 ex-stall): **`82.18 -> 77.47 ms/vf`** (**`-4.71 ms/vf` / `+6.1%`**). *(Note: across independent Qwen4 server runs, `.stream_moe.est` residency shifts cause expected acceptance/hash variance unrelated to CUDA Graph.)*
5. **P3-A+ (`H1–H9`) verification & `STREAM_MOE_TMR=1` measurement (2026-12-13, completed)**:
   - **Correctness gates**: `.\build.bat test StreamMoE` (`check_tensor_data` 100 files 0 violations; `8/8` ctest pass in `10.27s`), `node tools/smoke_cli.js` (RX 590 `Vulkan0:5120,RAM:8192` PASS in `6.11s`), and OLMoE P100 parity check (`n=32`, `temp=0`, `seed=1`: `GGML_CUDA_DISABLE_GRAPHS=1` vs ON gave **`EXACT MATCH: True`** for both Pure-GPU `CUDA0:8192` and Mixed `CUDA0:1536,RAM:8192`).
   - **`STREAM_MOE_TMR=1` speedup on P100 (`CUDA0:8192,RAM:24576`, vs `4c369ea` baseline)**:
     - **Workload A (3-turn chat, `640` dec tok / `259.07` vf, `34.39 t/s`)**: `eval_dec` dropped **`81.67 -> 69.84 ms/vf` (`-11.83 ms/vf`, `-14.5%`)** (`gpu_fold_th_prep_dec 3.57 -> 1.19`, `relay_dec 1.89 -> 1.19`, `chain_rounds_dec 4.52 -> 3.85`, `burst_host_self_est 2.00 -> 1.36`, `head_dec 7.25 -> 6.23`, `gpu_fold_th_exec_dec 28.32 -> 25.62`).
     - **Workload B (DSH 5-step `14k–22k` ctx, `1182` dec tok / `417.48` vf, `37.20 t/s` vs `37.02 t/s`)**: `eval_dec` dropped **`82.28 -> 71.54 ms/vf` (`-10.74 ms/vf`, `-13.1%`)** and wall latency dropped **`87.21 -> 76.11 ms/vf` (`-11.10 ms/vf`, `-12.7%`)** (`gpu_fold_th_prep_dec 3.63 -> 1.21`, `relay_dec 2.06 -> 1.27`, `chain_rounds_dec 4.42 -> 3.72`, `burst_host_self_est 1.93 -> 1.41`, `head_dec 7.53 -> 6.63`, `gpu_fold_th_exec_dec 31.10 -> 28.59`; raw `t/s` was bounded by `2.83` vs `3.23` tok/vf greedy draft acceptance across separate server runs).
6. **Widened `CUDA0` pool sweep & decode adaptive promotion analysis on P100 (2026-12-13, completed)**:
   - **VRAM ceiling at `-c 32768 -b 2048 -ub 2048`**: On 16,384 MiB WDDM P100 (`16,280 MiB` free), `CUDA0:10240,RAM:24576` OOMed at init (`h_nextn_dev_alloc` 64 MiB), and `CUDA0:9216,RAM:24576` (9,214 MiB expert pool = 4,618 slots) initialized cleanly but OOMed during Task 0's first `n_t = 2048` prefill ubatch (`ggml-cuda.cu:650`).
   - **Unlocking wider VRAM pools via `-b 512 -ub 512` (DSH 5-step replay, `STREAM_MOE_TMR=1`)**:
     - `CUDA0:8192` (`-b 2048 -ub 2048`, `4,104` slots): prefill `281.50 t/s`, decode `37.20 t/s` (`2.83` tok/vf), `eval_dec = 71.54 ms/vf`, `wall = 76.11 ms/vf`, mixed layers `83.5%`, `cpu_moe_dec = 12.61 ms/vf`, Step 4 `CUDA0` hit `76.6%`.
     - `CUDA0:10240` (`-b 512 -ub 512`, `5,131` slots): peak VRAM `15,027 MiB` (`1,357 MiB` margin), prefill `251.72 t/s`, decode **`39.12 t/s`** (`2.92` tok/vf), `eval_dec = 68.61 ms/vf`, `wall = 74.71 ms/vf`, mixed layers **`75.6%`**, `cpu_moe_dec = 8.33 ms/vf`, Step 4 `CUDA0` hit **`83.1%`**.
     - `CUDA0:10752` (`-b 512 -ub 512`, `5,387` slots / 51.3% of experts): peak VRAM `15,536 MiB` (`848 MiB` margin), prefill `255.24 t/s`, decode **`39.07 t/s`** (`2.87` tok/vf), `eval_dec = 68.21 ms/vf`, **`wall = 73.58 ms/vf`**, mixed layers **`66.1%`**, `cpu_moe_dec = 6.89 ms/vf`, Step 4 `CUDA0` hit **`86.0%`** (Step 5 `78.1%`).
   - **Decode adaptive promotion bottlenecks identified in [`src/pool/expert_stats.cpp`](../src/pool/expert_stats.cpp) & [`src/backend/scheduler.cpp`](../src/backend/scheduler.cpp)**:
     - **Why hit rate plateaus at `78–86%` despite `51.3%` VRAM slots**: `lfu_scores_` uses a long half-life (`hl = 2048` tokens, `exp2(-n_t / 2048)`), is seeded at startup with `64.0 * lifetime_norm` from `.stream_moe.est`, and absorbs huge raw token counts during prefill (`counts[i]` up to `n_t = 512..2048` per layer). Short decode turns (`150–512` tokens) cannot outvote prefill/historical experts quickly.
     - **Why `maybe_promote_reactive` stalls**: Uses `admit_margin = 1.12` (compounded by `miss_cost = 1.25` on unreplicated VRAM victims = effective `1.40x` hurdle), hard-breaks on the first `admit_margin` failure (`scheduler.cpp:2154-2156`), and caps at `per_layer_cap = 8` / `MAX_REACTIVE_IF = 12` globally—insufficient to turn over a working set during fast `~39 t/s` decode (`66%` of layers still suffer `1–3` RAM misses per `n_t = 4` verify step).
     - **Actionable next tuning candidates (for follow-up evaluation)**:
       1. Introduce a dedicated decode-responsive score (`hl = 256..512` tokens or prefill-attenuated weight such as `counts[i] / sqrt(n_t)` when `n_t >= 16`) for VRAM eviction/promotion while keeping `hl = 2048` or `.est` for cold startup/RAM residency.
       2. Lower decode reactive `admit_margin` in `maybe_promote_reactive` from `1.12` to `1.03–1.05` (with `continue` or victim-cache tracking instead of early `break` on cross-layer comparison, or a cooldown window instead of static `1.12x1.25`).
       3. Scale or separate Path A decode budget (`MAX_REACTIVE_IF` / `per_layer_cap`) per device when PCIe H2D is async and overlapped with `MoE(L)`.
7. **Offline C simulation (`S0–S7`) & live P100 decode adaptive promotion (`S1e-throttled`) verification (2026-12-13, completed)**:
   - **Offline C strategy sweep (`temp/sim_promo.c` on 28-step `temp/qwen4_dsh_ids12130540.bin`, 206,871 records, `.est` warm start)**:
     - **`CUDA0:8192` (`4,104` slots = `39.1%`)**: `S0` (`hl=2048`, `.est=64`, `m=1.12`) yielded `75.2%` hit / `13.7%` pure early (`85.0%` / `23.4%` full 28 steps). `S1b` (`hl=256`, `prefill = counts/sqrt(n_t)`, `.est=4`, `m=1.05`, no early break) reached **`87.5%` hit / `30.2%` pure** early (`91.1%` / `41.8%` full), while **`S1e`** (`hl=512`, `prefill = counts/sqrt(n_t)`, `m=1.05`) achieved **`87.1%` / `29.4%` early (`90.6%` / `40.6%` full)** with fewer swaps (`14.0`/`6.0` vs `16.9`/`9.1` swaps/vf). By comparison, Strata-style periodic batch rebalance (`S3a`, `P=2, B=192, d=0.92`) scored `87.7%` / `30.1%` early (`91.3%` / `40.1%` full) at `26.1`/`18.9` swaps/vf, and Belady Oracle (`S7c`) upper bound was `90.7%` / `33.4%` pure early (`95.9%` / `59.6%` full).
     - **`CUDA0:10752` (`5,387` slots = `51.3%`)**: `S0` yielded `86.0%` hit / `25.3%` pure early (`92.3%` / `41.4%` full); `S1b` reached **`93.5%` / `46.5%` pure** early (`95.4%` / `59.0%` full); **`S1e`** reached **`93.4%` / `46.6%` pure** early (`95.3%` / `58.5%` full) at only `11.5`/`5.6` swaps/vf (within `1.3 ms/vf` of Belady Oracle `94.9%` / `51.3%` pure early).
   - **Live P100 A/B finding (`S1b` DMA contention vs `S1e-throttled` winner)**:
     - **Unthrottled `S1b` (`hl=256, MAX_REACTIVE_IF=24, m=1.05` + Path A decode evictions)**: cut mixed layers sharply (`83.5% -> 52.6%` at `8G`; `66.1% -> 28.1%` at `10.75G`), **but** triggered an ~8.5x PCIe/WDDM DMA storm (`waste=10,360` at `10.75G`), regressing `eval_dec` (`69.84 -> 70.64 ms/vf` on 8G-A, `68.21 -> 70.79 ms/vf` on 10.75G).
     - **Final landed **`S1e-throttled`** ([expert_stats.cpp](../src/pool/expert_stats.cpp) + [scheduler.cpp](../src/backend/scheduler.cpp): `hl=512`, `prefill = 1/sqrt(n_t)`, `.est` seed `8.0`, `admit_margin=1.08`, `miss_cost=1.0/1.08`, `MAX_REACTIVE_IF=4`, `per_layer_cap=4`, `continue` instead of `break`, skip speculative Path A evictions when decode VRAM pool is full)**:
       - **`CUDA0:8192` Workload A (3-turn chat, `-ub 2048`)**: `eval_dec` improved **`69.84 -> 67.38 ms/vf` (`-2.46 ms/vf`)**, `wall` improved **`71.82 -> 69.40 ms/vf` (`34.39 -> 35.00 t/s`)**, mixed layers dropped **`84.6% -> 51.3%`**, Turn 2/3 `CUDA0` hit jumped **`75.7%/82.6% -> 92.0%/91.0%`**.
       - **`CUDA0:8192` Workload B (DSH 5-step, `-ub 2048`)**: `eval_dec` improved **`71.54 -> 69.26 ms/vf` (`-2.28 ms/vf`)**, `wall` improved **`76.11 -> 74.46 ms/vf` (`37.20 -> 37.97 t/s`)**, mixed layers dropped **`83.5% -> 52.1%`**, `cpu_moe_dec` dropped **`12.61 -> 6.64 ms/vf`**, Step 4 `CUDA0` hit jumped **`76.6% -> 87.5%`**.
       - **`CUDA0:10752` DSH 5-step (`-b 512 -ub 512`)**: mixed layers dropped **`66.1% -> 26.2%`**, Step 4 `CUDA0` hit reached **`90.2%`**, `cpu_moe_dec` dropped **`6.89 -> 3.20 ms/vf`**, `chain_tail_dec` dropped **`46.77 -> 45.42 ms/vf`** (`waste` halved vs `S1b`, `10,360 -> 5,140`), `eval_dec = 68.73 ms/vf`, `wall = 73.67 ms/vf` (`37.99 t/s`). *(At `10.75G`, `86%` hit is already well balanced between CPU parallel overlap and GPU compute, whereas `8G` enjoys substantial end-to-end speedup.)*
   - **Correctness gates after `S1e-throttled`**: `.\build.bat test StreamMoE` (`check_tensor_data` 100 files PASS; `8/8` ctest pass in `8.30s`), `node tools/smoke_cli.js` (`6.13s` PASS), and OLMoE P100 `EXACT MATCH: True` (`PURE-GPU CUDA0:8192` & `MIXED CUDA0:1536,RAM:8192`).
