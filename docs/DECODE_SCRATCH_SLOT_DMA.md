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
