# Contract: Context Lifecycle, Speculative Decoding, and Server Hooks

## Covered Upstream Files

- `include/llama.h`
- `common/common.h`
- `common/common.cpp`
- `common/speculative.h`
- `common/speculative.cpp`
- `src/llama-context.h`
- `src/llama-context.cpp`
- `src/models/dflash.cpp`
- `tools/server/server-context.cpp`

## Contracts

### 1. `llama_context` Graph Reserve, Begin-Graph, Callback, and Encode/Decode Hooks

- **Upstream Anchor**: `stmoe_routeb_lctx_*` and `stmoe_prefill_*` fragment anchors in `src/llama-context.cpp` / `.h` and `include/llama.h`.
- **StreamMoE Invariant**:
  - `stmoe_routeb_lctx_reserve.frag` / `begingraph.frag` / `cb.frag` / `process.frag` / `encode.frag` notify the Route-B engine of ubatch metadata, graph reserve vs. execute transitions, and PLE prompt wave prefetching.
  - `llama_model_params` carries `const char * dense_placement` via `stmoe_routeb_llama_params.frag`.
- **Breakage Mode on Upstream Change**: Upstream refactors to `llama_context::decode`, `graph_reserve`, `process_ubatch`, or new scratch/cache reuse passes (e.g. `#33473` prefill scratch as MoE cache) can bypass `begingraph` notifications or clash with Route-B's own prefill borrow/pool memory.
- **Verification**: Run Route-B prefill + decode + `StreamMoE_dump` prefill export and confirm all hooks fire in order.

### 2. Draft Model Placement & Compute Buffer Isolation

- **Upstream Anchor**: `common/common.h`, `common/common.cpp`, `common/speculative.h`, `common/speculative.cpp`, `tools/server/server-context.cpp` (`stmoe_routeb_spec_*.frag`, `stmoe_routeb_ctx*.frag`).
- **StreamMoE Invariant**:
  - Draft models support independent `--draft-dense-placement` and `--draft-expert-pools` (including CPU-only draft alongside GPU-placed target, or split Vulkan/CUDA pools).
  - Encoder-decoder / DSpark draft `n_ubatch` is capped so shared `lm_head` does not overflow VRAM.
  - **Critical Rebase Watchpoint**: Upstream `#34202` shares compute buffers between draft and target contexts. When draft and target use different physical placement devices or independent Route-B pools, shared compute buffers must be verified (or disabled when incompatible) so draft graph execution never collides with target's `ggml_backend_sched` or device buffers.
- **Breakage Mode on Upstream Change**: VRAM OOM, cross-device buffer mismatch, or corrupted draft logits when running `dspark` with decoupled `--draft-dense-placement`.
- **Verification**: Run DeepSeek-V4.1 + DSpark (`CPU` draft and `CUDA0`/`Vulkan0` draft) with `n_max=3` over 192+ token decode and verify acceptance rate, zero DMA warnings, and coherent text.

### 3. DSpark / DFlash Pascal FP32 Accumulation Guard

- **Upstream Anchor**: `llama_model_dflash::graph<true>::graph()` in `src/models/dflash.cpp`.
- **StreamMoE Invariant**: `ggml_prec_set_acc(cur, GGML_PREC_F32)` on the `fc` projection prevents FP16 cuBLAS overflow (`> 65504`) and NaN on Pascal (`sm_60`) when `n_tokens > 8` with deep-layer DeepSeek hidden states.
- **Breakage Mode on Upstream Change**: Removing or moving the `fc` projection without preserving `GGML_PREC_F32` reintroduces NaN in DSpark draft logits on P100.
- **Verification**: Run DSpark on P100 with `n_tokens > 8` (prefill/verify) and verify finite logits and non-zero draft acceptance.

### 4. Server Slot Speculative Statistics & Lifetimes

- **Upstream Anchor**: `stmoe_routeb_sc_slot_stats.frag`, `stmoe_routeb_sc_dtor_stats.frag`, `stmoe_routeb_slot_stats_sync.frag`, `stmoe_prefill_server_nout.frag` in `tools/server/server-context.cpp`.
- **StreamMoE Invariant**: Per-request `n_call_accept` and `draft_hits` histogram are synced from `common_speculative` into server slot timings and logged on teardown.
- **Breakage Mode on Upstream Change**: Changes to `server_slot` lifecycle, speculative step loop, or `server_task_result_cmpl_final` timing fields require updating the 3 server-context fragments.
- **Verification**: Query `llama-server` with speculative decoding enabled and inspect JSON `timings` fields.
