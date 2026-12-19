# Contract: GPU Backend Extensions, Async DMA, and Shaders

## Covered Upstream Files

- `ggml/src/ggml-cuda/ggml-cuda.cu`
- `ggml/src/ggml-vulkan/ggml-vulkan.cpp`
- `ggml/src/ggml-vulkan/vulkan-shaders/soft_max_large2.comp`
- `ggml/src/ggml-vulkan/vulkan-shaders/soft_max_large3.comp`

## Contracts

### 1. `stmoe_backend_ext` C ABI Registration (CUDA & Vulkan)

- **Upstream Anchor**: `ggml_backend_cuda_reg_get_proc_address` (`ggml/src/ggml-cuda/ggml-cuda.cu`) via `stmoe_routeb_cuda_dma.frag`; `ggml_backend_vk_reg_get_proc_address` (`ggml/src/ggml-vulkan/ggml-vulkan.cpp`) via `stmoe_routeb_vk_hostmap.frag` and `stmoe_routeb_vk_dma.frag`.
- **StreamMoE Invariant**: Both `ggml-cuda.dll` and `ggml-vulkan.dll` export the `STMOE_BACKEND_EXT_PROC_NAME` proc address returning the backend's async DMA, stream/queue sync, and host-mapped memory function table, enabling `BUILD_SHARED_LIBS=ON` + `GGML_BACKEND_DL=ON` with zero circular DLL dependencies.
- **Breakage Mode on Upstream Change**: Header splits (e.g. `#34725` splitting `common.cuh`) or refactors of `ggml_backend_cuda_context` / `vk_device_struct` / `vk_buffer_struct` internals can break compilation or struct field access inside `stmoe_routeb_cuda_dma.frag`, `stmoe_routeb_vk_dma.frag`, and `stmoe_routeb_vk_hostmap.frag`.
- **Verification**: Build `StreamMoE` (dynamic multi-DLL) and run CUDA0 + Vulkan0 DMA/pool unit and smoke tests.

### 2. CUDA Optional NVML Guard and Pascal CUDA Graph Threshold

- **Upstream Anchor**: NVML `#if __has_include(<nvml.h>)` guard and `ggml_cuda_graph_set_enabled()` in `ggml/src/ggml-cuda/ggml-cuda.cu`.
- **StreamMoE Invariant**:
  1. Missing `<nvml.h>` in standalone Windows CUDA toolkits must degrade gracefully (`GGML_CUDA_HAS_NVML`) without breaking compilation.
  2. Under `STREAM_MOE_ROUTE_B`, CUDA Graph eligibility lowers the minimum compute capability to `GGML_CUDA_CC_PASCAL` (for Tesla P100 `sm_60`).
- **Breakage Mode on Upstream Change**: Upstream unconditionally requiring NVML or resetting CUDA Graph minimum CC to Volta/Turing regresses P100 builds or decode latency.
- **Verification**: Build CUDA DLL on `mcp-dev` (P100, `sm_60`) and verify CUDA Graph activation in decode logs.

### 3. Vulkan Small Mini-Graph Submit & Command Buffer Reuse Safety

- **Upstream Anchor**: `ggml_backend_vk_graph_compute()` in `ggml/src/ggml-vulkan/ggml-vulkan.cpp`.
- **StreamMoE Invariant**:
  1. The `almost_ready` fence split is skipped on small graphs (`cgraph->n_nodes > 32`) so Route-B per-layer mini-graphs are not split into two `vkQueueSubmit` calls.
  2. **Critical Rebase Watchpoint**: Route-B dynamically swaps expert slot base addresses / buffer offsets between steps inside the expert pool. If upstream Vulkan caches and reuses recorded command buffers across `graph_compute` calls (e.g. `#34011`), cached command buffers must **never** replay stale descriptor bindings or stale buffer offsets for mutated `src` tensors.
- **Breakage Mode on Upstream Change**: Silent garbage output or GPU fault if Vulkan replays a cached command buffer whose bound expert tensor data pointer/offset changed since capture.
- **Verification**: Run Vulkan0 Route-B decode/prefill on RX 590 with expert eviction/swap active and verify coherent output and zero validation/device-lost errors.

### 4. Vulkan Large SoftMax Reduction Fix

- **Upstream Anchor**: `ggml/src/ggml-vulkan/vulkan-shaders/soft_max_large2.comp` and `soft_max_large3.comp`.
- **StreamMoE Invariant**: Tree reduction must compute `vals[tid] = max(vals[tid], vals[tid + s])` (not `max(max_val, vals[tid + s])`). Drop this patch hunk only if upstream has already merged the exact fix.
- **Breakage Mode on Upstream Change**: NaN or wrong attention probabilities on large context lengths on Vulkan.
- **Verification**: Check shader source on upstream target commit; run Vulkan long-context smoke test.
