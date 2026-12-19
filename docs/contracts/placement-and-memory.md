# Contract: Placement and Memory Ownership

## Covered Upstream Files

- `src/llama-model.cpp`
- `src/llama-model.h`
- `src/llama-kv-cache.cpp`
- `src/llama-kv-cache.h`
- `src/llama-kv-cache-dsv4.cpp`
- `src/llama-memory-recurrent.cpp`

## Contracts

### 1. Logical `dev_layer()` vs. Physical `dev_layer_physical()` / `dev_kv_physical()`

- **Upstream Anchor**: `llama_model::dev_layer(int il)` and `llama_model_base::load_tensors()` in `src/llama-model.cpp` / `src/llama-model.h`.
- **StreamMoE Invariant**: When `route_b_enabled()` is true (detected by a `STREAMMOE_EXPERT*` entry in `params.tensor_buft_overrides`), `dev_layer(il)` returns the virtual `STREAMMOE` device so Route-B owns MoE graph dispatch. Physical dense weights (C1 per-layer, C2 global input/output) live on `dev_layer_physical(il)`, while long-growing KV caches follow `dev_kv_physical(il)`.
- **Breakage Mode on Upstream Change**: Any upstream code that calls `dev_layer(il)` to allocate physical memory (KV cache, recurrent state, compressor state, or new model-specific memory buffers — e.g. when `create_memory` moves into model subclasses) will attempt to allocate on the virtual `STREAMMOE` device and fail or misplace tensors.
- **Verification**: Load a Route-B model with `--dense-placement C1:CUDA0,C2:CUDA0,KV:CPU` and `--dense-placement C1:CUDA0,C2:CUDA0,KV:CUDA0`; verify KV tensors land on the requested physical device and `STREAMMOE` is never passed as a physical memory allocator.

### 2. Fixed-Size SWA Caches vs. Long-Growing KV Caches

- **Upstream Anchor**: `llama_kv_cache::llama_kv_cache()` in `src/llama-kv-cache.cpp`, `llama_dsv4_comp_state` in `src/llama-kv-cache-dsv4.cpp`, `llama_memory_recurrent` in `src/llama-memory-recurrent.cpp`.
- **StreamMoE Invariant**: Fixed-size SWA caches (`swa_type != LLAMA_SWA_TYPE_NONE && kv_size <= GGML_PAD(n_swa * n_stream + 4096, 256)`), recurrent states, and DeepSeek-V4 KV compressor states stay co-located with C1 on `dev_layer_physical(il)`. Full/long-growing KV caches use `dev_kv_physical(il)`. If `--no-kv-offload` (`!offload`) conflicts with a GPU target device under Route-B, construction must fail fast with an explicit error rather than silently falling back.
- **Breakage Mode on Upstream Change**: Refactors to KV cache creation or FA-disabled KV cache recreation (`#26460`) that bypass `dev_kv_physical(il)` or drop the `--no-kv-offload` conflict guard will silently allocate KV on the wrong device (OOM on VRAM or unexpected PCIe thrash).
- **Verification**: Test `KV:CPU` + `-ctk q8_0 -ctv q8_0 -fa on` (long-growing KV in RAM, SWA/compressor on GPU) and confirm `--no-kv-offload` with `KV:CUDA0` throws cleanly.

### 3. Input Embedding (`dev_input`) Follows C2 Under `--dense-placement`

- **Upstream Anchor**: `pimpl->dev_input` assignment in `llama_model_base::load_tensors()` (`src/llama-model.cpp`).
- **StreamMoE Invariant**: When `params.dense_placement` is set, `dev_input` follows `route_b_embd_device()` (C2) instead of hardcoding CPU, keeping the Layer-0 prologue and attention head on the same physical device.
- **Breakage Mode on Upstream Change**: Upstream resetting `dev_input` unconditionally to `cpu_dev` splits Layer-0 across CPU and GPU, breaking device dense closure.
- **Verification**: Inspect Route-B startup placement log and verify `token_embd.weight` resides on C2 device.

### 4. Prefill Export KV Storage Accessor

- **Upstream Anchor**: `stmoe_prefill_kv_decl.frag` / `stmoe_prefill_kv_def.frag` in `src/llama-kv-cache.h` / `.cpp`.
- **StreamMoE Invariant**: `STREAM_MOE_PREFILL_EXPORT` exposes read-only `get_v_storage` accessors without altering standard KV cache layout.
- **Breakage Mode on Upstream Change**: Renaming internal KV layer vectors (`v_l`) breaks `StreamMoE_dump` compilation.
- **Verification**: Build `StreamMoE_dump` target and run `scripts/verify_prefill.bat`.
