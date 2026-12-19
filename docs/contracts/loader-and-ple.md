# Contract: Model Loader, MoE mmap Suppression, and PLE / Engram Interception

## Covered Upstream Files

- `src/llama-model-loader.cpp`
- `src/llama-model-loader.h`
- `src/models/models.h`
- `src/models/deepseek41.cpp`
- `src/models/gemma4.cpp`
- `src/models/qwen4exp.cpp`

## Contracts

### 1. Route-B Loader Ownership & Bounds Check Bypass

- **Upstream Anchor**: `llama_model_loader::load_all_data()` (`src/llama-model-loader.cpp`) and `llama_model_loader::weight` bounds check (`src/llama-model-loader.h`).
- **StreamMoE Invariant**:
  1. Overridden tensors belonging to a model whose `tensor_buft_overrides` contains `STREAMMOE_EXPERT*` are loaded via `stream_moe::route_b_fill_dense()`, never via upstream's file offset read. Models **without** `STREAMMOE_EXPERT*` (e.g. a native CPU draft model with `--draft-dense-placement`) must fall through to upstream's standard read.
  2. Bounds checks on raw `tensor_info` file offsets are bypassed under `STREAM_MOE_ROUTE_B` because v2-chunk / strip-segmented files validate against their own read plans.
  3. MoE models (`n_expert > 0`) force `use_mmap = false` with a warning so experts load deterministically into pools without OS mmap/pagefile thrashing.
- **Breakage Mode on Upstream Change**: Upstream changing `load_all_data` loop structure or adding new mmap/direct-IO load paths (e.g. `--moe-cache-fit` `#34318`) can double-load dense/expert tensors or break non-Route-B draft model loading.
- **Verification**: Load both a v2-chunk/GGUF Route-B target model and a decoupled non-Route-B draft model in the same run.

### 2. Virtual `STREAMMOE_PLE` Interception (Skip Upstream Lazy Loader)

- **Upstream Anchor**: `llama_model_loader::create_tensor()` in `src/llama-model-loader.cpp`.
- **StreamMoE Invariant**: When a `TENSOR_READ_LAZY` tensor matches a `STREAMMOE_PLE*` entry in `tensor_buft_overrides`, upstream's `lazy.add(...)` must be skipped so `stream_moe::ple_cache` exclusively owns Direct I/O and bounded RAM caching for `per_layer_token_embd.weight`.
- **Breakage Mode on Upstream Change**: If upstream registers the tensor in its own lazy reader anyway, it opens competing OS file handles/mmap or errors out on virtual buffer allocation.
- **Verification**: Load DeepSeek-V4.1 / Qwen4 / Gemma4 with `--ple-cache RAM:2048` and verify zero upstream lazy-read activity and non-zero `ple_cache` hit/DIO counters.

### 3. Deferred PLE/Engram Graph Expansion & Prompt Wave Prefetching

- **Upstream Anchor**: `ple_compute_row_ids()` virtual method on `llama_model` (`src/llama-model.h`, `src/models/models.h`) implemented in `deepseek41.cpp`, `gemma4.cpp`, `qwen4exp.cpp`; plus `#ifndef STREAM_MOE_ROUTE_B` guards around eager `ggml_build_forward_expand(gf, rows/ple_emb)` in `deepseek41.cpp` and `qwen4exp.cpp`.
- **StreamMoE Invariant**:
  1. `ple_compute_row_ids()` must match the exact runtime hash/indexing formula of each architecture (`engram_hash` in `deepseek41.cpp`, n-gram hash in `qwen4exp.cpp`, direct token ID in `gemma4.cpp`).
  2. Suppressing eager `ggml_build_forward_expand` at graph entry allows `GET_ROWS` for later layers (e.g. DeepSeek-V4.1 Layer 14 Engram) to execute when that layer is reached rather than stalling before Layer 0, overlapping background Direct I/O prefetch with Layers 0..13 compute.
- **Breakage Mode on Upstream Change**: Any upstream change to `engram_hash` / `engram_token_map` / `ple_head_offsets` without updating `ple_compute_row_ids` causes prefetched row IDs to miss the cache; re-enabling eager `ggml_build_forward_expand` destroys I/O-compute overlap.
- **Verification**: Run DeepSeek-V4.1 and Qwen4 prefill + decode with `--ple-cache` and verify `ple_cache` prefetch hit rate and bit-identical output vs. reference.

### 4. Gemma4 RMS Norm Layer Index Fix

- **Upstream Anchor**: `llama_model_gemma4::graph::graph()` in `src/models/gemma4.cpp` (`LLM_NORM_RMS, il` instead of `-1`).
- **StreamMoE Invariant**: Pass layer index `il` so Route-B dense placement / per-layer ownership attributes the norm tensor to the right layer.
- **Breakage Mode on Upstream Change**: Attributing the norm to layer `-1` misplaces it onto C2 instead of C1.
- **Verification**: Run `scripts/compare-gemma.bat` or Gemma4 smoke test.
