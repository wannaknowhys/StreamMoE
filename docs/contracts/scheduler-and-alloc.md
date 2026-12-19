# Contract: Backend Scheduler and Graph Allocator

## Covered Upstream Files

- `ggml/src/ggml-alloc.c`
- `ggml/src/ggml-backend.cpp`

## Contracts

### 1. Graph Allocator Must Validate `graph->leafs` Sizes on Realloc Check

- **Upstream Anchor**: `ggml_gallocr_needs_realloc()` in `ggml/src/ggml-alloc.c`.
- **StreamMoE Invariant**: `ggml_gallocr_needs_realloc()` must validate every `graph->leafs[i]` against `galloc->leaf_allocs[i]` via `ggml_gallocr_node_needs_realloc()`, not only `graph->nodes`.
- **Breakage Mode on Upstream Change**: When a leaf tensor grows across steps (e.g. Qwen4 QSA `kpool` or dynamic Route-B / MTP buffers) while node shapes look compatible, skipping leaf validation causes out-of-bounds buffer overwrites and silent corruption or crashes.
- **Verification**: Run multi-step decode/prefill with growing context and MTP/draft models under ASan or smoke tests.

### 2. Unreferenced Graph Leafs Fall Back to Lowest-Priority Backend (CPU)

- **Upstream Anchor**: `ggml_backend_sched_split_graph()` in `ggml/src/ggml-backend.cpp`.
- **StreamMoE Invariant**: After backend assignment, any leaf with `tensor_backend_id(leaf) == -1` (for example, a leaf belonging to a subgraph bypassed or fused by Route-B) must be assigned to `sched->n_backends - 1` (CPU) instead of triggering an assert or invalid backend index.
- **Breakage Mode on Upstream Change**: Scheduler refactors (e.g. in-place scheduler growth `#34398` or new split/assignment passes) that assert `tensor_backend_id(leaf) != -1` or iterate leafs before fallback will abort during Route-B graph split.
- **Verification**: Run Route-B models with `STREAMMOE` backend enabled on CUDA0/Vulkan0 + CPU and confirm graph reserve/split succeeds without asserts.

### 3. Dynamic Backend Assignment Compatibility

- **Upstream Anchor**: `ggml_backend_sched_reserve` / `ggml_backend_sched_alloc_graph` / `ggml_backend_sched_graph_compute` in `ggml/src/ggml-backend.cpp`.
- **StreamMoE Invariant**: Route-B (`src/backend/route_b_chain.cpp`, `src/backend/moe_backend.cpp`) assigns MoE chains to the `STREAMMOE` backend and executes per-layer mini-graphs on physical CUDA/Vulkan/CPU devices. Upstream scheduler must not assume static single-pass buffer addresses across `graph_compute` calls for `STREAMMOE`-owned tensors.
- **Breakage Mode on Upstream Change**: Upstream caching tensor-to-backend or split allocations across incompatible graphs without honoring `ggml_backend_sched_reset` / realloc checks breaks Route-B execution.
- **Verification**: Run unit tests + multi-step decode/prefill smoke tests across CUDA0 and Vulkan0.
