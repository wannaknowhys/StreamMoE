# StreamMoE Upstream Contracts

This directory documents the **semantic invariants** that StreamMoE's vendored `third_party/llama.cpp` patches and parent-repo `src/` engine rely on.

When rebasing `third_party/llama.cpp` onto a newer upstream commit, most severe regressions are **not** `git apply` conflicts — they are silent semantic contract breaks (for example, upstream caching command buffers across dynamic expert swaps or sharing draft/target compute buffers across different placement policies).

## Files

- [PATCH_MAP.md](PATCH_MAP.md) — Auto-generated mechanical index mapping every patched upstream file to its patches, hunks, `#include` fragments, and owning contract document.
- [placement-and-memory.md](placement-and-memory.md) — Physical vs. logical device separation (`dev_layer` / `dev_layer_physical` / `dev_kv_physical`), dense placement, and KV/recurrent/compressor allocation.
- [scheduler-and-alloc.md](scheduler-and-alloc.md) — `ggml_backend_sched` graph splitting, unreferenced leaf fallback, and `ggml_gallocr` leaf reallocation validation.
- [gpu-dma-and-ext.md](gpu-dma-and-ext.md) — CUDA & Vulkan `stmoe_backend_ext` C ABI, async DMA, host-mapped memory, command buffer / CUDA Graph assumptions, and Vulkan softmax shader fixes.
- [context-and-speculative.md](context-and-speculative.md) — `llama_context` lifecycle/graph hooks, speculative/DSpark draft isolation, compute buffer sharing boundaries, and server slot statistics.
- [loader-and-ple.md](loader-and-ple.md) — Model loader Route-B ownership, mmap suppression for MoE, virtual `STREAMMOE_PLE` / Engram lazy tensor interception, and wave prefetching.
- [build-and-tooling.md](build-and-tooling.md) — CMake feature macro propagation, parent-repo engine compilation, CLI/preset tracking, `tsc_timer`, and `prefill_export` server wiring.

## Tooling

```sh
python scripts/patch_map.py --update        # Regenerate docs/contracts/PATCH_MAP.md
python scripts/patch_map.py --check         # Verify 100% contract coverage, frag refs, and map freshness
python scripts/patch_map.py --install-hook  # Install conditional pre-commit hook (runs only on patches/ or docs/contracts/ changes)
```
