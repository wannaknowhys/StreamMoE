# Technical Debt Cleanup Plan (`TECH_DEBT_CLEANUP.md`)

Baseline: `third_party/llama.cpp` at `f863e4313` (post 4-batch rebase, commit `4cd99b8`).

## Scope & Priority Matrix

| # | Area | Problem Summary | Action Plan | Status |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Diagnostic / Dump Consolidation (`tensor_dump`)** | Three overlapping debug/dump gates (`STREAM_MOE_PREFILL_EXPORT`, `STREAM_MOE_TEMP`, dead `STREAM_MOE_LATEST`); 19 unguarded `STREAM_MOE_TMP_*` leaks in production `StreamMoE`; obsolete one-off bug-hunt code (`c1c2` `dbg_leaf6`, `SENTINEL_MODE`, `ACC_BENCH`, `PREWARM`). | Rename `prefill_export` → `tensor_dump` (`STREAM_MOE_TENSOR_DUMP`, `patches/tensor-dump/`, keeping `prefill_export` as a CMake alias); delete dead `STREAM_MOE_LATEST` and obsolete one-off hunts; migrate reusable Route-B diagnostics from `STREAM_MOE_TEMP` → `STREAM_MOE_TENSOR_DUMP`; seal all 19 unguarded leaks so production `StreamMoE` has zero `STREAM_MOE_TMP_*` code. | Done |
| **2** | **Vendored Patch Hygiene (`ple_compute_row_ids` & Doc Drift)** | ~170 lines of inline C++ (`ple_compute_row_ids` in `deepseek41.cpp`, `qwen4exp.cpp`, `gemma4.cpp`; `ple_prefetch_tokens` in `llama-context.cpp`) embedded directly in `streammoe-macros.patch`; `gemma4.cpp:441` (`-1` → `il`) unguarded; stale file counts/notes in `docs/VENDORED_MODIFICATIONS.md` & `patches/README.md`. | Extract all 3 `ple_compute_row_ids` and `ple_prefetch_tokens` into `patches/route-b/common/stmoe_routeb_*.frag` (1-line `#include` anchors in vendored files); guard `gemma4.cpp:441` under `#ifdef STREAM_MOE_ROUTE_B`; sync docs & `docs/contracts/PATCH_MAP.md`. | Done |
| **3** | **Monolith Decomposition (`src/backend/`)** | `minigraph_exec.cpp` (7,521 lines), `scheduler.cpp` (4,335 lines), and `route_b_chain.cpp` (3,601 lines) represent 57.4% of `src/`. | Split along existing internal section boundaries (e.g. `minigraph_dump.cpp` under `STREAM_MOE_TENSOR_DUMP`, `minigraph_targets.cpp`, `route_b_audit.cpp`, `scheduler_async.cpp`). | Deferred |
| **4** | **Fat Backend DMA Frags** | `stmoe_routeb_cuda_dma.frag` (479 lines) and `stmoe_routeb_vk_dma.frag` (451 lines) are `#include`d into upstream backend TUs. | Evaluate moving non-private helpers to dedicated C++ TUs while keeping only thin internal-struct adapters in `.frag`. | Deferred |
| **5** | **`llama-context.cpp` Hunk Reduction** | `llama-context.cpp` still has 29 hunks (+199 lines), mostly `sched_alt` dual-scheduler and `tensor_dump` anchors. | After Priority 1 & 2, evaluate consolidating `sched_alt` hooks into helper methods/frags when touching `llama-context.cpp` next. | Deferred |

## Diagnostic Build Matrix (Post-Priority 1)

| Build Tag | `STREAM_MOE_FEATURES` | Macro(s) | Purpose |
| :--- | :--- | :--- | :--- |
| `StreamMoE` (`main`) | `route_b` | `STREAM_MOE_ROUTE_B` | Production multi-DLL build (zero `STREAM_MOE_TENSOR_DUMP` / `STREAM_MOE_TMP_*` code) |
| `StreamMoE_dump` | `route_b,tensor_dump` | `STREAM_MOE_ROUTE_B`, `STREAM_MOE_TENSOR_DUMP` | Unified diagnostic build: llama-context tensor export + Route-B chain/plan/node dumps |
| `upstream_dump` | `tensor_dump` | `STREAM_MOE_TENSOR_DUMP` | Upstream reference build with tensor export (no Vulkan) |
| `upstream_vulkan_dump` | `tensor_dump` | `STREAM_MOE_TENSOR_DUMP` | Upstream reference build with tensor export + Vulkan |

> Note: Runtime CLI flag `--prefill-export` and `prefill_meta.json` remain unchanged for full compatibility with `baseline_regression/` and `tools/verify_prefill.js`. `CMakeLists.txt` also accepts `prefill_export` as a backward-compatible alias for `tensor_dump`.

