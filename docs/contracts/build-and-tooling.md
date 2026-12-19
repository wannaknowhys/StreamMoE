# Contract: Build System, CLI/Presets, Profiling, and Server Tooling

## Covered Upstream Files

- `CMakeLists.txt`
- `src/CMakeLists.txt`
- `ggml/src/ggml-cpu/CMakeLists.txt`
- `src/tsc_timer.h`
- `src/llama.cpp`
- `common/arg.cpp`
- `common/preset.cpp`
- `tools/server/server-common.h`
- `tools/server/server-common.cpp`
- `tools/server/server.cpp`

## Contracts

### 1. Feature Macro Propagation and Parent-Repo Engine Build

- **Upstream Anchor**: Root `CMakeLists.txt` (`STREAM_MOE_FEATURES`), `src/CMakeLists.txt` (`stmoe_routeb_sources.cmake OPTIONAL`), `ggml/src/ggml-cpu/CMakeLists.txt` (Clang `-mavxvnni`).
- **StreamMoE Invariant**:
  1. `-DSTREAM_MOE_FEATURES=route_b[,prefill_export]` defines `STREAM_MOE_ROUTE_B` / `STREAM_MOE_PREFILL_EXPORT` globally via `add_compile_definitions` and adds `patches/route-b/common`, `patches/prefill-export/common`, `patches/prefill-export/include` to global include directories.
  2. When `STREAM_MOE_FEATURES` is empty, the build is equivalent to pure upstream `llama.cpp`.
  3. Parent-repo engine sources (`src/cmake/stmoe_routeb_sources.cmake`) compile directly into the `llama` target so Windows DLL builds (`BUILD_SHARED_LIBS=ON`, `GGML_BACKEND_DL=ON`) have no circular link dependencies.
  4. Clang CPU multi-variant builds (`GGML_CPU_ALL_VARIANTS=ON`) receive `-mavxvnni` for `GGML_AVX_VNNI`.
- **Breakage Mode on Upstream Change**: CMake target refactors in `src/CMakeLists.txt` or `ggml-cpu/CMakeLists.txt` can silently drop `stmoe_routeb_sources.cmake` or fail Clang AVX-VNNI DLL builds.
- **Verification**: Build `StreamMoE` and `StreamMoE_dump` via `build.bat`.

### 2. CLI Argument Registration, Placement Validation, and Preset Tracking

- **Upstream Anchor**: `common/arg.cpp` (`stmoe_routeb_arg_track_*.frag`, `stmoe_routeb_placement_check.frag`, `stmoe_routeb_args.frag`, `stmoe_prefill_args.frag`) and `common/preset.cpp` (`stmoe_routeb_preset_track.frag`).
- **StreamMoE Invariant**: Route-B flags (`--expert-backend`, `--dense-placement`, `--expert-pools`, `--expert-files`, `--ple-cache`, `--draft-dense-placement`, `--draft-expert-pools`, `--no-moe-warmup`, `--prompt-log`) enforce mutual exclusion with standard llama.cpp placement flags (`-ngl`, `-ot`, `-fit`, etc.) by tracking CLI/env/preset provenance.
- **Breakage Mode on Upstream Change**: New upstream CLI flags (e.g. `--moe-cache-fit` `#34318`) or changes to `common_params_parse` / preset application can bypass conflict checks or collide with Route-B defaults (`--fit off`, `no_op_offload = true`).
- **Verification**: Run CLI argument unit tests and verify conflicting placement flags are rejected cleanly.

### 3. Startup Registration Order, `[TMR]` Timer, and Server Timings/Export

- **Upstream Anchor**: `src/tsc_timer.h`, `src/llama.cpp`, `tools/server/server-common.h` / `.cpp`, `tools/server/server.cpp`.
- **StreamMoE Invariant**:
  - `src/tsc_timer.h` provides zero-overhead-when-disabled `sm_tmr::timer` gated by `STREAM_MOE_TMR`.
  - `tools/server/server-common.*` exposes `n_call_accept` and `draft_hits` JSON fields.
  - `tools/server/server.cpp` wires `prefill_export` prefill-only mode and clean shutdown.
- **Breakage Mode on Upstream Change**: Refactors to `llama_model_init_from_user` or `server_task_result` JSON serialization break compilation or drop timing fields.
- **Verification**: Build `llama-server` and run smoke request with `STREAM_MOE_TMR=1`.
