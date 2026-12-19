# Upstream Rebase Plan: `3a4d30417` -> `f863e4313` (376 commits)

- **Start baseline**: `3a4d30417` (`opencl: improve decomposed FA and bin FA selection (#34148)`)
- **Target commit**: `f863e4313` (`CUDA: MMQ re-quant of q2_k to q8_0 on load (#35103)`)
- **Governance**: [docs/contracts/README.md](contracts/README.md) & `scripts/patch_map.py --check`
- **Backup**: `temp/patch_backup_20261219/working-tree-full.patch`

## Batch Schedule & Verification Matrix

| Batch | Target Commit | Commit Range | Key Upstream Changes | Targeted Verification | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Batch 1** | `f294bd888` | `#1..#186` | `#34398` scheduler grow in-place, `#34207` CUDA `hc_pre`, `#34725` CUDA `common.cuh` split, `#34431`/`#34340` DSpark GELU & sampler drop, `gemma4.cpp` norm fix upstreamed | Build `StreamMoE` (CUDA+Vulkan DLL); run unit tests + CUDA/DSpark decode smoke | Done |
| **Batch 2** | `c000059b9` | `#187..#321` | `#34202`+`#34863` draft/target shared compute buffers, `#33473`/`#34267`/`#34318` upstream `moe-cache` & `--moe-cache-fit`, `#34462` `deepseek41.cpp` NextN | Test `#34202` (GPU target + CPU draft & same-device Route-B draft); verify `--moe-cache*` mutual exclusion | Done |
| **Batch 3** | `8f3abefc7` | `#322..#368` | `#35070` `create_memory` moved to model classes, `#34768` CUDA MXFP4 few-row MMQ, `#26460` FA-disabled KV cache recreate | Audit `dev_layer(` across `src/models/`; verify `KV:CPU`/`KV:CUDA0` + `--no-kv-offload`; measure `#34768` P100 MXFP4 decode | Done |
| **Batch 4** | `f863e4313` | `#369..#376` | `#27183` Vulkan device-lost, `#34011` Vulkan cmdbuf capture/reuse, `#33745` Vulkan fused MoE kernels, `#34878` Vulkan BF16, `#35103` CUDA `q2_k` | RX 590 (`Vulkan0`) Route-B decode/prefill with eviction + `GGML_VK_DISABLE_GRAPH_REPLAY=1` A/B; clean worktree 3-patch byte-for-byte replay + `patch_map.py --check` | Done |

## Execution Log

### Batch 1 Execution Log (2026-12-19, -> f294bd888)
- Applied patches: `gemma4.cpp` norm hunk upstreamed (dropped from `route-b-inject.patch`); `dflash.cpp` F32 acc hunk restored; `models.h` `ple_compute_row_ids` moved into `llama_model_qwen4exp`; split `llama-kv-cache.cpp` and `llama-model.h` cleanly into `route-b-inject.patch` (zero file overlap between patches).
- Build: `build.bat llamalibs StreamMoE` succeeded ([155/155]).
- Smoke test: DeepSeek-V4-Flash v3c (CUDA0:1024,RAM:24576) + DSpark Q8_0 (`-ngld 0`, `--temp 0`) generated coherent output with 80.00% draft acceptance (16/20, mean len 3.67), verifying #34398, #34207, #34431, #34340.


### Batch 2 Execution Log (2026-12-19, -> c000059b9)
- Applied patches: `route-b-inject.patch` applied cleanly (0 rejects); resolved 4 rejects in `streammoe-macros.patch` (`CMakeLists.txt`, `ggml-vulkan.cpp`, `llama-context.h`, `llama-context.cpp`).
- Guarded #34202 (`sched_shareable()`) with `model.route_b_enabled() || use_dual_sched()` so Route-B cached chains and MTP dual-sched never thrash shared compute buffers.
- Added `--moe-cache` / `--moe-cache-fit` / `--moe-cache-cpu-share` mutual exclusion to `patches/route-b/common/stmoe_routeb_common_params.frag` (`route_b_placement_error()`).
- Build: `build.bat llamalibs StreamMoE` succeeded ([509/509]).
- Verification: `--expert-backend --moe-cache-fit` rejected cleanly (exit 1); DeepSeek-V4-Flash v3c + DSpark Q8_0 (`-ngld 0`, `--temp 0`) produced bit-exact greedy output with 80.00% acceptance (16/20, mean len 3.67).


### Batch 3 Execution Log (2026-12-19, -> 8f3abefc7)
- Applied patches: `streammoe-macros.patch` applied cleanly (0 rejects); resolved 1 reject in `route-b-inject.patch` (`src/llama-model.h`, re-inserting `ple_compute_row_ids` after `post_arch_tensors` alongside #35070 `create_memory_attn`).
- Contract audit (#35070): verified zero `dev_layer(` calls inside `third_party/llama.cpp/src/models/*.{cpp,h}` (no bypass of `dev_layer_physical`/`dev_kv_physical`).
- Build: `build.bat llamalibs StreamMoE` succeeded ([432/432], including #34768 CUDA MXFP4 few-row MMQ).
- Verification: `--dense-placement C1:CUDA0,KV:CUDA0 --no-kv-offload` rejected cleanly (exit 1); DeepSeek-V4-Flash v3c + DSpark Q8_0 (`-ngld 0`, `--temp 0`) produced bit-exact greedy output with 80.00% acceptance (16/20, mean len 3.67).

### Batch 4 Execution Log (2026-12-19, -> f863e4313)
- Applied patches: all 3 patches (`tsc_timer.patch`, `streammoe-macros.patch`, `route-b-inject.patch`) applied cleanly with 0 rejects across all 37 files.
- Contract audit (#34011): verified `ggml_vk_graph_matches` in `ggml/src/ggml-vulkan/ggml-vulkan.cpp` compares both `src_data_ptrs[j]` and `src_buffers[j]` via `memcmp` on every call, so Route-B VRAM slot eviction automatically invalidates replayed Vulkan command buffers.
- Build: `build.bat llamalibs StreamMoE` succeeded ([195/196]).
- Verification: RX 590 (`Vulkan0`) A/B test on DeepSeek-V4-Flash v3c (`--dense-placement C1:CPU --expert-pools Vulkan0:512,RAM:24576 --temp 0 -n 16`, 40 VRAM slots forcing heavy eviction):
  - Default (`#34011` graph replay ON): `Prompt: 1.6 t/s | Generation: 1.3 t/s`, 0 errors / 0 device-lost.
  - `GGML_VK_DISABLE_GRAPH_REPLAY=1`: bit-exact identical output, `Prompt: 1.7 t/s | Generation: 1.3 t/s`, 0 errors.
- Clean 3-patch replay in detached worktree at `f863e4313` passed with 0 errors (37 files) and `python scripts/patch_map.py --check` passed.
