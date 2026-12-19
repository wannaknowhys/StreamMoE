# 对 llama.cpp 的修改汇总 (VENDORED_MODIFICATIONS.md)

> 记录对 vendored `third_party/llama.cpp` 的全部改动（子仓库本身永不 commit；改动靠 `patches/` 下 3 份 patch + 主仓库 frag 复现）。
> 基线：`f863e4313`（当前工作区共 37 个涉及文件；语义不变量与机械映射见 [docs/contracts/README.md](contracts/README.md) 与 [docs/contracts/PATCH_MAP.md](contracts/PATCH_MAP.md)，由 `scripts/patch_map.py` 校验）。

## Patch 栈总览

按序应用：`streammoe-macros.patch` → `tsc_timer.patch` → `route-b-inject.patch`。

### 1. Phase 1：`patches/streammoe-macros.patch`（20 文件，纯宏保护锚点 / 编译机制）

无 `STREAM_MOE_*` 宏定义时等价于纯上游（include 锚点在预处理期跳过）。

| 文件 | 改动与用途 |
| :--- | :--- |
| `CMakeLists.txt` | 解析 `-DSTREAM_MOE_FEATURES`（`route_b` / `prefill_export`），全局定义 `STREAM_MOE_*` 宏并添加主仓库 `patches/` frag 搜索路径 |
| `common/arg.cpp` | 引入 `stmoe_routeb_args.frag` 与 `stmoe_prefill_args.frag` 参数注册锚点 |
| `common/common.cpp` / `common/common.h` | 引入 `stmoe_routeb_common_params.frag` / `stmoe_routeb_ctx.frag` / `stmoe_routeb_ctx2.frag` 与参数字段（`expert_backend`、`dense_placement`、`moe_expert_pools`、`ple_cache` 等） |
| `common/preset.cpp` | 引入 Route B 参数追踪锚点（`stmoe_routeb_preset.frag`） |
| `common/speculative.cpp` / `.h` | 引入 `stmoe_routeb_spec_*.frag` 锚点（草稿模型池/placement 绑定、stats 导出），并限制 encoder-decoder 草稿过大 `n_ubatch` 避免共享 `lm_head` 显存溢出 |
| `ggml/src/ggml-cpu/CMakeLists.txt` | 为 Clang 下 `GGML_AVX_VNNI` 补 `-mavxvnni`（支撑 `GGML_CPU_ALL_VARIANTS=ON` 多微架构 DLL） |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | 引入 `stmoe_routeb_cuda_dma.frag`，挂接 `stmoe_backend_ext` C ABI（异步 DMA 与页锁定） |
| `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | 引入 `stmoe_routeb_vk_hostmap.frag` 与 `stmoe_routeb_vk_dma.frag`，挂接 `stmoe_backend_ext` C ABI |
| `include/llama.h` | 引入 `patches/prefill-export/include/*.frag` 锚点（导出 API 与 `llama_context_params` 扩展字段） |
| `src/CMakeLists.txt` | 通过 `include(src/cmake/stmoe_routeb_sources.cmake OPTIONAL)` 将主仓库 `src/` 引擎源码编入 `llama` target，消除 Windows DLL 循环依赖 |
| `src/llama-context.cpp` / `.h` | 引入 `stmoe_routeb_lctx_*.frag`（`route_b_begin_graph` / reserve / ubatch）与 `stmoe_prefill_*` 锚点 |
| `src/llama-kv-cache.cpp` / `.h` | 引入 `prefill_export` 的 `get_v_storage` 锚点（`llama-kv-cache.cpp` 与 `route-b-inject.patch` 共用但 hunk 不重叠） |
| `tools/server/server-common.cpp` / `.h` | 引入 `stmoe_routeb_srv_timings_*.frag`（暴露 `n_call_accept` 与逐请求 `draft_hits` 直方图） |
| `tools/server/server-context.cpp` | 引入 `route_b_inject.h`、slot stats / dtor 锚点与 `stmoe_prefill_server_nout.frag` |
| `tools/server/server.cpp` | 引入 `stmoe_prefill_server_body/entry/shutdown.frag` 锚点 |

### 2. Phase 1：`patches/tsc_timer.patch`（1 新增文件）

- `src/tsc_timer.h`：`[TMR]` `sm_tmr::timer` 计时器（由 `STREAM_MOE_TMR` 环境变量门控）。

### 3. Phase 2a：`patches/route-b-inject.patch`（14 文件，逻辑改行）

| 文件 | 改动与用途 |
| :--- | :--- |
| `ggml/src/ggml-alloc.c` | `ggml_gallocr_needs_realloc` 增加 `graph->leafs` 尺寸校验，修复 Qwen4 QSA `kpool` 扩容导致 MTP leaf 越界覆写 |
| `ggml/src/ggml-backend.cpp` | 未引用 leaf 回退 CPU 处理 |
| `ggml/src/ggml-vulkan/vulkan-shaders/soft_max_large2.comp` / `soft_max_large3.comp` | 修复大张量 SoftMax Vulkan shader 归约 bug |
| `src/llama-kv-cache.cpp` / `src/llama-kv-cache-dsv4.cpp` / `src/llama-memory-recurrent.cpp` | 按 `dev_layer_physical()` / `dev_kv()` 选择物理设备，处理 `--no-kv-offload` 冲突拒绝 |
| `src/llama-model-loader.cpp` / `.h` | Route B 权重跳过 mmap bounds check，对接专家池 / PLE/Engram 缓存跳过装载 |
| `src/llama-model.cpp` / `.h` | 逻辑设备 `dev_layer()`、物理 `C1` 设备 `dev_layer_physical()` 与长增长 `KV` 设备 `dev_kv()` 分离，及 `--dense-placement` 接线 |
| `src/llama.cpp` | 后端注册前置与 `[TMR]` 计时埋点 |
| `src/models/dflash.cpp` / `src/models/gemma4.cpp` | DSpark / Gemma4 兼容性修复 |

## 主仓库 Fragment（`patches/route-b/common/` 与 `patches/prefill-export/`）

- **CLI 与参数接线**（`stmoe_routeb_args.frag`、`stmoe_routeb_common_params.frag`、`stmoe_routeb_ctx.frag`、`stmoe_routeb_ctx2.frag`、`stmoe_routeb_spec_draft.frag`）：
  - 主模型：`--expert-backend`、`--dense-placement C1:<dev>,C2:<dev>[,KV:<dev>]`、`--expert-pools <DEV>:<MB>[,...]`、`--expert-files`、`--ple-cache <RAM:MB|direct>`、`--no-moe-warmup`、`--prompt-log`。
  - 草稿模型：`--draft-dense-placement`、`--draft-expert-pools`。
  - 互斥与默认值：`--expert-backend` 下隐含 `--fit off` 与 `no_op_offload = true`（GPU dense 时按需重开 `op_offload`），并拒绝标准 llama.cpp 放置参数；`Vulkan*` 出现时自动抬升 `GGML_VK_FORCE_MAX_BUFFER_SIZE`。
- **硬件 DMA 与统计导出**：`stmoe_routeb_vk_hostmap.frag`、`stmoe_routeb_vk_dma.frag`、`stmoe_routeb_cuda_dma.frag`、`stmoe_routeb_srv_timings_*.frag`、`stmoe_routeb_slot_stats_sync.frag` 等。
- **Prefill 导出**：`patches/prefill-export/common/*.frag` 与 `patches/prefill-export/include/*.frag`。

## 生命周期 / 还原

- 生成与校验 patch（**必须用 `cmd /c` 重定向**，PowerShell `>` 会写 UTF-16LE 导致 `git apply` 失败；`src/llama-kv-cache.cpp` 为 macros 与 route-b 唯一共用文件，按各自 hunk 拆分）：

```bat
git -C third_party/llama.cpp apply --check -R patches\streammoe-macros.patch patches\tsc_timer.patch patches\route-b-inject.patch
```

- 应用：`git -C third_party/llama.cpp apply patches\streammoe-macros.patch patches\tsc_timer.patch patches\route-b-inject.patch`
- 还原：`git -C third_party/llama.cpp apply -R patches\route-b-inject.patch patches\tsc_timer.patch patches\streammoe-macros.patch`
- 升级子模块前必须：还原 patch → 升级 → 重新 apply 并适配。
