# Patches (StreamMoE vendored patch 体系)

> 用法：vendored `third_party/llama.cpp` 永不 commit；StreamMoE 全部改动以 patch 记录，
> 按 phase 顺序 `git apply` 叠加复现。生成 patch 一律 `cmd /c "git -C third_party/llama.cpp
> diff HEAD -- <文件> > patches\x.patch"`（PS 重定向写 UTF-16，禁）。
> 最近整理：2026-12-03（DLL 化：common/CMakeLists.txt 迁至 src/CMakeLists.txt、新增 ggml-cuda.cu 与 ggml-cpu/CMakeLists.txt Clang -mavxvnni 锚点、stmoe_backend_ext C ABI）。

## 总览（2026-09-03 重构后）

- **vendored HEAD = 纯上游 `f863e4313`**；工作区 = 3 patch 全 apply 态。
- **frag（内容片段）全部在主仓库** `patches/<phase>/...`（单一来源，普通文件随主仓库 commit）：
  - `patches/route-b/common/`：route-b 的 common 层 frag（含 `stmoe_routeb_vk_hostmap.frag`、`stmoe_routeb_vk_dma.frag`、`stmoe_routeb_cuda_dma.frag` —— Vulkan / CUDA 宿主映射与异步 DMA 通过 `stmoe_backend_ext` C ABI 导出）+ server-context spec 打印 2 frag
  - `patches/tensor-dump/common/`：prefill 的 common 层 4 frag
  - `patches/tensor-dump/include/`：prefill 的 llama.h 层 3 frag
- **features 宏机制**：`build.bat llamalibs <tag>` 传 `-DSTREAM_MOE_FEATURES`（route_b /
  tensor_dump / route_b,tensor_dump）→ vendored 根 `CMakeLists.txt` features 块
  用 `add_compile_definitions` **全局定义宏 + `include_directories` 指向主仓库 frag 目录**
  （对当次构建全部 target 生效——防新文件/新 target 忘配宏被静默丢弃）。**宏不拼 CXX_FLAGS**。
- **共享文件 = phase1 只加 include 锚点**（宏保护短名 `#include "xxx.frag"`，编译期靠全局
  include 路径展开主仓库 frag）；**功能 patch 只改专属文件** + 主仓库 frag（不碰共享文件）。
- 无宏构建（features 空 / 不 apply 2a/2b）= 纯上游等价（include 行被预处理跳过）。

## 文件归属（各 patch 各管各的文件，绝不 `git diff >` 全量抄）

### Phase 1（必选，互不依赖）
- `streammoe-macros.patch`：
  - `CMakeLists.txt`（根——features 块）
  - `common/arg.cpp`（route-b/prefill args 锚点 + route-b 参数追踪/placement 检查锚点）
  - `common/common.cpp` / `common/common.h`（route-b/prefill 锚点）
  - `common/preset.cpp`（route-b 参数追踪锚点）
  - `common/speculative.cpp` / `common/speculative.h`（route-b draft 池/统计锚点）
  - `ggml/src/ggml-cpu/CMakeLists.txt`（Clang `GGML_AVX_VNNI` `-mavxvnni` 补丁，支撑 `GGML_CPU_ALL_VARIANTS=ON`）
  - `ggml/src/ggml-cuda/ggml-cuda.cu`（`STREAM_MOE_ROUTE_B` 保护 include `stmoe_routeb_cuda_dma.frag`、注册 `stmoe_backend_ext`，并在 `ggml_cuda_graph_set_enabled` 中将 CUDA Graph 门槛下调至 `GGML_CUDA_CC_PASCAL`）
  - `include/llama.h`（prefill 3 锚点：includes/params/apis——frag 在 `patches/tensor-dump/include/`）
  - `src/CMakeLists.txt`（`include(src/cmake/stmoe_routeb_sources.cmake OPTIONAL)`——引擎源列表编入 `llama`，消除 DLL 循环依赖）
  - `src/llama-context.cpp` / `src/llama-context.h`（route-b 5 锚点 + prefill 导出 10 锚点）
  - `src/llama-kv-cache.cpp` / `src/llama-kv-cache.h`（prefill `get_v_storage` 锚点）
  - `tools/server/server-common.cpp` / `.h`（Route B `n_call_accept` 与 `draft_hits` timings 锚点）
  - `tools/server/server.cpp`（prefill prefill-only/shutdown 锚点）
  - `tools/server/server-context.cpp`（**3 锚点**：route-b spec slot/dtor + prefill nout）
  - `ggml/src/ggml-vulkan/ggml-vulkan.cpp`（`STREAM_MOE_ROUTE_B` 保护 include `stmoe_routeb_vk_hostmap.frag` / `stmoe_routeb_vk_dma.frag` 并挂 `.get_proc_address = stmoe_vk_reg_get_proc_address`）
- `tsc_timer.patch`：`src/tsc_timer.h`（[TMR] `sm_tmr::timer`，析构打印经 `STREAM_MOE_TMR` env 门控）

### Phase 2a（可选）route-b-inject.patch

> 2026-10-09 起只含**改既有逻辑行**的部分（frag 化不了的）：

- `src/llama-model-loader.cpp` / `src/llama-model-loader.h`（bounds check skip 与 PLE/专家钩子）
- `src/llama-model.cpp` / `src/llama-model.h`（`dev_layer_physical` / `dev_kv` / `route_b_enabled` / `--dense-placement`）
- `src/llama.cpp`（后端注册前置与 `[TMR]` 埋点）
- `src/llama-kv-cache.cpp` / `src/llama-kv-cache-dsv4.cpp` / `src/llama-memory-recurrent.cpp`（物理设备选择与 `--no-kv-offload` 冲突拒绝；`kv-cache.cpp` 与 `llama-model.h` 均归属本 patch，三份 patch 之间严格零文件重叠）
- `src/models/dflash.cpp` / `src/models/gemma4.cpp`（DSpark / Gemma4 兼容修复）
- `ggml/src/ggml-alloc.c`（`ggml_gallocr_needs_realloc` 补齐 `graph->leafs` 尺寸校验，修复 Qwen4 QSA `kpool` 扩容导致 MTP leaf 缓冲越界覆写）
- `ggml/src/ggml-backend.cpp`（未引用 leaf 回退 CPU）
- `ggml/src/ggml-vulkan/vulkan-shaders/soft_max_large2.comp` / `soft_max_large3.comp`（归约 bug 修复）
- **基线验真（2026-12-19）**：完成上游 4 批次变基（`3a4d30417` → `f863e4313`，376 commits，见 `docs/REBASE_PLAN_f863e4313.md`）。干净 worktree `f863e4313` 按序 apply 三份 patch（共 36 修改 + 1 新增文件，patch 间零文件重叠）0 报错通过，且 `python scripts/patch_map.py --check` 通过。

### Phase 2b（已消除，2026-10-09）

- `tensor-dump-llama.patch` **已删除**：prefill 导出（llama-context.cpp/h + llama-kv-cache.cpp/h + server.cpp）全部搬为 phase1 锚点 + `patches/tensor-dump/common/*.frag`（~400 行导出体 = `stmoe_tensor_dump_body.frag`）。prefill 功能无变化，`STREAM_MOE_TENSOR_DUMP` 宏门控不变。

> 注意：route-b / prefill **不含任何 frag new-file**（frag 在主仓库常驻）；**不含 server-context**
> 专属改动（锚点全在 phase1 macros）。转换器不再需要 gguf patch（4K 对齐经内存 seed 上下文实现，
> 见 `src/convert/writer.cpp`）。

## 应用顺序与验证

```
git -C third_party/llama.cpp apply patches\streammoe-macros.patch patches\tsc_timer.patch \
    patches\route-b-inject.patch
```

- Phase 1 必选（顺序可互换）；2a 可选。
- 验证：临时 worktree 检出 HEAD → 按序 apply → 与工作区逐字节一致（2026-10-09：新 3 patch 栈 24 文件逐字节一致，见 `temp/patch_replay_new` 方法）。
- 叠加纪律（README 旧版铁律沿用）：在已有 patch 基础上改代码前先 commit 父仓库 + 快照
  `git -C third_party/llama.cpp diff > temp/patch_backup_<date>/working-tree-full.patch`。
- 每次 vendored 改动收尾：重生成受影响 patch → `python scripts/patch_map.py --update && python scripts/patch_map.py --check` 更新契约索引（见 `docs/contracts/`）→ 临时 worktree apply 验证逐字节一致 → commit。

## 构建变体（tag → features → 输出）

| tag | STREAM_MOE_FEATURES | 宏（根 CMakeLists 定义）| 用途 |
|---|---|---|---|
| `main` | route_b | STREAM_MOE_ROUTE_B | `StreamMoE` 别名（生产 DLL 版）|
| `StreamMoE` | route_b | STREAM_MOE_ROUTE_B | **旗舰动态多 DLL 版**：`BUILD_SHARED_LIBS=ON` + `GGML_BACKEND_DL=ON` + `GGML_CPU_ALL_VARIANTS=ON`（含 `ggml-vulkan.dll` / `ggml-cuda.dll`），无导出代码 |
| `upstream_dump` | tensor_dump | STREAM_MOE_TENSOR_DUMP | 静态 prefill 导出（上游基准，无 vulkan）|
| `upstream_vulkan_dump` | tensor_dump | STREAM_MOE_TENSOR_DUMP | 同 + vulkan（Vulkan0 对比）|
| `StreamMoE_dump` | route_b,tensor_dump | 两者 | **完整导出动态多 DLL 版**：同上多 DLL + `tensor_dump` |
| `StreamMoE_cuda` | route_b | STREAM_MOE_ROUTE_B | 静态 CUDA+Vulkan 构建（`-march=znver3`）|
| `asan` | route_b | STREAM_MOE_ROUTE_B | ASan（MSVC cl，build.bat asan）|

- 变体隔离：每 tag 独立 `build/<tag>/llama-build`，features 固化在各自 CMakeCache。
- vulkan 构建修复无 patch：`build.bat` 经上游 `VULKAN_SHADER_GEN_CMAKE_ARGS` hook 传工具链。
- POSIX：`Makefile` 薄转发（cmake+ninja），TAG→features 映射同 build.bat（见 Makefile）。

## 主仓库 route-b 引擎源码（不靠 patch）

`src/`（backend/io/loader/pool/profile/server）随主仓库 commit，经 phase1 的
`src/CMakeLists.txt`（STREAM_MOE_SRC）编进 `llama`（静态 `llama.lib` 或共享 `llama.dll`）。这是 StreamMoE 引擎本体，
**不属 vendored patch**——单独 git 管理。

## 补丁铁律（添加 2026-09：消灭 phase2a/2b patch 的长线目标）

＞ 长线目标（2026-10-09 进展）：**phase2b 已消除**（tensor-dump-llama.patch 删除，导出体全进 frag）；2a 简单部分已消除（arg/preset/speculative/CMake/context 钩子全进锚点+frag，源列表搬 `src/cmake/`）。剩余 2a 逻辑改行（loader/model/KV/llama.cpp）因改的是既有逻辑行而保留 patch——frag 只能缩成 1 行锚点调用，改行动
作本身消灭不掉。只留 streammoe-macros.patch + route-b-inject.patch + tsc_timer.patch。

**vendored 需改动时的处理：**
1. 小插入（钩子/几行调用）→ 不直接 patch vendored：R phase1 → phase1 加 include 锚点→ apply phase1 → 写 frag 内容（主仓库 patches/<phase>/）
2. 大块逻辑 → 倾向主仓库独立 cpp（src/ 下，CMake STREAM_MOE_SRC 编入，像 route_b_chain.cpp），vendored 只锚点调用；或大块也 frag（include 大 frag 可行）
3. **不得不直接改 vendored 时 → 先问用户**（不要自作主张积累欠账）

### Phase 2（扩展数据类型）
- `mxfp8.patch`：
  - 新增自定义高位类型 `GGML_TYPE_MXFP8 = 144`（`QK_MXFP8 = 32`、`sizeof(block_mxfp8) = 33`，`1 × UE8M0 + 32 × FP8_E4M3`），供 DeepSeek-V4.1 Engram/PLE 表无损减半存储（`366.22 GiB -> 188.83 GiB`）。
  - 覆盖 `ggml`（`to_float` / `from_float_ref` / `quantize_mxfp8` / `ggml_validate_row_data` / CPU `GET_ROWS` / CPU `CPY` 到 `F32/F16/BF16`，`MUL_MAT` 显式返回不支持）、`gguf-py` 与 `convert_hf_to_gguf.py`（`--engram-dtype {auto,mxfp8,bf16,f32}`，`--ple-only` 跳过 routed experts）。详参 `docs/contracts/mxfp8.md`。
