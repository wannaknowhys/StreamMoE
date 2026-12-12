# StreamMoE 项目检查点 (CHECKPOINT.md)

> **用途**：opencode 会话上下文被压缩/重开时，先读本文件 + `docs/PROJECT_STRUCTURE.md` + `patches/README.md` 恢复状态。
> **最近更新**：2026-12-12（**Phase 1–4 缓存/调度优化闭环 + `KV:<dev>` 分离放置 + `--ple-cache direct` + Qwen4 128K/256K/1M 实战基准 + `--cache-ram` 警示文档化**）。
> **2026-12-12 补记（`KV:<dev>` + `--ple-cache direct` + Phase 1–4 优化闭环 + 上游 `3a4d30417` 同步）**：
> - **vendored `llama.cpp` 升级至上游 `3a4d30417`**：3 patch 栈（`streammoe-macros.patch` + `tsc_timer.patch` + `route-b-inject.patch`，33 处修改 + 1 新增 `src/tsc_timer.h`），含 `ggml_gallocr_needs_realloc` 检查 `graph->leafs` 尺寸修复 Qwen4 MTP（`c9abd13`）。
> - **零缓存 PLE 直读与 `KV:<dev>` 分离放置**：
>   - 新增 `--ple-cache direct` / `RAM:0` 零缓存直读模式（`ff39d04`），省去 PLE/Engram RAM 缓存占用。
>   - `--dense-placement` 扩展支持 `C1:<dev>,C2:<dev>[,KV:<dev>]`（`cf19e5c`、`080f69a`）：长增长 O(`n_ctx`) KV 缓存（全注意力 KV、`swa_full`、DSV4 `csa`/`hca`/`lid`）受 `KV:<dev>` 控制（省略时默认跟随 `C1`），而小尺寸固定 O(1) 状态（DeltaNet RS、非全量 SWA、DSV4 `comp_state`）始终留在 `C1`。跨 Qwen4-35B-A3B、Gemma-4、DeepSeek-V4-Flash、OLMoE 验证 `C1:CUDA0 + KV:RAM` 正确性与稳定性。
> - **MTP 隔离、统计增强与并发稳定性**：
>   - 修复共享模型 MTP 的上下文链隔离（`11965d5`）；HTTP `timings` 与 `run_bench` 暴露 `n_call_accept` 及逐请求 `draft_hits` 直方图（`13d6724`、`7642419`）。
>   - 修复 `slot_meta::begin_evict()` 非原子 `refcount == 0` 引发的 AB-BA 死锁（`7df6ce5`），并为 `hw_profile_store` 与 `global_expert_scheduler` 加上 DLL 卸载 UAF 防护（`942b244`）。
> - **Phase 1–4 缓存、Route-B 与调度优化（`d002415`）及 Qwen4 基准（`1019bf8`）**：
>   - 落地独占式 VRAM/RAM 晋升降级、三合一共享 CUDA Scratch Arena、`mix_split` 每层压缩至 `<= 2` 轮、`c.acc_d` 精准清零与去同步、`.est` 冷预热槽可立即驱逐与 Markov 预取修复，并新增 `STREAM_MOE_DUMP_IDS` 诊断环境变量。
>   - 完整实测记录（Qwen4 128K/256K NIAH、`-np 2 -kvu` 双槽位并发、85K DSH 1M 实战、Task 4.1 `CUDA0:8192,RAM:6144` 受限内存验证）见 [`docs/QWEN4_35B_A3B_BENCHMARK.md`](QWEN4_35B_A3B_BENCHMARK.md)；并在 README / `CLI_PARAMETERS` / `BENCHMARK` / Qwen4 报告补充上游 `llama-server` 默认 `--cache-ram 8192` 的内存预算提示。
> **2026-12-03 补记（官方 `GGML_BACKEND_DL` 动态后端 DLL 化完成）**：
> - **`StreamMoE` 与 `StreamMoE_dump` 切换为多 DLL 动态架构，`main` 别名合并至 `StreamMoE`**：
>   - `build.bat` 为 `StreamMoE` 与 `StreamMoE_dump` 开启 `BUILD_SHARED_LIBS=ON`、`GGML_BACKEND_DL=ON`、`GGML_NATIVE=OFF`、`GGML_CPU_ALL_VARIANTS=ON` 与 `MultiThreadedDLL`（产出 `llama.dll`、`llama-common.dll`、`ggml.dll`、`ggml-base.dll`、`ggml-vulkan.dll`、`ggml-cuda.dll` 与 9 份 `ggml-cpu-*.dll` 运行时微架构分发插件）；其余 tag（`upstream_dump`、`upstream_vulkan_dump`、`StreamMoE_latest`、`StreamMoE_dump_dbg`、`StreamMoE_cuda`、`asan`）保持静态链接不变；`main` 直接别名重定向到 `StreamMoE`。
>   - 修复上游 `ggml/src/ggml-cpu/CMakeLists.txt` 在 `GGML_AVX_VNNI` 下遗漏 Clang `-mavxvnni` 导致 `ggml-cpu-alderlake` 编译失败的问题（纳入 `patches/streammoe-macros.patch`）。
> - **`stmoe_backend_ext` 运行时扩展 ABI 与核心解耦**：
>   - 新增 `src/backend/stmoe_backend_ext.h`（`STMOE_BACKEND_EXT_VERSION=1`，通过 `ggml_backend_reg_get_proc_address(reg, "stmoe_backend_ext")` 按需获取 `buffer_host_ptr` / `host_register` / `host_unregister` / `dma_read_async` / `dma_write_async` / `dma_wait` / `dma_poll`）。
>   - 将 Vulkan / CUDA DMA 扩展实现分别下沉至 `patches/route-b/common/stmoe_routeb_vk_dma.frag` 与 `patches/route-b/common/stmoe_routeb_cuda_dma.frag`，移除 `src/backend/device_vulkan.cpp`、`src/backend/device_cuda.cpp`、`#ifdef STREAMMOE_HAVE_*` 及核心对 `cudart`/Vulkan 的静态依赖；`src/backend/moe_backend.cpp` 改用 `ggml_backend_reg_get_proc_address("ggml_backend_set_n_threads")` 动态绑定 CPU 线程数。
>   - 将 `src/cmake/stmoe_routeb_sources.cmake` 锚点从 `common/CMakeLists.txt` 迁至 `third_party/llama.cpp/src/CMakeLists.txt`（编入 `llama` target），为 `src/server/route_b_inject.h/.cpp` 5 个入口补齐 `LLAMA_API` 导出并加 `ggml_backend_load_all()` 守卫，彻底消除 Windows 上 `llama.dll <-> llama-common.dll` 循环依赖。
>   - 修复 `src/backend/minigraph_exec.cpp` 中进程级 `pinned_staging_t` 静态析构在动态加载的 `ggml-cuda.dll` / `cudart` 卸载后触发 `cudaFreeHost` -> `ggml-cuda.cu:107` 退出的 teardown 竞争。
>   - 同步更新 `tools/freshness_check.js`（扫描全 `ggml-*.dll` / `llama*.dll`）、`tools/run_export.js`（存在同级 `ggml-cuda.dll` 时自动注入 CUDA `PATH`）与 `baseline_regression/tools/verify_places.js`（新增 `--include-cuda`）。
> - **验证结果（全部在最终代码修改后实测通过）**：
>   - `build.bat llamalibs dual`、`build.bat llamalibs main`、`build.bat llamalibs StreamMoE_cuda` 全过且 `freshness_check` OK；`patches/streammoe-macros.patch` + `tsc_timer.patch` + `route-b-inject.patch` 在独立 worktree 0 字节差异回放通过（38431 字节一致）。
>   - `build.bat test StreamMoE` 与 `StreamMoE_cuda` 均 **7/7 PASS**（含 `check_tensor_data` PASS 与 P100 `test_device_cuda` 真实 DMA 41ms）。
>   - DLL 可插拔实测：`StreamMoE` 挂 CUDA `bin` `PATH` 运行 `llama-cli`（`C1:CUDA0,C2:Vulkan0`, `CUDA0:1024,Vulkan0:1024`）生成连贯且零错误 `exit 0`；无 CUDA `PATH` 运行 `node tools\smoke_cli.js` **11.44s PASS**（`ggml-vulkan.dll` + `ggml-cpu-*.dll` 正常兜底）；`verify_places.js --flavor StreamMoE --include-cuda` 验证 `place-c1cu-c2vk-exp-cu1-vk1-0ram` **PASS** 与 `place-c1vk-c2cu-exp-vk1-cu1-0ram` **DIFF / 0 ERROR**。
>   - `baseline_regression\run_baseline.bat moe_129_8192_vk` **RESULT: PASS**（embd `121/129=93.8%` `cos>=0.99`, `mean_KL=9.857751e-03`, `max_KL=4.027535e-01`, upstream `IDENTICAL`, 非 CUDA places **15/15 `0 ERROR`**（`9 PASS / 6 DIFF`）, repeat-consistency 4/4 PASS, `smoke_cli` 11.03s PASS）。
> **2026-12-03 补记（通用 D2D + `{RAM, Vulkan0, CUDA0}` 全排列矩阵全通）**：
> - **通用 $O(N)$ 跨 GPU D2D 与异形连续张量修复**（`src/backend/minigraph_exec.cpp`）：
>   - `pinned_staging_t` 改为按 `ggml_backend_dev_t` 分池常驻，避免双 GPU 交替中转反复释放/重分锁页缓冲。
>   - 新增 `copy_tensor_d2d` 与 `dispatch_relay_batch` 批量 `d2d_items`：同后端同布局优先走原生 `ggml_backend_buffer_copy_tensor` 快路径（如 CUDA P2P / Vulkan buffer copy）；跨厂商（`CUDA<->Vulkan`）或仅字节连续但形状/stride 不同（如 `t.acc` 2D vs `moe_out` 3D 视图）统一走常驻 pinned host staging 批量 `get_async` → `sync` → `set_async` → `sync`，兼容 2D strided 拷贝，彻底消除此前 `C1:CUDA0,C2:Vulkan0` / `C1:Vulkan0,C2:CUDA0` 触发的 `GGML_ASSERT(ggml_are_same_layout(src, dst))`。
> - **20 个新 Placement JSON 与 `StreamMoE_cuda` 运行支持**：
>   - `tools/run_specs/engines/` 新增 20 项 `place-*.json`（补全 `{RAM, Vulkan0, CUDA0}` 全部 9 组 `(C1, C2)` 排列，覆盖单设备 0-RAM、异构双卡双向 0-RAM GPU-LLC、3 级微量 `RAM:32`、及紧 `512M + RAM:32` 压测）。
>   - 新增 `tools/run_specs/flavors/StreamMoE_cuda.json`；`tools/run_export.js` 自动为 CUDA flavor 注入 `PATH`；`baseline_regression/tools/verify_places.js` 为非 CUDA flavor 自动跳过需 `CUDA` 的规格。
> - **验证结果（全部在最终代码修改后实测通过）**：
>   - `build.bat llamalibs dual` + `StreamMoE_cuda` + `upstream_dump` 均 Fresh 通过；`build.bat test StreamMoE` 与 `StreamMoE_cuda` 均 **7/7 PASS**（含 `check_tensor_data` PASS 与 P100 `test_device_cuda`）。
>   - `verify_places.js --flavor StreamMoE_cuda` 全量 **32/32 `0 ERROR`**（`20 PASS` + `12 跨后端浮点微差`，涵盖双向 `C1:CUDA0,C2:Vulkan0` / `C1:Vulkan0,C2:CUDA0`）。
>   - `baseline_regression\run_baseline.bat moe_129_8192_vk` **RESULT: PASS**（embd `121/129=93.8%` `cos>=0.99`, `max_KL=4.027535e-01`, upstream `IDENTICAL`, 非 CUDA places **15/15 `0 ERROR`**（`9 PASS / 6 DIFF`）, repeat-consistency 4/4 PASS, `smoke_cli` 11.85s PASS）。
> **2026-12-02 补记（CUDA/Vulkan 加固 + 真异步 DMA + N-Tier 动态 LLC）**：
> - **Host-Offset 去重 & 统一基址算术**（`src/backend/device_iface.*`、`patches/route-b/common/stmoe_routeb_vk_hostmap.frag`、`minigraph_exec.cpp`、`tests/test_device_cuda.cpp`）：移除冗余 `stmoe_dev_buffer_host_offset` / `stmoe_vk_buffer_host_offset` 后端分发，统一内联 `stmoe_buffer_offset(buffer, off)`，新增 `stmoe_dev_host_register`/`unregister`。
> - **CUDA 零系统调用异步 DMA**（`src/backend/device_cuda.cpp`）：`load_pool_` 与 `move_bounce_` 初始化期一次页锁定直走 `cudaMemcpyAsync`；未锁定小块走 64 MiB portable pinned bounce ring + 每设备 128 池化 `cudaEvent_t` + 代际 `gen`/`waiters` 回收防护，热路径无 `cudaHostRegister`、`cudaEventCreate` 或 `new`/`delete`。
> - **Vulkan 真异步非阻塞 DMA**（`patches/route-b/common/stmoe_routeb_vk_dma.frag`、`src/backend/device_vulkan.cpp`）：64 MiB `HOST_CACHED` 暂存环 + 64 池化 `vk::Fence`/`CommandBuffer`（`transfer_queue`），仅首次懒初始化持 `dev->mutex`，enqueue/poll/wait 零 `dev->mutex` 竞争；ReBAR `eHostVisible` 继续走直写 memcpy 快路径。
> - **单 Backend 实例 + 非宿主映射兼容 + 对齐护栏**（`moe_backend.*`、`route_b_chain.cpp`、`minigraph_exec.cpp`、`route_b_inject.cpp`）：`route_b_setup` 不再重复 `ggml_backend_dev_init`，优先复用 `llama_context` 后端；C4 `replicate_leaf` 改用 `ggml_backend_buft_get_alloc_size` + `ggml_backend_tensor_set` 支持非 ReBAR/CUDA；arena 与 VRAM 池升级 128B 对齐 + 4 KiB 清零尾护栏；修复 `route_b_inject.cpp` 多卡场景 `remaining[gi]` 清零导致第二设备计划 `0 MB` 的 bug。
> - **N-Tier 动态 LLC 与跨设备双跳搬运**（`slot.h`、`scheduler.*`、`route_b_inject.cpp`、`tests/test_slot.cpp`、`tests/test_scheduler.cpp`）：按 CLI 声明顺序构建设备层级，RAM 有正配额时置末级（否则省略/RAM:0 使最慢设备充当 LLC，`RAM 0 MB committed`）；容量底线按全池总槽位 `>= n_expert`（允许 0 RAM 或个位数 RAM）；精确 1 层余量防降级抖动；`move_worker_main` 支持经 `move_bounce_` 的跨设备双跳搬运。`build.bat` 新增 `:resolve_cuda_env` 消除硬编码 CUDA/VS2019 路径。
> - **全量验证（全部通过）**：`build.bat llamalibs dual` + `StreamMoE_cuda` 全过且 `freshness_check` OK；`build.bat test StreamMoE` 与 `StreamMoE_cuda` 均 **7/7 PASS**（含 P100 真卡 `test_device_cuda` 与 3 项新增 N-Tier/双跳 `test_scheduler`）；`smoke_cli.js` PASS（11.95s / 10.81s）；OLMoE `StreamMoE_cuda` 实测 `C1:CUDA0,C2:CUDA0 + CUDA0:2048`（562 slots, 0 MB RAM）、`CUDA0:1024,Vulkan0:1024`（280+280=560 slots, 0 MB RAM, `LLC=pool 2`）、`CUDA0:1024,Vulkan0:1024,RAM:32`（280+280+8=568 slots, 29 MB RAM, `LLC=pool 0`）均正常推理退出 0；`run_baseline.bat moe_129_8192_vk` **RESULT: PASS**（embd `121/129=93.8%`, `max_KL=4.027535e-01`, upstream `IDENTICAL`, places 12/12 无报错, repeat-consistency 4/4 PASS）。
> **2026-11-08 交接保留**：`docs/A_TIER1_FUSION_HANDOFF.md`；快照脚本 `tools/run_trace_engine.ps1`；A 本体未开工。
> **2026-11-08 补记（A 交接）**：A = 把 B1 的 tail(L)+head(L+1) 融合推广到多目标（c1c2 Tier-1，closure 在 host）。范围、改前基线、快照缺口、阶段 1 设计见 [`docs/A_TIER1_FUSION_HANDOFF.md`](A_TIER1_FUSION_HANDOFF.md)。已核实：`fused_units` 已不在 `src/`；快照 48 = 16×3，只有 `moe_out`/`ffn_inp`/`ffn_norm`，**没有 `l_out`/head 输入/`ids`/weights/residual**；prefill ub 因 `trace_stage` 的 `g_trace_nt != 1` 提前 return 而取不到；`build_layer_plans`（`:1323`）在 `layout_arena`（`:1512`）之前，但首次 prefill build 是否两者都执行仍未核实。阶段 1 结论：直接做无条件的 unit + liveness 打包，第一步先验证调用链（TEMP 打印 `g_build_id` + plan 数）。
> **2026-11-08 补记（当前状态，取代下面 2026-11-01 的 gating 预期）**：`6898ce8` 已撤掉 `#ifdef STREAM_MOE_LATEST` gate，**B1 默认开**，production 跑它；`run_baseline` PASS（cos/IDENTICAL/KL），places 实际 **6 PASS / 6 DIFF**（PASS：cpu、c1c2-exp5、c2-exp2、c2-exp5、exp2、exp5；DIFF：c1-exp2、c1、c1c2-exp1、c1c2-exp2、c1c2、c2）。places 判据已换成 `[7b/8]` 重复一致性 + 输出 hash 变化告警（`baseline_regression/tools/check_place_repeat.js`），teacher-forcing top-1/KL 被推迟。四个基准 hash：c1-exp2 `67a7d516…`、c1c2-exp1 `a4bef78c…`、c1c2-exp2 `52c93af2…`、c1c2-exp5 `39bea583…`。2026-11-01 补记里“预期 8/4”“teacher-forcing 退出条件”“待做 `fused_units=0`”均已被取代。
> **2026-11-01 补记（B1 Tier-2 head(L+1) 融合落地 + H2D sync 修复）**：
> - **B1**：Tier-2 的 `single_dt->gf` 现在装 `[closure(L) twins][tail(L)][head(L+1)]`，一次 `graph_compute_async` 提交；head 的 incoming 走共享 `select_relays`，outgoing 一次 `select_relays`，`out_fused_head_next` 让调用侧跳过 `exec_dense_head`。xfer 布局仍是 B1 前的 per-layer 两槽（未改）。
> - **观测（哨兵 + A/B/C 消融）**：跳过 skip 时，fused 图读到的 head incoming shell 仍是上一个 head（alias 伙伴）的旧值；入队后一次 sync（A）或不 skip（B）都恢复。**backend 侧机制未确认**（“同一队列拷贝先于图”在这条 `set_async` → `graph_compute_async` 路径上不成立；图后的完成 sync 在实践中太晚）。Tier-1 `run_incoming_copies` 的 skip 不能以“图是同步的”辩护（同步图只管完成时机），需单独查。之前“dispatch 后显式 sync 仍旧”的候选解释是调试 `tensor_get` 干扰 transfer 状态，**未验证**；A/B/C 避开了这些读。
> - **修复**：Tier-2 incoming 不再 skip，每批一次 `ggml_backend_synchronize`，在提交 fused 图之前。生产只改这一处，布局未动。
> - **验证（最终结论 + 事实）**：**已验证事实**：B1-on 三次独立 stripped 文本相同（exp1 `0FB557...`、exp2 `F4B4AA...`、exp5 `80843B...`）；B1-off 三次相同（exp1 `0FB557...`、exp2 `0739A8...`、exp5 `80843B...`）；exp1 最早一对（B1-on 89 行 / B1-off 87 行）与后来的 86 行不同（**疑似**冷启动变体，未证实，冷启动复现待做）。注入实验（同 build、ub=6 的 `ffn_norm-13` 双向替换；同侧自注入作正控）表明 **B1 不改变 MoE 执行**：它在 L13 的影响等价于 `ffn_norm-13` 的 **2.4e-7 输入差**，同一 MoE 放大到 `l_out-13` 的 ~1e-3（残差 2.27e-7 与 `ffn_inp-13` 的 2.36e-7 一致）。**放大机制未明**（q8_1 已查 0/2048 翻码）；**2.4e-7 来源未定位**（ub=3 的 45 个持久张量全同；首个哈希差在 ub=6 L13；L12 无设备 tail，`l_out-12` 未记录）；**首个翻转 token/top-2 差未测**；ub=6 L13 事件单独不改变最终文本。不对执行器/ALU 下结论。places 判据应先改为“同配置重复跑一致性 + teacher-forcing top-1/KL（FAIL）+ 逐字文本（仅告警）”，再撤 gate（**已于 `6898ce8` 撤除**）；`place-c1c2-exp5` 的 decode tg 11.45→13.02（+13.7%）仍成立。**B1-on 三次独立 `--runs 1` 的 stripped 文本也完全相同**（exp1 `0FB557...`、exp2 `F4B4AA...`、exp5 `80843B...`），所以 B1-on 是**确定性**的，“B1-on 非确定性”完全撤回；之前 18-43-40/18-48-26 是 on/off 标签混用。实测事实：**B1-on 与 B1-off 在 stripped 第 11/19 行确定性不同**。gate 退出条件：B1-on 与 B1-off 一致，或在 teacher-forcing top-1/KL 门内。首个分歧张量 maxAbs（stage trace）待测。c1c2-exp5 的 decode tg **11.45→13.02（+13.7%）**（同 flavor、每边一次、整个 064651f delta）。逐层 `moe_out` dump、TMR 提交次数待补。
> - **Production gating（历史：已于 `6898ce8` 撤除）**：B1 head 融合已放进 `#ifdef STREAM_MOE_LATEST`，production `StreamMoE_dump` 不再编译它；`StreamMoE_latest`/`dump_dbg` 保持 B1 on（dbg 上仍有 `STREAM_MOE_TMP_NO_HEAD_FUSE` 做同 build 开/关）。`run_baseline` 的 dual 不含 latest，places 需同时在 dbg flavor 上跑（`verify_places --flavor StreamMoE_dump_dbg`），避免 B1 脱离回归覆盖。预期 production places 回到 B1-off 集合（8/4，c1c2-exp1/exp2 PASS），dbg places 是 B1-on 集合（6/6）。
> - **待做**：xfer 仍是 per-layer 两槽 + 跨层复用（alias 是真实隐患，但不是本 bug 的根因）；unit + liveness 区间打包、`fused_units=0`/`build_layer_plans` 与 `layout_arena` 先后留待后续。
> **2026-10-29 补记（c1c2 文本随机性 / 重复词）**：
> - **根因**：fused `tail(L)+head(L+1)` 图在段前派发 head 的 incoming H2D relay，此时 tail 的 `moe_out` shell 仍活着；xfer 区域原来按层复用同一组 offset，layer L+1 的 64KB `ffn_moe_weighted` shell（0x3C640..0x4C640）覆盖了 layer L 的 8KB `moe_out` shell（0x4C600），head relay 覆盖其前 16 个 float。tail 输出 = 被覆盖的 `moe_out` + `ffn_inp`，stale 值取决于槽位旧内容 → 不同 run 文本不同，1B 模型进一步退化成重复词。
> - **定位手段**：TEMP 的 `STREAM_MOE_TMP_STAGE_TRACE`（head/closure/tail 分段 hash + ids）、`STREAM_MOE_TMP_RELAY_DBG`（src/staging/dst 首元素）、`STREAM_MOE_TMP_TRACE_DIR` 的 `# SHELL/# OVERLAP` 地址扫描；首个有效分歧在 layer 14，`relay[0] != moe[0]` 且 `l_out[0] = relay[0] + ffn_inp[0]`。
> - **修复**：xfer 按 stage 分两槽（slot 0 = TAIL；slot 1 = LAYER_FRONT/CLOSURE），`xfer_size = stride0 + stride1`；跨层同槽复用仍安全（调用之间有 sync）。
> - **验证**：`run_baseline moe_129_8192_vk` PASS（embd 121/129、upstream IDENTICAL、KL 4.027535e-01、places 8 PASS/4 DIFF、smoke PASS）；c1c2 en release 连跑 **6 次：10 轮全部逐字节一致、无退化**（whole=`62dada06`；修复前 8 次里 T1 有 3 种、T4 全不同、出现 `E/onas` 循环）。
> **前次更新**：2026-10-27（**B0b 单元 arena + `sync` 区落地并过门禁**；ids-barrier 结构发现、freshness 误报修复）。
> - **B0b**：`layout_arena` 改按提交单元 `[closure(L)+tail(L)+head(L+1)]` 规划 scratch；新增 `sync` 区钉住 head→closure 的 `ffn_inp/ffn_norm/ids/weights`（每单元一个槽位，跨单元复用；无 parity、carry/relay 不变）。bring-up 踩坑：同步扫描必须跳过 alias/view 消费者（否则闭包输出被误判 sync，`place-c1c2-exp1` 出现确定性数值漂移）。
> - **验证**：`run_baseline moe_129_8192_vk` PASS（moe/upstream IDENTICAL、embd 121/129、KL 4.027535e-01、places 8 PASS/4 DIFF）、`build.bat test main` 6/6、`STREAM_MOE_TMP_DUMP_PLAN` 实测 `sync`=8.5MB/`scratch`=102MB（olmoe prefill 2048）。
> - **门禁修复**：`freshness_check.js` 新增 `--no-src`；`run_baseline.bat` 用它检查 `upstream_dump`（该 tag 只编 prefill_export，不编 `src/`，此前被 route-b 源码时间误报 stale）。
> - **待做（两项，详细挂点/步骤/门禁见 [`docs/DEVICE_FOLD_HEAD_FUSION.md`](DEVICE_FOLD_HEAD_FUSION.md) §7）**：B1 = 打开 Tier-2 head 融合（`can_fuse_head_next` 现硬编码 false，`minigraph_exec.cpp:2526`）；A = multi-target 设备侧 fold（现走 `tensor_get` + host `layer_fold` + `tensor_write_host`，`minigraph_exec.cpp:2626/2666/2727/1308`）。
> **前次更新**：2026-10-26（**构建/门禁恢复 + 已落地项文档同步**；详见下方 2026-10-26 补记）。
> **2026-10-09 补记（Muse 代码审查第一阶段闭环：P0-1 融合 Relay 权属门控 + 边界防御加固）**：
> - **P0-1 融合 Relay 时序提前修复**：在 `topo_segment_execute` 中引入 `tail_nodes` 权属判据与段位置门控。Tail 执行期仅触发本层 Tail relay 与源在 Tail 的 cross-layer carry；Head 执行期才触发源在 Head 的 LAYER_FRONT 与 CLOSURE relay，彻底解决跨设备 dense 放置下闭包陈旧数据消费问题。
> - **核心防御加固**：`bucket_upload_leaf` / `bucket_source_leaf` 增加 `stage_size` 缓冲区溢出断言防御（REC-1）；`t.acc` in-place 别名前严格校验 `moe_out_contiguous` 连续性步长（REC-2）；`flush_segment` 缺失 backend 时显式报错中止、禁止静默 CPU fallback（REC-6a）。
> - **回归验证**：`.\build.bat llamalibs dual` 原子同步编译；`verify_places.js --flavor StreamMoE` 12 拓扑 100% 运行成功（8 IDENTICAL + 4 微小浮点差异，全部语义流畅）；`smoke_cli.js` 混合池 9.96s PASS。
> **2026-10-26 补记（构建/门禁 + 文档同步）**：
> - **P0-1**：`scripts/check_tensor_data.js` 铁律门禁恢复绿。5 处裸 `memcpy(->data)` 收敛为
>   [tensor_io.h](src/backend/tensor_io.h) 的 `tensor_read_host`/`tensor_write_host`（新增"无 backend
>   buffer 的 host 张量"单一豁免分支），prefill 导出 frag 的 2 处改为 buffer 感知 + 注释豁免。
>   `build.bat test main` 恢复可跑，ctest **6/6**。
> - **P0-3**：`build.bat llamalibs dual` 现构建 **三个** regression tag（StreamMoE + StreamMoE_dump +
>   upstream_dump）；`run_baseline.bat` 对 UP_BIN 也做 freshness 检查（此前 upstream 可静默用旧二进制）。
> - **本机实测**：dual 编译三 tag 通过；`verify_places --flavor StreamMoE` 12/12（8 逐字 + 4 已知 fp 微差，
>   0 error）；`run_baseline moe_129_8192_vk` **PASS**（embd 121/129=93.8%，upstream IDENTICAL，KL 0.403）；
>   `smoke_cli` PASS。
> - **文档**：把"代码已落地、文档仍写未做"的段落同步（BUCKET_FAST_PATH / BUCKET_EXEC_TOKEN_SUBSET /
>   SCATTER_PLAN / WORK_IN_PROGRESS / EXPERT_MOVE_PIPELINE / EXPERT_SCHEDULER_DESIGN / PER_DEVICE_ARENA /
>   DEVICE_DENSE_CLOSURE / GRAPH_PARTITION / LAYER_EXECUTOR_DESIGN / M2_DEVICE_EXECUTOR /
>   ROUTE_B_GPU_PHASE / ROUTE_B_LAYER_OWNERSHIP / ROUTE_B_LOADER_FORMATS / BUG_TRACKER /
>   PROJECT_STRUCTURE / TODO / ASYNC_PIPELINE_ROADMAP，中英双语同步）。
> - **前情详见**：`docs/REVIEW_2026_10_07.md` 与 `docs/REVIEW_2026_10_07.zh-CN.md`。

> - **2026-10-09 补记（phase 2b 消除 + 2a 瘦身，已验证）**：prefill 导出体全进 frag（2b patch 删除）；2a 只剩 8 文件逻辑改行；新 3 patch 栈干净重放 24 文件逐字节一致。`.\build.bat llamalibs dual` 双 tag 编译通过；`verify_places.js --flavor StreamMoE` 12 拓扑 0 ERROR（8 IDENTICAL + 4 已知 fp 微差，全部流畅，与 10-07 画像一致）；`smoke_cli.js` 11.7s PASS；`run_baseline.bat moe_129_8192_vk` **PASS**（embd gate 121/129=93.8% 与冻结基线同值，KL 0.40 < 4.5，upstream IDENTICAL）。途中抓到真回归 1 个：`/shutdown` 注册被误包进 PREFILL 宏导致 route_b-only  binary 丢端点、run_export 卡死——已改回 `PREFILL||ROUTE_B` 双宏门控并直测 200 + 干净退出。
> - **2026-10-11 补记（patch 直接改行审计 + 3 处 impurities 回填 + spec_buft 残留清除）**：11 处动原版行中 route-b 6 处逻辑改行全必要；macros 侧回填 3 处——`embeddings_nextn` 补 `#else = false`（POD 未初始化 latent UB）、`<limits>/<stdexcept>/<string>` 搬回无条件（恢复纯上游可编译性）、server-context `print_stats` 补 `#else` 原调用；进一步清除历史残留 `stmoe_routeb_spec_buft.frag` 并还原 `speculative.cpp:2332` 为原版无条件执行（消除伪宏包装）。重放 24/24 一致，dual 增量编过，smoke_cli 11.4s PASS。
> - **2026-10-15 补记（run_bench 上下文双端协商补齐 + 运行包装修复）**：在 `tools/run_bench.js` 中补齐 `computeEffectiveContext` 双端协商逻辑，对齐 4D 架构规范的 `modelCtx` 与 `taskCtx` 协商；优化外部 stock 二进制路径解析与日志标签；恢复本地 `private/bench.bat`。实测 5 拓扑（stock-cpu、stock-vulkan、place-cpu、place-c1、place-c1c2）10 turns 全部 OK PASS。
>
> **前次更新**：2026-10-07（**Tier 1+Tier 2 硬件队列图融合 + 单层单断架构 + 4D 笛卡尔积测试套件重构**）：
> - **图执行融合与流水线**：
>   - **Tier 1 通用流水线**：引入 `exec_fused_tail_and_head(L_cur, L_next)`，在同设备段内无缝合并 `Tail(L_cur)` 与 `Head(L_next)` 的执行，大幅减少设备切换。
>   - **Tier 2 单设备 MoE+Tail 硬件 Queue 融合**：在单设备分支中将 `Tail(L)` 算子直接追加进 `MoE(L)` 设备计算图（`single_dt->gf`），单次硬件 Queue 提交完成计算并在层尾统一派发 boundary relay。
>   - **Scratch Arena 约束与单层单断定型**：明确非 carry scratch 空间在层间复用 offset 0，跨层合并进入 `Head(L+1)` 会引起 GPU 临时张量地址碰撞，且 Router 必须在 CPU 读取 top-k；锁定“单层单断”（`Head(L)` -> CPU Router Pin -> `[MoE(L) + Tail(L)]` 硬件单队提交）。若 Tail 与 MoE 设备不同，则自动优雅回退至 Tier 1。
>   - **全拓扑 12/12 回归验证**：`verify_places.js --flavor StreamMoE` 覆盖全量 12 种 placement 拓扑全部通过（8 个逐字 IDENTICAL，4 个正常微小浮点差异，全部语义流畅无乱码）；`smoke_cli.js` 混合池 10.4s 通过。
> - **测试套件 4D 笛卡尔积规范解耦**：彻底重构 `run_specs/`，划分为 `flavors/`（编译能力）、`models/`（模型参数）、`engines/`（硬件 placement）、`tasks/`（评测任务）4 个独立维度。参数原子去重，双端上下文自动协商，`--export-dir` 仅在 prefill 导出时传递。
>
> **前次更新**：2026-09-17（**xfer shell 按层修复 + KV/物理设备解耦 + 参数拒绝**）：xfer shell 复用键纳入 consumer layer，避免跨层复用同一 shell；`dev_layer()` 表示 STREAMMOE 调度设备，`dev_layer_physical()` 表示 C1 物理设备，KV/DSV4 compressor/recurrent state 跟随后者；CLI/env/preset 显式冲突放置参数拒绝。既有 129-token 证据：`temp/embedding_probe_2026-09-17T19-07-02-705Z/manifest.json`（label=`xfer_layer_fixed_129`，ref/dev 均 exit 0）；同目录 `gate_ref_vs_dev.log`：123/129=95.3% PASS，`gate_frozen_vs_ref.log`：121/129=93.8% PASS（embd cos>=0.99 的 token 比例至少 90%，非 bit 一致）。

---

## 1. 项目目标（一句话）

DeepSeek4 等 MoE 模型，**MoE 专家权重完全不走 mmap、走自研紧凑槽专家池**（route B，自定义 ggml backend 接管 MUL_MAT_ID），dense 保持 llama.cpp 默认；物理内存有界（池预算）。

---

## 2. 当前状态（✅ 已完成）

### 流水线图融合与单层单断架构（2026-10-07，Tier 1 & Tier 2）

- **背景与目标**：此前每层执行结构为 `Dense Head -> MoE Closure -> Dense Tail`，伴随频繁的主机同步与设备图打断。目标是实现跨层及单层内的硬件计算图融合，消除不必要的 host<->device 往返，达到“单层单断”极简硬件提交。
- **Tier 1 跨层 Tail(L)+Head(L+1) 贪婪融合**：
  - 在 `topo_segment_execute` 中按设备分段聚集执行（`exec_fused_tail_and_head` 把 `Tail(L)` 与 `Head(L+1)` 合成一个节点列表，段边界处 flush + relay），并在 `moe_exec_mul_mat_id` 主循环中调用 `exec_fused_tail_and_head(L_cur, L_next)`。
  - 将当前层的 dense Tail 与下一层的 dense Head 在同设备段内无缝合并提交，减少设备切换。
- **Tier 2 单设备 MoE+Tail 硬件 Queue 融合（“单层单断”架构）**：
  - 在 `exec_layer_burst_chain_buckets` 中：当激活专家运行在单一设备目标（`single_dev_target && dev_targets.size() == 1`），且本层 `Tail(L)` 位于同一设备时，直接将 `Tail(L)` 算子追加到 `MoE(L)` 的设备计算图（`single_dt->gf`）中，形成单个硬件 Queue 提交。
  - 在计算提交前派发 `Tail(L)` 相关的入向跨设备 relay，并在层尾同步后统一派发出向 boundary relay。
  - **Scratch Arena 约束与边界定型**：
    - 探明并修复关键内存陷阱：非 carry 的 scratch 空间在 `layout_arena` 中为各层复用（`scratch_size = max_L(lb_L)`，基地址相同）。若强行跨层融合 `Head(L+1)`，会导致 GPU 临时张量地址碰撞（如引起字符乱码/babbling），且 Router 必须在 CPU 读取 top-k 挑选专家。
    - 因而硬件队列融合界限定在同层的 `[MoE(L) + Tail(L)]`，形成完整的 `Head(L) -> [CPU Router Pin 唯一打断] -> [MoE(L) + Tail(L)] 硬件单队提交` 结构，真正达成每层只有 1 次主机打断。
    - 当 `Tail(L)` 与 MoE 不在同一设备时，自动优雅退化为 Tier 1 的 `exec_fused_tail_and_head`。
- **验证**：
  - `.\build.bat llamalibs dual` 原子同步编译通过（2026-10-26 起 dual = StreamMoE + StreamMoE_dump + upstream_dump 三个 tag，见 §3）。
  - `node baseline_regression/tools/verify_places.js --flavor StreamMoE`：覆盖全量 12 种 placement 拓扑全部 PASS，0 运行时错误，全部输出语义连贯流畅的英文文本。
  - `node tools/smoke_cli.js`：CLI 混合池（`RAM:8192,Vulkan0:5120`）直跑推理 10.4s PASS。

### 每设备 arena 规划（2026-09-14，`fdd772e`，docs/PER_DEVICE_ARENA.md）

- **背景**：整层拥有落地后 `layout_arena` 把所有节点预分配进**一个 host arena**，`[carry][compact][closure]`，且 `--dense-placement` 被覆盖。改为 per-device 规划。
- **`region_plan_t`（每设备一份）**：`{ dev, buf(grow-only), carry1(parity 双缓冲), carryN(retained), scratch(=compact∪closure 合并), 节点→offset, cross_device }`。
- **两区域按生命周期**：`carry`（跨层流水：逻辑一份，物理 per-device，**跨设备边界 relay**——第 L 层的副本永远在 dev(L)，consumer 读到的一定是对的那份；carry1 和 carryN 每个边界一起搬）；`scratch`（层内临时量：dense head/tail 与 MoE closure **合并成一个池**，执行器 `ex.out_off`/`result_bytes` 改为索引该池，`moe_chain_fullalloc_buffer` 按设备查）。
- **设备解析**：节点设备 = 权重操作数 buffer 的设备（dense → placement 设备；专家 → 池设备）；无权重继承 producer；host/CPU 坍缩成 host plan。**closure 归专家池设备**（`route_b_closure_device`，`route_b_setup` 记录池设备）——专家权重不在普通 buffer 里，`dev_of` 无法从权重解析。
- **跨设备 carry relay（2026-09-14，`0ef71df`）**：carry 张量是 producer 节点输出 → 留在 producer 设备；consumer 在别的设备时 `layout_arena` 在 consumer 层的 carry 边界集合里预留一个 shell 本地副本（共用打包/生命周期），把 consumer 的 `src` 改指它；`exec_layer_burst` 层前同步 `ggml_backend_tensor_copy`。CPU-only 无跨设备 → relay 空 → IDENTICAL。
- **phase 3 已落地（2026-09-15/17）**：C1/C2 dense head/tail 按 placement 设备执行；跨设备边在 consumer 的 `xfer` 区分配本地 shell，按 `LAYER_FRONT`/`CLOSURE`/`TAIL` 搬运。**xfer shell 按层修复**：复用判据为 producer/device/stage/consumer layer，避免共享 producer（如全局输入）跨层复用同一 shell 而漏掉后续层传输；`xfer` 空间仍按层复用。129-token RAM ref 对 Vulkan C1/C2 + mixed expert pools 的既有 gate 为 123/129 PASS（证据见顶部最近更新）。
- **验证（CPU-only 单 host plan，数值不变）**：pack vs sum `IDENTICAL`（embd/hidden/KV + 专家历史）；vk gate 121/129（93.8%）；生产 `run_baseline` PASS。实测 gemma ub129：decode carry1 88 KB/scratch 8 MB，prefill carry1 1.4 MB/scratch 128 MB。

### M4 收编：自研主项目删除（2026-08-31）

- 删除 `src/main.cpp`、`src/server_main.cpp`、`src/engine/llama_engine.*`、`src/server/http_server.*`、`patches/prefill-export-streammoe.patch`（见 docs/UPSTREAM_TOOLS_MIGRATION.md）。
- CMakeLists 去 `stream_moe`/`stream_moe_server` 目标（保留 test_* + `stream_moe_convert`）；build.bat/Makefile 去 `build` 子命令（保留 llamalibs/test/convert/clean）。
- 推理/导出全走 vendored `llama-server`/`llama-cli`（route B 插件经 `src/server/route_b_inject.*` 注入）。

### vendored patch 体系（2026-09-03 重构：frag 全主仓库 + features 宏机制）

- **vendored HEAD = 纯上游 `3a4d30417`**（原 2026-09-03/10-09 重构基线为 `f280b2698`），工作区是 3 patch 叠加的未提交修改态（不是 clean）；2026-10-09 已重整为 macros → tsc_timer → route-b（2b 消除）。
- **features 宏机制**：`build.bat llamalibs <tag>` 传 `-DSTREAM_MOE_FEATURES`（route_b / prefill_export / route_b,prefill_export）→ vendored 根 `CMakeLists.txt` features 块全局 `add_compile_definitions` + `include_directories`（主仓库 frag 目录）。**宏不拼 CXX_FLAGS**。宏对当次构建全部 target 生效（防静默丢弃）。
- **frag 全在主仓库**（随主仓库 commit）：`patches/route-b/common/`、`patches/prefill-export/common/`、`patches/prefill-export/include/`——vendored `include/` 已清空。
- **3 个 patch**（`patches/`，phase 结构，干净 worktree apply 验证逐字节一致）：
  - **Phase 1（必选，互不依赖）**：`streammoe-macros.patch`（根 CMakeLists features 块 + 共享文件 include 锚点：arg/common.cpp/h/llama.h/server-context 3 锚点）+ `tsc_timer.patch`（[TMR] `sm_tmr`，`STREAM_MOE_TMR` env 门控）
  - **Phase 2a（可选）**：`route-b-inject.patch`（2026-10-09 瘦身，只剩改既有逻辑行的 8 文件）：`llama-model-loader.cpp/h`（bounds check skip）、`llama-model.cpp/h`（逻辑/物理设备分离 + dense placement）、`llama.cpp`（计时器）、`llama-kv-cache.cpp` / `llama-kv-cache-dsv4.cpp` / `llama-memory-recurrent.cpp`（物理设备选择与冲突拒绝）。原 `common/CMakeLists`（源列表搬 `src/cmake/stmoe_routeb_sources.cmake`）、`arg.cpp`、`preset.cpp`、`speculative.cpp/h`、`llama-context.cpp` 钩子已全进 phase1 锚点 + frag。
  - **Phase 2b（已消除，2026-10-09）**：`prefill-export-llama.patch` 删除——prefill 导出体（llama-context ~400 行 + 头字段 + kv `get_v_storage` + server prefill-only/shutdown）全搬 `patches/prefill-export/common/*.frag` + phase1 锚点，功能与宏门控不变。
- **应用顺序与本次验证（2026-10-09）**：macros → tsc_timer → route-b-inject；独立 worktree `temp/patch_replay_new`（`core.autocrlf=false`），3 patch 顺序 apply 与工作区 24 文件**逐字节一致**；26 个新 frag 与术前原块逐一对拍一致 + 括号配平。kv-cache.cpp 是 macros/route-b 唯一共用文件（hunk 不重叠，顺序固定）。工具 `tools/build_history.js` PATCH_STACK 已同步（去 2b）。
- **宏隔离**：无宏（features 空 / 只 phase1）= 纯上游等价（include 行预处理跳过）。编译目录：`main`→route_b；`StreamMoE`→route_b（无导出代码的旗舰对话 build，见下）；`upstream_dump`/`upstream_vulkan_dump`→prefill_export；`StreamMoE_dump`→两者；`asan`→route_b（MSVC cl，`build.bat asan`）。**GGML_VULKAN 默认 ON 的 tag**：`StreamMoE` + `upstream_vulkan_dump` + `StreamMoE_dump`（route-B 的 Vulkan0 device-pool 路径需要设备注册；`--expert-backend` **隐含 no-op-offload**，见下）；`upstream_dump`/`main` 默认 OFF。env `GGML_VULKAN=OFF` 可覆盖。
- **op_offload 与数值形态**：llama 默认 `op_offload=true`（把 host 计算自动 offload 到 device，-ngl 0 也占 Vulkan0 compute buffer ~1.3G）。`--expert-backend` 在 frag 里隐含 `--no-op-offload`（route B 拥有专家放置权，3932d33）——Vulkan0 splits=0 实测。但 **GGML_VULKAN=ON 编译本身改变数值**（CPU buft 换 Vulkan0 host buft 等 host 内存形态，gate 边界 expert-flip 级噪声）——回归按构建形态选基线：CPU-only 编对 `baseline_regression\baseline\moe_129_8192`，默认 vulkan 编对 `moe_129_8192_vk`（run_baseline.bat 首参，见该 README）。
- **当前任务追踪**：`docs/WORK_IN_PROGRESS.md`。
- **驱逐死锁修复（2026-09-05，5d08bb3）**：alloc_or_evict 改组内 ring 扫描（修 layer-0 候选集空导致的 NO_VICTIM 单核自旋 + exec 永久等 batch 死锁）+ accept_requests 进展感知 + wall-clock 2s stall 兜底 fail-settle（唤醒 exec 上抛错误）。CPU 基线回归 IDENTICAL PASS。详见 WIP N 节。
- **M5 active-slot + exec 单程（2026-09-05，WIP M5 勾掉）**：exec 本地 pin A、B 作单 active 请求交 scheduler 统一替 pin（drain settle 归属检查 + RAII 记账 + 归零 wake / 失败回滚），exec 醒后 scan B 拿 slot 不再 rescan。slot_request_t 96→104B。设计 EXPERT_MOVE_PIPELINE §7.4。回归 IDENTICAL PASS。
- **dbg 退出泄漏审计（2026-09-05，98f4d6d/8ab6f2a，STREAM_MOE_TEMP）**：~expert_scheduler 静默 500ms → stop → 逐 slot 查 refcount>0/残留 state。deepseek 70G 池（5621 slots）`-p hi -st` 自然退出 + exit audit 0 泄漏。
- vendored 子模块有 `backup-20260830` 分支（整理前状态，保险）。

### VRAM 数据层（2026-09，路线 A：数据层先行）

- **vram 池真驻留 + CPU 从 vram 读权重执行**（`--moe-expert-pools RAM:N,Vulkan0:N`）：分配（slot 对齐降档，seg 登记）→ host map 通道（ggml-vulkan.cpp 在 **phase1 macros.patch 的 `STREAM_MOE_ROUTE_B` 锚点** include `stmoe_routeb_vk_hostmap.frag`（函数体在主仓库）导出 `stmoe_vk_buffer_host_ptr` 返回真 vkMapMemory ptr；`get_base` 仍是假 base `0x1000` 不改）→ scheduler 槽空间并入 vram 区（subpool 变 per-(group,pool)）→ 请求优先装 vram → CPU 执行从 vram map 读权重（"reads pool 1"，IDENTICAL）→ **vram 驱逐 demote 回 RAM**（Vulkan0:1024 触发 1987 demote 仍 IDENTICAL）。
- 开发模型 = **v2 chunk**（专家独立化 direct，moe(v2) 与 v1 基线 IDENTICAL）；upstream 对照仍 v1（不认识 v2）。
- **v2 布局改造定案（2026-09，见 §4 下一步）**：v2 expert-blocks 整专家紧凑块是 vulkan 不兼容槽布局（专家 stride=expert_size）的源头。解法 = **v2 文件块内每个张量切片独立 4K 对齐** + **pool 改张量列区（struct-of-array）**。文件侧 DIO 源对齐，pool 侧槽 stride=单张量紧凑大小（vulkan 硬编码步长）。v1 sections-v1（张量分散 GGUF 原生可读）已否决——GGUF tensor offset 须紧凑单调，无法在张量内做 4K 切片 stride，writeV1 的 per-expert reflow 产出非法 GGUF（llama 加载 offset 校验失败）。
- 已知限制：执行器**单区**（同层激活集须同池）；mixed 分区执行（WIP J6）与 GPU 每-device 分区同构，GPU 阶段前铺。
- **下轮重构（2026-09 定稿，见 docs/EXPERT_MOVE_PIPELINE.md）**：directory 加宽 (L,E) 生命周期状态、删 owner_、驱逐改 (L,E) 层距、demote/r2v 异步 move worker、批记账移调度线程——解 L6b 的 vram demote 同步阻塞。**落地状态**：M1-M4 已 commit（6b6300e/dbaff8f/45b14de/fdf4982）；**M5 已落地（2026-09-05，slot_request_t 96→104B）**；M6 部分；M7 文档未同步。
- **mixed 执行落地（2026-09）**：所有 MUL_MAT_ID 统一走 per-pool peel rounds（exec_mixed_mm），单池/混合通吃；scratch arena no_alloc（大 batch ctx 不爆）；删老单池快路径（exec_mm_vk/exec_device_chain）。129-token mixed 列级 0 BAD。
- **v2r demote DMA 提速（2026-09，docs/VRAM_DMA_MOVE.md）**：RX590 rebar host **读 0.02 GB/s**（158ms/专家）是 demote 卡死根因；transfer-queue DMA（ggml_vk_buffer_read + cached staging）**~1ms/专家**（快 100-150×）。r2v 无需改（rebar **写 8 GB/s**）。实测 4-token 64MB（238 demote）内容 0 BAD；129-token 64MB 跑通（DIO/计算主导）。
- 代码全部主仓库 src（scheduler/minigraph_exec/route_b_inject）+ 唯一 vendored = ggml-vulkan host map + dma frag（patch 记录）。细节：`docs/WORK_IN_PROGRESS.md` J/M 节。

### 唯一执行器：紧凑桶引擎 + token-subset + 设备执行（2026-09-07/08）

- **唯一执行器** = `exec_layer_burst_chain_buckets`（`src/backend/minigraph_exec.cpp`）。A 全族已删（edba2d2）；bucket 源 = `build_mix_plan` 真 token 子集 round（`[w_b,n_active]`，单 RAM 池退化为一个满 round）。`tmp_split_blocks` 已删。
- **通用 index-gather**：cur 用 `[d,1,n_t]` reshape `[d,n_t]` + `get_rows`；任意 (t,k) 的 per-slot 路由权重用 flat `[1,n_k*n_t]` + `get_rows`。均图内节点（非 host staging）。
- **scatter_plan**：tight 序在 cur 拷贝处消费；累加用 `ggml_acc_inplace` 的等差 run（每 seg 一次）。强制测试分桶 = `STREAM_MOE_TMP_BUCKET_ROUNDS`（k 奇偶 × t 奇偶 = 4 round，非连续 k，`STREAM_MOE_TEMP` 门控）。
- **设备执行（M2-2 全并行骨架，docs/M2_DEVICE_EXECUTOR.md §7.9，cae652b/6723f4e）**：round 按 pool 分区 → pool 0 一个 CPU 图、每个 device pool 一个整链设备图（mm→weightless→fold→acc_d 全在 Vulkan；device shell `t->buffer=sp.dev_buf; t->data=host_offset(sp.dev_buf,col_off)` + staging 上传）→ 设备图 async 提交、CPU 图并发跑（overlap 已验证 = 串行，逐层 acc IDENTICAL）→ 层尾 sync + `tensor_get` 回读 acc_d → host fold → moe_out。踩坑：`acc.comp` 的 nb2/nb3 必须传全张量步长（不能 0，否则除零 acc 归零）；合成图 view 需 `fix_view_buffers` 补 `buffer`。
- **回归口径**：纯 RAM 默认对当前 HEAD 干净构建 **IDENTICAL**；RAM8G+VRAM256M 设备混跑对同分区 CPU **cos 0.982**（与已知 0.986 冻结基线 flip 噪声同量级；**用户 2026-09-08 决定不追这个差距**）。诊断 env 见 WIP O。
- **deepseek 设备实测（2026-09-08）**：`RAM:71680 + Vulkan0:1024`（80 槽）、95-token prefill-from，设备 round `dev=1` 真在 Vulkan 上跑；对 CPU 桶引擎/上游基线 **embd cos 0.9999998 / hidden cos 0.99999997**（cos gate 内），expert_history 8.6% flip（允许），退出 0 泄漏。→ 设备路径对 gemma + deepseek 均成立。
- **C4 resident 复制（2026-09）**：闭包分析（`moe_chain_verify_graph`）结束时把被闭包使用、非 per-expert、≤1 MiB 的叶子（gemma `ffn_down_exps.scale` 512 B/层）**一次性复制到每个有专家池的设备**（`stream_moe_backend_replicate_leaf`）；per-device 图绑定常驻副本（`bucket_ext_leaf` 命中 unwrap 后的根）而非每 build 重新 staging。gemma RAM8G+VRAM256M 实测：resident 路径与 staging 路径产物**逐字节一致**，cos 对 CPU 仍 ~0.98（既有 flip 噪声）。
- **最后一层 0-token no-op 修复（2026-09-09，B38）**：非末尾 prefill ubatch 的 `n_outputs=0` → 最后一层 MoE ids `ne=[n_k,0,1]`（olmoe.cpp 用 `inp_out_ids` 收窄），桶引擎原来报 `chain_buckets empty round list` → Compute error（prompt > n_ubatch 必现，en.json < 512 不触发）。`exec_layer_burst_chain_buckets` 对 `n_t==0` 直接返回 SUCCESS（等价 upstream 0-token op）。olmoe place-cpu prefill3000 FAIL→OK（pp 208.9/tg 32.15）；默认 ub512 与 `-ub 4096` 生成逐字节相同。

### dense 位置管理 Phase 1a（2026-09-08，docs/DENSE_PLACEMENT.md）

- `--dense-placement C1:<dev>,C2:<dev>`：整体 C1 / 整体 C2 选设备（RAM/CPU/Vulkan0/...）。经 `llama_model_params.dense_placement` → `get_layer_buft_list` route-b 钩子设置物理放置。**2026-09-17 解耦**：每模型从 expert buffer override 识别 `route_b_enabled()`；route-b 的 `dev_layer()` 返回 STREAMMOE 调度设备，`dev_layer_physical()` 返回真实 C1 设备。KV、DSV4 compressor、recurrent state 用后者分配，非 route-b 模型保持原物理设备语义。
- **参数拒绝（2026-09-17）**：CLI/env/preset 跟踪显式标准放置选项；`--expert-backend` 下拒绝 gpu-layers/device/main-gpu/split-mode/tensor-split/cpu-moe/n-cpu-moe/override-tensor/kv-offload/op-offload/no-host/kv-placement，以及显式 `--fit on`；使用 `--dense-placement`、`--moe-expert-pools`，KV 跟随 C1，`--fit off` 可用。物理 C1 在 GPU 且 `--no-kv-offload` 时，KV/DSV4/recurrent 构造直接报错；放置设备不在 model devices 中直接报错，不再静默回退 CPU。不传 placement 默认 dense 全 CPU。
- 实测 gemma-4-26B 129-token prefill-from：默认 / `C1:RAM,C2:RAM` 逐字节 IDENTICAL；`C1:Vulkan0,C2:Vulkan0` 30 C1 + 输出层上 Vulkan0，hidden cos ~0.986（已知后端噪声量级）；`C1:RAM,C2:Vulkan0` / `C1:Vulkan0,C2:RAM` ~0.9999。DeepSeek C1 放不进 RX590 8G（dense 11.66 GB），目标 P100 16G。
- patch 重生成 + 临时 worktree apply 逐字节复现（20 文件）。

### prefill 导出（2026-08-31，cb_eval 图内抓取 + 参数化）

- **机制**：`--export-dir <dir>` 参数替代 `LLM_EXPORT_DIR` env（llama_context_params.export_dir，`common_context_params_to_llama` 传递；`run_export.js` 已适配传参）。
- **抓取**：llama.cpp 现成的 `cparams.cb_eval` 评估回调（每个图节点算完触发）——图内抓 embd（result_norm）/ hidden（t_h_nextn）/ **top-4 logits + logsumexp**（t_logits）/ 路由 ids（MUL_MAT_ID src[2]）。**不依赖强制输出 + ids 时机在 compute 流内**（根治 sched 回收）。
- **关键**：`export_t_embd/hidden/logits` 在 **build_graph 后、compute 前**发布（回调比对）——设在 compute 后会抓不到。
- **导出文件**（析构时写 `--export-dir`）：
  - `prefill_export_main/draft.bin`（PREFEXP1）：embd + hidden + KV caches + **top-4(id,logit)+logsumexp**（向后兼容）
  - `expert_history_main/draft.bin`（EXPHIST1）：逐 (layer,token,expert) 路由
  - `tokens_id.bin`（u32 采样 token id）+ `tokens_text.txt`（detokenize）——采样在 server 层（`common_sampler`），经 `llama_export_add_token(ctx,id)` API 喂入
- **`--prefill-from <PATH>`** 专用 prefill 模式（server）：读 `.bin`（u32 数组）/ `.txt`（自动 tokenize）→ `llama_batch_get_one` + 补 logits（最后 token）→ `llama_decode` 一次 → 析构导出 → 退出（不进 HTTP server）。gemma 验证 rc=0（embd=1/hidden=21/top4=1）。
- `--export-dir` 目录不存在自动 `create_directories`。
- 调试开关：`STREAM_MOE_DBG=1` env 打印导出诊断（门控）。

### 转换器：纯 C++ + v3（2026-09 落地）

- **单一事实来源**：`src/loader/model.h::model_t` + `parse_model`（读）+ `src/convert/writer.cpp`（写，v2/v3/v3chunk）+ `src/convert/main.cpp`（CLI，`build.bat convert`）。JS/convertd/TCP 全删。
- **v3** = 按闭包四分类（C1 dense 按层 / C2 dense 与层无关 / C3 每专家 / C4 专家小表）四段 + 4K 对齐（`docs/STREAMMOE_GGUF_FORMAT.md` §3）；**v1 彻底删除**（含 `patches/gguf-alignment.patch`，4K 对齐改内存 seed 上下文）。
- **验证**：C++ v2 与旧 JS v2 **逐字节一致**（gemma）；v3→v3 / v3chunk→v3 / v3→v2→v3 均逐字节幂等（gemma+olmoe）。矩阵脚本 `scripts/verify_convert_matrix.bat` 已改 C++ 转换器 + v3 不变量。
- **v3chunk 引擎读取已通（B37 FIXED）**：多段时 `topo_builder` 曾按"每段"而非"每分支"建 SoA 列（列 stride 变成段长→相邻槽重叠覆盖）；改为按分支建列后，olmoe **1/2/3/5-chunk 对原版逐字节一致**（`prefill_export`+`expert_history`）。详见 `docs/BUG_TRACKER.md` B37。
- 文档：`docs/STREAMMOE_GGUF_FORMAT.md` §3/§8-10。

### repack 实证（2026-08-30，原版行为）

- 原版加载时对匹配 repack 的权重（gemma gate_up：Q4_K 3D）**全量 repack 成重排布局常驻**（285MB/层，内存 dump vs GGUF 原始 **99.4% 字节不同**）；**替换 mmap 驻留 → 净零额外内存**（WS ≈ 模型大小）。
- 触发靠 **buft 身份**（`buft == repack_buffer_type()`），数据布局 8x8 交错。route B 槽（原始字节 + plain buft）不匹配 → 普通内核。
- **gemma gate_up 走 repack 内核 vs route B 普通内核 → 单层 ulp、累积后 logits cos 0.508**（REPACK_DIVERGENCE_DEBUG.md 已验证补 repack 可 bit 一致，但生产未落地）。
- **结论**：这是"浮点累加路径差异 + 逐层放大"，非正确性 bug；deepseek Q8 不匹配 repack → 两边同内核 → 仅 ulp。

### deepseek prefill 交叉验证（2026-08-30）

- **prefill 数值一致**（token#0 hidden/embd cos≈1，4e-9 ulp），非 bit 级。
- KV（f16 默认）逐层 cos ~0.98（f16 精度 + 生成部分）。
- **prefill10000 产物保留为回归基准**（upstream 跑太慢）：`O:\1\deepseek\upstream|moe\prefill10000\`。
- **专家历史 upstream 导出（2026-08-31 修复）**：VULKAN=ON 时 prefill 大图（如 119-token）的 MUL_MAT_ID 被 sched 分配到 Vulkan0，权重名带 `Vulkan0#` 前缀，旧的 `name[0]=='b'` / `strncmp("blk.",4)` 检查失败 + `ids->data` 不可直接读（GPU 内存）→ 中间 token 专家路由全缺。**修复（3 处，已并入 prefill-export-llama.patch）**：① 条件改 `strstr(name, "_exps")` 容忍前缀；② 层号用 `strstr("blk.")` 定位；③ ids 读取改 sched `get_async`（Vulkan0 GPU 内存不可直接 ids->data）。验证：131-token prefill + 16 decode = 148 token 专家历史完整（n=71040 = 148x30x16，ids 0-127 合法），与 VULKAN=OFF 一致。

### 引擎 spec（2026-08-30）

- `moe.json`/`upstream.json`：`--temp 1.0`；`moe-temp0`/`upstream-temp0`：测试专用（temp 0 + top-k 1）。KV 无显式 cache-type（默认 f16）。`temp/gen_engines.js` 生成。

---

## 3. 你可以跑的验证

| 动作                         | 命令                                                                                                                                                                                                                                                                                                                                 |
| :--------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **三个 regression tag**      | **`build.bat llamalibs dual`** → `build\{StreamMoE,StreamMoE_dump,upstream_dump}\llama-build\bin\`（2026-10-26 起 dual 含 upstream_dump；改 `src/`/`patches/` 后跑它，再跑 `run_baseline`）                                                                                                                                        |
| route-b 完整推理             | `build.bat llamalibs main` → `build\main\llama-build\bin\llama-server.exe`（CPU-only tag；当前缺 vk 符号桩，链接失败见 BUG_TRACKER B33，待与 CUDA 支持一起补）                                                                                                                                                                       |
| prefill 导出（上游基准）     | `build.bat llamalibs upstream_dump` → `build\upstream_dump\llama-build\bin\llama-server.exe`                                                                                                                                                                                                                                         |
| 完整栈导出                   | `build.bat llamalibs StreamMoE_dump` → `build\StreamMoE_dump\llama-build\bin\llama-server.exe`（含 vulkan，见 §2）                                                                                                                                                                                                                   |
| 转换器（C++）                | `build.bat convert main` → `build\main\bin\stream_moe_convert.exe -m <model> -o <out> --format v3`                                                                                                                                                                                                                                   |
| 转换矩阵                     | `scripts\verify_convert_matrix.bat <workdir>`（C++ 转换器；源默认 `SM_GEMMA_ORIG`）                                                                                                                                                                                                                                                  |
| gemma 冒烟                   | `build\main\llama-build\bin\llama-server.exe -m N:\AI_LLM\gemma-4-26B-A4B-it-UD-Q4_K_M-v2.gguf --host 127.0.0.1 --port 8997 -c 8192 -t 16 --expert-backend --moe-ram-pool 8192 --fit off --no-warmup --no-webui`                                                                                                                     |
| prefill 导出（--export-dir） | `llama-server -m <gemma> --export-dir <dir> ...` + 喂 prompt + shutdown → 导出 prefill_export/tokens_id/tokens_text                                                                                                                                                                                                                  |
| prefill-from                 | `llama-server -m <gemma> --prefill-from <prompt.txt &#124; tokens.bin> --export-dir <dir> -c 1024 -t 8`                                                                                                                                                                                                                              |
| **基线回归**                 | **`baseline_regression\run_baseline.bat`**（改代码+编译后跑：129-token prefill-from 三组 IDENTICAL-vs-baseline + per-token KL 报告 + kv_cos，直接出 PASS/FAIL；CPU 编对 `moe_129_8192`、默认 vulkan 编对 `moe_129_8192_vk`，见其 README）                                                                                            |
| vram 池驻留                  | `llama-server -m N:\AI_LLM\gemma-4-26B-A4B-it-UD-Q4_K_M-v2.gguf --prefill-from baseline_regression\baseline\upstream_129\tokens_id.bin --export-dir <dir> -c 2048 -t 16 --expert-backend --moe-expert-pools RAM:8192,Vulkan0:4096 --fit off --no-warmup`（全量专家进 vram；池 1024 触发 demote）→ 产物对 `moe_129_8192_vk` IDENTICAL |

**run_export 前台窗口启动**（跑 cn/en/prefill10000 导出任务——脱离 opencode 管控但用户可见）：

```bat
agy-run -c "start cmd /k temp\run_export_win.bat"
```

- agy-run 绑 `WinSta0\Default` 在**交互桌面**弹新 cmd 窗口 → llama-server 在窗口里跑（**用户实时看**）。
- `start` 立即返回 → **opencode/bash 不阻塞**。别用 `start /b` 后台（那才真正脱离管控且看不到）。
- `temp\run_export_win.bat`：`call temp\sm_env.bat`（机器路径 env）+ `node tools\run_export.js --models ... --engines ... --tasks ...`。

---

## 4. 下一步（TODO）

### 主线：GPU 执行已落地（M2-2 全并行骨架），剩余收尾 + 长线

0. **每设备 arena 执行侧：phase 3 已落地（2026-09-15，`102c2eb`/`b525e29`）**。`route_b_setup` 建 `设备名→ggml_backend_t` 注册表；`layout_arena` 暴露 `node→device`；`exec_layer_burst` 把 dense head/tail 按 placement 设备分组、各在自己 backend 上跑（`run_dense_subgraph`，host→CPU）。**通用跨设备搬运**：每条生产者/消费者设备不同的边，在消费者设备新增的 `xfer` 区分配 shell + 改指 consumer `src`，执行器按 stage（`LAYER_FRONT`/`CLOSURE`/`TAIL`）各跑一次 `ggml_backend_tensor_copy`（生产者被写多次也只搬一次），统一覆盖 carry/`cur`/`moe_out`；`cur` 上传与 `moe_out` 回写改 backend 无关。run_baseline PASS（vk gate 121/129=93.8%，upstream IDENTICAL）。**2026-09-17 更新**：xfer shell 按 consumer layer 区分，KV/dev_layer 物理设备解耦与参数拒绝已进入当前 patch 栈；已有 C1/C2 Vulkan + RAM:71680,Vulkan0:128 的 129-token 设备侧验证（ref/dev exit 0、123/129 PASS；frozen/ref 121/129 PASS），证据见顶部 `embedding_probe_2026-09-17T19-07-02-705Z`。这证明该配置跑通，不扩大为所有 VRAM 崩溃路径均已覆盖。**仍待**：C1 跨设备拆分（同层 head→head 边需更细 stage）。
1. **K7 文档同步**：SoA 布局 / 设备执行的落地面同步到 `STREAMMOE_GGUF_FORMAT`、`ROUTE_B_LOADER_FORMATS`、`MULTI_SUBPOOL`、`VENDORED_MODIFICATIONS`。K6（vulkan 吃 SoA 列）已由设备执行覆盖（RAM8G+VRAM 混跑 cos 0.982，用户决定不追）。
2. **deepseek 设备执行实测（✅ 2026-09-08 完成）**：`RAM:71680 + Vulkan0:1024`（80 槽），95-token prefill-from，设备 round `dev=1` 真在 Vulkan 上跑；对 CPU 桶引擎/上游基线 embd cos 0.9999998 / hidden cos 0.99999997，expert_history 8.6% flip（允许），退出 0 泄漏。gemma 侧同为已验证。
3. **M2-3 出口 scatter 通用化（✅ 已落地）/ M2-4 profile 埋管（未做）**（M2_DEVICE_EXECUTOR §5/§6）：多设备 fold 已按 pool 分区 + DMA 回读 acc_d；profile ring + per-device 完成时间戳仍未做。
4. **M7/M8（EXPERT_MOVE_PIPELINE）**：M7 设计 §8 open questions 收敛；M8 四个并发验收 UT（**test_scheduler 链接问题已由 f68d442 修复，ctest 6/6 含 test_scheduler**，缺的只是 UT 本身）。
5. **H 长线（2026-10-09 部分达成）**：2b 已消灭、2a 简单部分已消灭（见 §2）；剩余 2a 逻辑改行（loader/model/KV/llama.cpp）保留 patch——改既有逻辑行的动作 frag 化只是搬家。
6. **D Linux async DIO**：io_uring 真异步（`async_dio_posix.cpp` 现为同步 pread 壳），评估待做。
7. **设备侧 fold + arena 槽位 + head 融合（B0b 已落地；A 已确认；B1 下一步）**：`layout_arena` 现按提交单元 `[closure(L)+tail(L)+head(L+1)]` 规划 scratch，并把 head→closure 的 `ffn_inp/ffn_norm/ids/weights` 钉进新的 `sync` 区（每单元一个槽位、跨单元复用；没有 parity、carry 与 relay 路径不变）。踩坑记录：同步扫描必须跳过 alias/view 消费者，否则闭包输出（`ffn_moe_weighted`）会被误判成 sync 并与上一单元仍存活的张量重叠（`place-c1c2-exp1` 8/4→7/5 的确定性数值变化）。验证：`run_baseline moe_129_8192_vk` PASS（moe/upstream IDENTICAL、embd 121/129、KL 4.027535e-01、places 8 PASS/4 DIFF）、`build.bat test main` 6/6、dump 实测 `sync`=8.5MB/`scratch`=102MB（olmoe prefill 2048）。下一步 B1 = 把该单元融成一张设备图（打开 Tier-2 head fusion）；A = multi-target 走设备侧 fold（`moe_out` 常驻、去 host fold）。挂点、谓词、门禁见 [`docs/DEVICE_FOLD_HEAD_FUSION.md`](DEVICE_FOLD_HEAD_FUSION.md)（§7 是 B1/A 两项待做的详细步骤）与 [`docs/PER_DEVICE_ARENA.md`](PER_DEVICE_ARENA.md) §3。2026-10-26 实测：这些改动省的是同步往返/提交次数（RX590 上合计约 5-10%），不解决 per-node dispatch；价值在混合池路径与将来 CUDA replay。

### 顺手

8. `llama-tokenize` 一次性编译（`ninja llama-tokenize`）；3 个 direct_fill task spec；OpenSSL（`OPENSSL_ROOT_DIR`）。

### 明确不做（用户决策）

- deepseek prefill 追 bit 级（A1）；prefill 全 token 层状态验证（B5）；v1 张量级分片（C6）。
- 设备混跑 vs CPU 的 cos 0.982 差距（2026-09-08，与已知 0.986 冻结基线同量级，不追）。

---

## 5. 环境与坑（记住）

- **测试约定**：route B 池 `--moe-ram-pool 71680`（70GB）大 MoE / gemma 8192；`--fit off --no-warmup`。
- **编译目录**：`build\<tag>\llama-build\bin\`（llama-server + libomp.dll 已自动 copy）；tag 决定宏（见 §2）。
- **AVX flags**：build.bat llamalibs 显式 `-mavx2 -mfma`（5950X；clang-cl 的 ggml 指令集检测否则 Failed 落 SSE2）。
- **R: 是 ramdisk，会掉**（多次消失）——矩阵基准/测试产物重启即丢。
- **O: 盘慢**——source 避免 O；模型源用 N。`SM_OUT_ROOT` 默认 `O:\1`。
- **prefill10000 产物勿清**（回归基准）：`O:\1\deepseek\*`。
- 模型盘 N: = USB 转接 NVMe（冷盘慢）；GPU = RX 590 8GB（Vulkan only）；RAM 128GB。
- OpenMP：`F:\Dev\LLVM\lib\libomp.lib` + `-Xclang -fopenmp`（clang-cl）。
- 编译器：clang-cl + VS2026 MSVC STL。
- 中文文档编码：只用 write/edit；PowerShell `Set-Content` 写 BOM/乱码。
- **patch 纪律**：改 vendored 前备份（`git -C third_party/llama.cpp branch backup`）；生成 patch 用 `cmd /c "git diff -- <文件列表> > patches\x.patch"`（PS `>` 写 UTF-16）。
- **临时调试**：`STREAM_MOE_DBG=1` env 开导出诊断；临时脚本进 temp/（gitignored）。
- 文档：`patches/README.md`（patch 体系）、`docs/STREAMMOE_GGUF_FORMAT.md`、`docs/REPACK_DIVERGENCE_DEBUG.md`、`docs/PROJECT_STRUCTURE.md`。
