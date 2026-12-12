# StreamMoE 项目结构与产物布局 (PROJECT_STRUCTURE.md)

> 本文件定义仓库目录规范、编译产物子路径模式、测试/结果归档约定。所有新文件必须遵循。

---

## 1. 顶层目录

```text
StreamMoE/
├── README.md / README.zh-CN.md   双语入口（唯一保留在根的中文/英文文档对）
├── build.bat                     构建入口（Windows）
├── Makefile                      构建入口（Linux）
├── docs/                         设计文档（全部 md 集中于此，见 §2）
├── scripts/                      运行脚本（.bat，见 §3）
├── benchmark/
│   ├── prompts/                  测试 prompt 数据集（.jsonl）
│   └── results/                  测试结果归档（见 §4）
├── patches/                      一次性诊断/实验补丁（见 §5）
├── src/                          源码（见 §6）
├── tests/                        UT 单元测试（见 §7）
├── tools/                        Node/脚本工具（bench_agent.js 等）
├── third_party/                  vendored 依赖（llama.cpp 子模块）
└── build/                        编译产物（gitignored，见 §8）
```

## 2. docs/（设计文档集中）

| 文件                                                         | 内容                                                                                                                                     |
| :----------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------- |
| `Backend.md`                                                 | DeepSeek4 自定义 backend / expert pool 调度设计（用户原始架构文档）                                                                      |
| `LLAMA_MOE_NO_MMAP_RESEARCH.md`                              | MoE 去 mmap 可行性研究 + route B 实现要点（含 pin 生命周期 §4.8、shexp §4.9）                                                            |
| `BUG_TRACKER.md`                                             | bug 追踪清单（P0/P1/P2/P3 + INC 事故记录 + 修复批次）                                                                                    |
| `TEST_FLOW.md`                                               | 测试流程规范（单 prompt 优先 → .bat 整轮 → 用户手动盯内存）                                                                              |
| `PROJECT_STRUCTURE.md`                                       | 本文件                                                                                                                                   |
| `MULTI_MODEL_POOL.md` / `MULTI_SUBPOOL.md`                   | 多模型池 / 按专家种类分子池设计                                                                                                          |
| `UPSTREAM_TOOLS_MIGRATION.md`                                | 迁移到原版 llama-cli/llama-server 的重构计划（route B 插件注入）                                                                         |
| `VENDORED_MODIFICATIONS.md`                                  | 对 vendored llama.cpp 的改动汇总（route-b-inject patch）                                                                                 |
| `PREFILL_CROSS_VALIDATION.md` / `EXPERT_TRACE_SIMULATION.md` | prefill/专家历史交叉验证与命中率模拟                                                                                                     |
| `SAMPLING.md` / `SAMPLING.zh-CN.md`                          | 采样参数推荐                                                                                                                             |
| `REVIEW_2026_08_28.md` / `DEBUG_DELEGATION.md`               | 代码审查对照 / delegate 排查记录                                                                                                         |
| `REPACK_DIVERGENCE_DEBUG.md` / `.zh-CN.md`                   | repack vs 普通内核路径差异的 bit 级排查                                                                                                  |
| `TODO.md` / `LLAMA_EXE_ROADMAP.md`                           | 待办 / 可执行程序路线图                                                                                                                  |
| `DENSE_PLACEMENT.md` / `.zh-CN.md`                           | dense 位置管理（C1/C2 驻留、`--dense-placement` 参数、计算/搬迁 lag 判据、静态 vs 动态迁移）                                             |
| `PER_DEVICE_ARENA.md` / `.zh-CN.md`                          | 每设备 arena 规划（carry cross-1/cross-N 拆分与双缓冲、per-device compact、C1/C2 跟随 placement、复用区间打包）                          |
| `DEVICE_FOLD_HEAD_FUSION.md` / `.zh-CN.md`                   | 设备侧 fold（multi-target 去 host fold）+ 每层单图融合（scratch parity + head fusion）的设计与正确性门禁                                   |
| `ROUTE_B_LAYER_OWNERSHIP.md` / `.zh-CN.md`                   | route B 整层拥有（整层执行、设备本地 buffer、C1 动态搬运、ids join 静态前缀/动态后缀、里程碑 L1-L5）                                     |
| `GRAPH_PARTITION.md` / `.zh-CN.md`                           | 整图分区（`STREAM_MOE_TMP_GRAPH_DUMP` 全图 dump、C1/gating/专家闭包/C2 四区域、接缝 external leaves、buft 标记、同设备接缝与 C1 闭包化） |
| `DECODE_SCRATCH_SLOT_DMA.md` / `.zh-CN.md`                   | Decode 阶段主池尾部 Scratch SoA 槽抢先 DMA（三重上限、`ggml_backend_tensor_set_async`、`scratch_busy` 并发保护与画像防污染） |
| `BENCHMARK.md` / `.zh-CN.md`                                 | 布局吞吐基准（`tools/run_bench.js`：cold/steady、jsonl 多轮、原版对比、结果结构）                                                        |
| `CLI_PARAMETERS.md` / `.zh-CN.md`                            | 统一 CLI 参数规范（`--dense-placement`、`--expert-pools`、`--ple-cache`、草稿模型参数及上游 `--cache-ram` 说明）                         |
| `QWEN4_35B_A3B_BENCHMARK.md`                                 | Qwen4-35B-A3B 实测基准报告（128K/256K/1M、双槽并发、`KV:RAM` 与 Phase 1–4 优化对比）                                                     |
| `CACHE_AND_VRAM_OPTIMIZATION_PLAN.md`                        | Phase 1–4 缓存、Route-B 与调度优化计划及闭环实测记录                                                                                   |

**约定**：所有文档 UTF-8；编辑只用 write/edit 工具，**严禁 PowerShell Set-Content 追加中文**（会破坏编码）。

## 3. scripts/（运行脚本）

| 文件                        | 用途                                                                                                                           |
| :-------------------------- | :----------------------------------------------------------------------------------------------------------------------------- |
| `start_server.bat`          | 启动 API server（`--temp 1.0 --top-p 0.95 -n 384000 -c 1048576`，见 docs/SAMPLING.md），`--prompt-log temp\server_prompts.log` |
| `run_long_horizon_test.bat` | 整轮 long-horizon 基准（en/zh），用户手动运行、盯内存                                                                          |
| `run_prefill_verify.bat`    | 批量 Prefill/专家历史验证（std → moe 连续跑 jsonl → verify_prefill → simulate_cache）                                          |
| `verify_prefill.bat`        | 单 prompt 快速 Prefill 交叉验证（std vs moe 导出 + verify_prefill）                                                            |

其余 mock 时代 runner（run_benchmark_experiments / run_chinese_benchmark / run_pure_lru_benchmark）已删除——统一收敛为 `run_long_horizon_test.bat [en|zh] [build-tag]`。

## 4. benchmark/（prompts 与 results 分离）

- `benchmark/prompts/*.jsonl`：输入数据集（`long_horizon_prompts.jsonl` / `_zh.jsonl`）。
- `benchmark/results/`：**整个目录已 gitignore**（本机运行产物，不入库）。含：
  - `run_long_horizon_test.bat` 的 `conversation_real_<tag>.txt` / `profile_real_<tag>.jsonl`
  - `run_bench.js` 的 `bench_<ts>.jsonl` / `SM_BENCH_OUT` 指定的文件
- 过期的 mock 时代结果已删除（BENCHMARK_REPORT*.md / conversation_* / profile_70G_ram* 等）。
- 布局基准用法与结果结构见 `docs/BENCHMARK.md`。

## 5. patches/（一次性补丁）

- `README.md`：补丁用法总览。
- `memwatch-ggml.patch` / `memwatch-build.patch`：内存哨兵（详见 patches/README.md）。
- **规则**：补丁不入主线；临时应用 → `build.bat llamalibs <tag>` → 用后 `git apply -R` 还原。不再用分支承载。

## 6. src/（源码，route A 重组后）

```text
src/
├── common/                types.h（对齐/内存发现）、logger.h、crash.cpp
├── backend/               route B：moe_backend（buft/backend 注册）、minigraph_exec（MUL_MAT_ID 委托）、scheduler（槽控制面/DIO/EST1）
├── convert/               C++ 转换器：writer.cpp（model_t → v2/v3/v3chunk GGUF）、main.cpp（CLI）
├── io/                    async_dio（Win IOCP 真异步）、staging_reader（扇区对齐读计划）
├── loader/                model.h/model_builder（统一 model_t 解析，读写共用）、layout_math.h（分类/切分/对齐）、moe_loader（GGUF 拓扑 + 专家 read plan）
├── pool/                  expert_stats（EST1 热度）
├── profile/               profiler（RDTSCP + JSONL）
└── server/                route_b_inject（route B 接线：tensor_buft_overrides + backend 注册）
```

已删除 mock/废弃模块：`src/scheduler/`、`src/kv/`、`src/tokenizer/`、`engine/subgraph_executor`、`engine/speculative_engine`、`engine/state_machine`、`pool/expert_pool`。

已删除自研主项目（M4，2026-08-31，迁移到 vendored llama-cli/llama-server）：`src/main.cpp`、`src/server_main.cpp`、`src/engine/llama_engine.*`、`src/server/http_server.*`、`patches/prefill-export-streammoe.patch`。推理/导出全走 vendored `llama-server`/`llama-cli`（route B 插件经 `server/route_b_inject.*` 注入）。

## 7. tests/（UT）

- `test_async_dio_engine.cpp` / `test_moe_loader.cpp` / `test_profiler.cpp` / `test_scheduler.cpp` / `test_slot.cpp` /
  `test_mix_plan.cpp` / `test_scatter_plan.cpp`（启用 CUDA 时含 `test_device_cuda.cpp`）。
- 已删除 mock 时代模块的 UT（pool/scheduler/state_machine/tokenizer/kv）。
- 运行：`build.bat test <tag>`（运行 `scripts/check_tensor_data.js` + CMake/ctest，产物在 `build\<tag>\bin\`，**7/7 通过**，启用 CUDA 时 **8/8**）。

## 8. build/（产物，多版本共存）

**子路径模式**：`build\<tag>\`，`<tag>` 描述构建风味/版本，通过 `build.bat llamalibs <tag>` 构建：

| tag | 含义 |
| :--- | :--- |
| `StreamMoE`（`main` 别名至此） | 旗舰动态多 DLL 对话/服务构建（`route_b` + Vulkan + CUDA DLLs） |
| `StreamMoE_dump` | 动态多 DLL 导出/测试构建（`route_b,prefill_export`） |
| `upstream_dump` | 静态纯上游对照构建（`prefill_export`，无 Route B） |
| `StreamMoE_cuda` | 静态双后端（Vulkan + CUDA）构建 |
| `dual` | 回归三件套原子编译（`StreamMoE` + `StreamMoE_dump` + `upstream_dump`） |
| `memwatch` / `asan` / 自定义 | 内存哨兵 / ASan / 实验标记 |

每个 `build\<tag>\` 固定含：

```text
build\<tag>\
├── bin\            可执行文件 + libomp.dll
├── cmake\          构建中间产物（CMake/Ninja，含 ctest）
├── llama-build\    vendored libllama 的 CMake 构建目录（.lib 等）
└── server_<tag>.log  （runner 落 server 日志于此）
```

- 用 `build.bat llamalibs <tag>` 构建（缺 tag 默认 `main` -> `StreamMoE`）；`build.bat convert <tag>` 构建 `stream_moe_convert.exe`。
- 不同 tag 互不干扰，可共存；`build.bat clean` 一次性清空整个 build/。
- `build/` 已被 .gitignore 排除，永不入库。

## 9. 变更纪律

1. 每个逻辑变更独立 commit + push，消息用 conventional style。
2. 文档改动进 main；补丁进 patches/（不入 main 逻辑）。
3. 临时文件/产物进 `build\<tag>\` 或系统 %TEMP%，严禁散落根目录。
4. 删除文件用 `git rm`（保留历史），不要直接 `Remove-Item` 后失联。

### vendored 改动的 "commit" 语义（约定）

> 改动涉及 `third_party/llama.cpp`（子仓库）时，说"commit"的实际动作是 **父仓库提交 patch 文件**；
> 子仓库本身**永不 commit**（改动只留工作区，靠 patch 记录，升级/换机时 apply 恢复）。

当只应用 route-b patch（或任何 vendored 改动）时，commit 的标准流程：

1. **更新 patch**（cmd 重定向，PS `>` 会写 UTF-16 导致 `git apply` 失败）：

   ```bat
   rem 各 patch 各管各的文件，用文件列表限定，绝不 `git diff >` 全量抄（会把其他 patch 混进来）
   cmd /c "git -C third_party/llama.cpp diff -- <文件列表> > patches\<patch名>.patch"
   ```

2. **验证可还原**：`git -C third_party/llama.cpp apply --check -R patches\<patch名>.patch`
3. **提交**：`git add patches/<patch名>.patch` + `git commit` + `git push`（父仓库）

例子：

- 只应用 route-b：commit = 更新 `route-b-inject.patch`（含 `[TMR]` 计时行）+ commit 该文件。
- route-b + prefill 同时应用：两个 patch 各自更新 + 各自 commit（叠加纪律见 `patches/README.md`）。

## 10. 临时代码规范（已修复 bug 的打桩/诊断代码）

- **优先：独立文件夹 + 独立 .cpp**——短期诊断代码放 `diagnostics/` 下自成一文件（如 `trace_dump.cpp`），单独编译、不进入主构建、不污染 `src/`。该文件夹的代码可直接进 git 跟踪。
- **次选：宏包裹**——只有**必须写进主体代码文件**的（如 llama_engine 里 1 行 cb_eval 钩子），才用 `STREAM_MOE_TEMP` 宏包裹（`#ifdef STREAM_MOE_TEMP`），默认编译不带该宏。
- **长期有意义的诊断** → 做成 `patches/` 里的独立 patch（如 memwatch），不入主线。
- 已修复 bug 的验证代码用完即删（`git rm`）。
- 命名：`STREAM_MOE_TEMP` 为总开关；细化用 `STREAM_MOE_TEMP_<NAME>` 子宏，受总开关约束。
- 诊断编译：`diagnostics/README.md` 说明各自的构建命令。

### debug 构建分离纪律（2026-08-31）

- **debug 永不覆盖正式 binary**：debug 编译到独立路径 `build\<tag>_debug`（如 `upstream_dump_debug`），spec 用 `_debug` 后缀（`upstream-temp0_debug.json` → `bin=upstream_dump_debug`）。
- **debug 代码永不进正式源码/patch**：临时调试打印做成独立 debug patch（`temp/debug-*.patch`，gitignored）——apply → 编译 debug → 用后 `apply -R` 还原，工作区永远回正式态。
- **三层隔离**：源码 = 正式态（patch apply 后可重放）、patch = 正式功能差异、binary = tag 隔离（正式 vs `_debug`）。
- **可复现**：正式 binary 必须能由"干净 patch 序列 + 编译"精确复现；对比实验固定 binary 只变输入（否则无法归因）。

### 最新功能构建：latest vs dbg（2026-09-14）

配套 `AGENTS.md` 第 15 条（**新功能遇 bug 严禁回滚，只前进不后退**）。尚未转正的
in-progress 功能可在 `STREAM_MOE_LATEST` 下**默认开**，不再默认 gate off。

> 注：`STREAM_MOE_LATEST` 目前尚无源码引用（仅 `build.bat` 传入）。已转正的
> compact 区间打包在所有构建**默认开**（`STREAM_MOE_TMP_COMPACT_PACK=0` 才关，见
> `docs/PER_DEVICE_ARENA.md` §7），因此不再适合作为该宏的示例。

| tag                  | 宏                                      | 新功能       | dbg dump/print | 用途                                 |
| :------------------- | :-------------------------------------- | :----------- | :------------- | :----------------------------------- |
| `StreamMoE_dump`     | 无                                      | 关（opt-in） | 无             | 稳定生产（`run_baseline` 必须绿）    |
| `StreamMoE_latest`   | `STREAM_MOE_LATEST`                     | **默认开**   | 无             | 体验/复现 bug 态（干净、无日志噪音） |
| `StreamMoE_dump_dbg` | `STREAM_MOE_LATEST` + `STREAM_MOE_TEMP` | **默认开**   | 有             | 体验 bug 态 + 诊断 dump/print        |

- `latest` 与 `dbg` 是同一个"最新功能"构建，**唯一区别**是 `dbg` 带 `STREAM_MOE_TEMP`
  诊断代码（`[stage]`/`[cpack]`/`[one]` 等）。
- 两者都用 RelWithDebInfo（`/O2 /Ob1 /Zi`，数值 ≈ Release）。
- 诊断代码永远 `#ifdef STREAM_MOE_TEMP` 门控，只有 `dbg` 编进去；`latest` 编出的
  binary 不含任何 dump/print。
