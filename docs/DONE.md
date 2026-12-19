# StreamMoE 已完成任务归档 (DONE.md)

> 本文档按阶段归档从 `docs/TODO.md` 移出的已完成任务（常规对话无需加载，仅在回溯历史里程碑时查阅）。
> 归档整理日期：2026-12-18。

## 阶段 1：长程测试基建与 KV Cache 持久化

- [x] **1.1 逻辑最大上下文 1,048,576 tokens**
  - `-c 1048576` 由 libllama 按需分配 KV（deepseek4 MLA latent，非静态 1M 浪费）；启动打印实际 KV Cache 内存。
- [x] **1.2 KV Cache 与 Prompt 历史**
  - 原 `kv_cache_manager` / SMKV 快照模块已删；KV 由 libllama 管理 + 跨轮前缀复用（server 多轮连续对话累计上下文）。
- [x] **1.3 10 轮长程递进式测试脚本与数据集（`benchmark/prompts/long_horizon_prompts*.jsonl`）**
  - 已落地 `scripts/run_long_horizon_test.bat [en|zh]`（server 连续对话 + `tools/bench_agent.js`）。

## 阶段 2：高精度零开销 Profiler 埋点与日志记录

- [x] **2.1 热路径纳秒埋点（`__rdtscp`）** — `src/profile/profiler.cpp` 活跃使用。
- [x] **2.2 定长模板零拷贝 JSONL 序列化** — `--profile-log` 每次 request/response 各写一条；字段：`turn_id`、`tps`、`hits`、`speculative_hist`（预留）、`timings_ns`。

## 阶段 3：缓存淘汰策略可选化

- [x] **3.1 LRU / LFU / EST1 可选** — `src/pool/expert_stats.cpp`（EST1 归一化已修）+ route B `src/backend/scheduler.cpp` 自适应驱逐策略。
- [x] **3.2 冷启动测试** — 策略模拟器 `tools/simulate_cache.js`（LRU/LFU/EST1/OPT × 池大小曲线）已落地（见 `docs/EXPERT_TRACE_SIMULATION.md`）。

## 阶段 4：已完成基准测试项

- [x] **4.2 KV Cache 存放介质实测 (RAM vs VRAM under 4k / 32k / 256k / 1M Context)**
  - `--dense-placement C1:CUDA0,C2:CUDA0,KV:RAM` 已在 Qwen4-35B-A3B（8K/32K/64K/256K/1M）、Gemma-4、DeepSeek-V4-Flash、OLMoE 全模型验证通过（见 `docs/QWEN4_35B_A3B_BENCHMARK.md` §6–§9）。
- [x] **4.4 投机推理步长与接受率实测（B11）**
  - 已完成 R3/R4/R5 多组合实测（原生 CPU / `C1:CUDA0` / `Vulkan0` / 有限 `RAM:4096` 池），接受率 43.6%–80.0%，默认原生 CPU / `C1:CUDA0` 达 2.71–2.77 tok/s。
- [x] **4.5 4KB 扇区对齐零拷贝与多盘分片（v2 / v3 / `v3chunk` RAID0）**
  - `stream_moe_convert` v2/v3/v3chunk 已落地并在 OLMoE/Gemma/DeepSeek 上验证数值逐字一致；DeepSeek 已切换至 `D:`+`N:` 双盘软 RAID0（`4851972`）。

## 阶段 5：route B 完善与启动体验

- [x] **彻底杜绝 mmap 的边界确认**：DeepSeek-V4-Flash 整模型约 162 GB（含 137–148 GB 专家权重）；其中 dense C1+C2 仅 ~11.66 GiB，可常驻 RAM/VRAM，专家权重已 100% 走 DIO 池。明确设计边界："去 mmap"= 专家权重（及 `--ple-cache`）走 DIO 池，dense 权重保持 llama.cpp mmap + OS 页缓存。
- [x] **后台 `.est` 热度预热（默认开启，`--no-moe-warmup` 关闭）**：已落地（`fd2e43a`、`8253084`）。dense 加载完成后由 `stmoe_routeb_lctx_reserve.frag` 触发，按 `.est` 热度只填充空闲槽、遇真实推理立刻暂停（1s 冷却）、首次填满后永久退出且零污染运行时 prefetch/miss 统计。
- [x] **deepseek 快速启动优化**：双盘 `v3chunk` RAID0（`D:`+`N:`）+ `dense_dio` 隔离 + 延后后台预热已落地；满配 `RAM:71680`（5,621 槽）+ `dspark` + `-c 49152` 实测 `/health` 就绪 **27.93 s**，就绪后 5 s 内（总计 **32.96 s**）70 GB 专家池 100% 热满。

## 阶段 6：用户体验与上游适配

- [x] **草稿推理（B11）**：`llama-server --model-draft N:\AI_LLM\DeepSeek-V4-Flash-0731\dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf` 已跑通并统一 CLI（`--draft-expert-pools` / `--draft-dense-placement`），修复 draft `n_ubatch`/池门控/`fc_out` F32/跨设备权重重锚定（`cc57d27`、`dbb5a65`），产出 3 套推荐 spec（2.71–2.77 tok/s）。
- [x] **GPU 加速**：`GGML_VULKAN=ON` / `GGML_CUDA=ON` 构建已就绪；per-device 整链设备执行已落地（2026-09-08，`docs/M2_DEVICE_EXECUTOR.md` §7.9）——VRAM 专家 round 在 GPU 上算（mm→weightless→fold→acc_d），只回读 acc_d；`--expert-pools RAM:N,Vulkan0:M` / `CUDA0:M`。
- [x] **自造 4K 对齐 GGUF（`stream_moe_convert`）**：v2 块内分支 4K 对齐变体（`stream_moe.branch_align=1`，`docs/STREAMMOE_GGUF_FORMAT.md` §2.6）+ SoA 列 DIO 直写。
- [x] **数值等价回归**：gemma/deepseek baseline_regression（纯 RAM IDENTICAL；设备混跑 cos gate）。
- [x] **导出功能重新适配上游**：prefill/KV/expert_history 导出走 vendored server（`--export-dir` / `--prefill-from`）。
- [x] **M4 收尾**：删自研 `src/main.cpp`/`server_main.cpp`/`server/http_server.*`/`engine/llama_engine.*`（被上游替代）。
- [x] **`--moe-preload`**（2026-12-18，`6793749`）：同步启动预热参数已落地（阻塞等待 `.est` RAM + VRAM 专家池热满再就绪，日常默认保持后台异步）；`--moe-eviction` 已废弃删除。

## 阶段 7：dense 位置管理

- [x] **7.1 dense 层 offload 位置管理（Phase 1a，2026-09-08）**：`--dense-placement C1:<dev>,C2:<dev>[,KV:<dev>]`（`cf19e5c`、`080f69a`），默认全 CPU；`-ngl` 在 `--expert-backend` 下被拒绝；KV/DSV4/recurrent 跟随物理 C1（或 `KV:<dev>`）。详见 `docs/DENSE_PLACEMENT.md`。
- [x] **7.2 默认 offload 语义澄清**：`-ngl` 在 `--expert-backend` 下已显式拒绝（warn + exit），dense 放置只经 `--dense-placement`；`--no-kv-offload` 与 GPU 物理 C1 冲突时报错。
- [x] **7.3 C2 细拆（`token_embd` 放 RAM、`output.weight` 留 VRAM，2026-12-18，`4ba2c97`）**：`--dense-placement` / `--draft-dense-placement` 支持 `EMBD:<dev>` 与 `HEAD:<dev>` 独立覆写；DeepSeek-V4-Flash 净省 `1,010.00 MiB` VRAM、Qwen4 净省 `272.82 MiB`、OLMoE（CUDA0 & Vulkan0）净省 `55.27 MiB`、Gemma 4（tied）逐字一致。

## 阶段 8：跨模型性能排查与后端完善

- [x] **8.1 Gemma 4 26B-A4B Decoding 性能排查（2026-12-18，`951eb96`）**：已结案，无软件瓶颈。首轮 `22.1–26.6 t/s` 根因为冷启动 SSD Miss（Turn 1 `31.0%` DIO 阻塞）；热态 Turn 3 裸跑 `47.7 t/s`（`82.4%` kernel / `87.4%` GPU active / `12.6%` idle）；开启 `--moe-preload` 后首轮即 `42.7 t/s`、`demand_ssd_misses=0`。同步评估“Pre-pin 下一层 + GPU 路由 IDs 映射算子消同步点”，混合卸载下受 $p^k$ 与 Pascal 缺少 CUDA Graph 条件节点限制，暂不立项。
