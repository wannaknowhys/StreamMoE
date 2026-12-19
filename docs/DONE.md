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

### 后续补充完成项 (2026-12-18)

- [x] **短程测试统一 `-c 8192`（OLMoE 保留原生 `4096` 钳位）**
  - 统一 `tools/run_export.js` 默认回退值、`tools/run_specs/tasks/{cn,en,hi,prefill3000}.json`、`tools/run_specs/debug_long.js`、`scripts/verify_prefill.bat` 及 `docs/SMOKE_TESTING.md` 至 `-c 8192`；`tools/smoke_cli.js` 补齐显式 `-c`（OLMoE 自动 `4096`，其余 `8192`）。OLMoE GGUF 实测 `olmoe.context_length = 4096`，由 `olmoe.json` 的 `modelCtx: 4096` 自动钳位，并通过 `node tools/smoke_cli.js` 冒烟验证（5.79s PASS）。
- [x] **4.3 异步 Direct I/O 队列深度与并发吞吐 (NVMe QD Sweep)**
  - 使用 `async_dio_engine`（Win32 IOCP `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`）在 `D:`（WD Black SN750 1TB）与 `N:`（Fanxiang S500PRO 1TB）实测 1 / 4 / 16 MiB 随机读 × QD = 1, 4, 8, 16, 32, 64：
    - `D:`（满速 ~3.48 GB/s）：1 MiB 在 QD=4 达 3.30 GB/s（95%）、QD=8 达 3.42 GB/s；4 MiB / 16 MiB 在 QD=4 即打满 3.47 GB/s；QD=64 带宽零增长但 4 MiB P99 延迟从 6.13 ms 恶化至 124.49 ms（20×）。
    - `N:`（满速 ~1.81 GB/s）：1 MiB 在 QD=8~16 饱和（1.74–1.81 GB/s）；4 MiB / 16 MiB 在 QD=4~8 即饱和（1.75–1.81 GB/s）；QD=64 4 MiB P99 延迟恶化至 213.11 ms。
  - **代码并发限制核查结论**：`async_dio_engine_win` 底层无硬上限（`max_in_flight_` 未使用）；调度器通过 `max_in_flight_`（64–512）、预取 BBR `ssd_pf_cap_`（初值 8、上限 48）及预热 `wave_cap`（4–12）分层控流，与实测 QD=4~8 带宽拐点完全吻合，无需调高并发上限。
- [x] **C1 按层区间放置（Phase 1b，`L<a>[-<b>]:<dev>`）**（Phase 2 动态 C1 迁移确认不具性价比，不再排期）
  - 在 `src/server/route_b_inject.cpp` 实现 `L<a>:<dev>` / `L<a>-<b>:<dev>` 解析（兼容 `LAYER` / `OUTPUT` 别名，后者覆盖前者，严格校验非法区间与未知 key），并将 `model_pool_t::overrides` 改为动态 `std::vector` + `std::deque<std::string>`，按目标设备生成 `^blk\.(...)\.` 正则覆盖，单文件模型与 `v2/v3-chunk` 模型及 `--draft-dense-placement` 均原生生效。
  - 验证：OLMoE `L0-7:CUDA0,L8-15:Vulkan0,EMBD:RAM,HEAD:CUDA0`（RC=0，`18.4 t/s`）、非法区间 `L20-10` 报错拦截（RC=1）、DeepSeek-V4-Flash `v3c` `L0-21:CUDA0,L22-42:Vulkan0,EMBD:RAM,HEAD:CUDA0,KV:RAM` + `RAM:71680,CUDA0:6144`（CUDA0 dense `7121.73 MiB` + 专家池 `6132 MiB`，Vulkan0 dense `5882.07 MiB`，RAM `EMBD 1010.00 MiB`，RC=0）。

## 阶段 6：DeepSeek-V4-Flash `KV:RAM` 与混合设备池 Bug 修复（2026-12-19）

- [x] **Bug-1 / Bug-2：`KV:RAM` + `dspark` 投机解码乱码与 `KV:RAM` + `-ctk q8_0 -ctv q8_0 -fa on` 崩坏**
  - **根因**：(1) DeepSeek-V4 L2+ 的 fixed-SWA `kv_hca`（`cache_k_l*`）驻留 `CUDA0`，而 non-SWA `kv_csa`/`kv_lid` 驻留 `CPU`（`KV:RAM`）；`minigraph_exec.cpp` 中 `topo_segment_execute` 的 `pending_nodes` 未追踪原地写算子（`SET_ROWS`/`CPY`）修改的底层 KV buffer，且 `select_relays` 未解析常驻 buffer 真实设备，导致 `cache_k_l*` 在 `SET_ROWS` 写入当前 token 前就被提前 relay 到 `CPU`；(2) `route_b_chain.cpp` 的 `F_CROSS_UNIT` 扫描误跳过所有 `nd->view_src != nullptr` 节点（含 `SET_ROWS`/`CPY`）。
  - **修复**：`minigraph_exec.cpp` 新增 `pending_mut_counts` 并在 `select_relays` 中回退解析 `buft` 真实设备；`route_b_chain.cpp` 改为仅跳过 `chain_is_alias_op(nd)`。
  - **验证**（默认 `COMPACT_PACK=1`）：`KV:RAM + q8_0 + -fa on` 与 `KV:RAM + CPU dspark (n_max=3)` 均与全量基准 **100% 逐字一致**，`dspark` 接受率恢复至 `66.0% (31/47)`（`mean len = 2.94`，`acc/pos = 0.875 / 0.625 / 0.438`，`3.14 t/s`）。
- [x] **Bug-3：混合设备专家池 `CUDA0 DMA token pool exhausted`**
  - **根因**：`stmoe_routeb_cuda_dma.frag` 中 `stmoe_cuda_max_tokens_per_dev = 128u`（单专家 3 列，>42 并发加载即耗尽退回同步 fallback）；`stmoe_routeb_vk_dma.frag` 中 `stmoe_vk_max_tokens = 64u`。
  - **修复**：上调至 `1024u`（CUDA）与 `512u`（Vulkan）。
  - **验证**：方案 C（`L0-30:CUDA0,L31-42:Vulkan0` + `CUDA0:3072,RAM:71680`）全程 `DMA_WARNS = 0`。
