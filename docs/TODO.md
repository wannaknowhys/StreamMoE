# StreamMoE 待办任务清单 (TODO.md)

> 本文档用于持续跟踪 StreamMoE 下一阶段的核心研发、淘汰调度策略与评测实验任务。
> 阶段 1/2/3 为 mock 时代任务，已随真实引擎落地而完成；描述已更新为现状（原 kv_cache_manager / SMKV 等模块已删除）。

---

## 阶段 1：长程测试基建与 KV Cache 持久化（✅ 已完成，形态已变）

- [x] **1.1 逻辑最大上下文 1,048,576 tokens**
  - `-c 1048576` 由 libllama 按需分配 KV（deepseek4 MLA latent，非静态 1M 浪费）；启动打印实际 KV Cache 内存。
- [x] **1.2 KV Cache 与 Prompt 历史**
  - 原 `kv_cache_manager` / SMKV 快照模块已删；KV 由 libllama 管理 + 跨轮前缀复用（server 多轮连续对话累计上下文）。
- [x] **1.3 10 轮长程递进式测试脚本与数据集（`benchmark/prompts/long_horizon_prompts*.jsonl`）**
  - 已落地 `scripts/run_long_horizon_test.bat [en|zh]`（server 连续对话 + `tools/bench_agent.js`）。

---

## 阶段 2：高精度零开销 Profiler 埋点与日志记录（✅ 已完成）

- [x] **2.1 热路径纳秒埋点（`__rdtscp`）** — `src/profile/profiler.cpp` 活跃使用。
- [x] **2.2 定长模板零拷贝 JSONL 序列化** — `--profile-log` 每次 request/response 各写一条；字段：`turn_id`、`tps`、`hits`、`speculative_hist`（预留）、`timings_ns`。部分字段（gpu_hits 等）为 mock 遗留，route B 后接真实命中/IO 计时。

---

## 阶段 3：缓存淘汰策略可选化（✅ 已完成，并入 route B）

- [x] **3.1 LRU / LFU / EST1 可选** — `src/pool/expert_stats.cpp`（EST1 归一化已修）+ route B `src/backend/scheduler.cpp` 驱逐策略。
- [x] **3.2 冷启动测试** — 策略模拟器 `tools/simulate_cache.js`（LRU/LFU/EST1/OPT × 池大小曲线）已落地（见 `docs/EXPERT_TRACE_SIMULATION.md`）。

---

## 阶段 5：route B 完善与启动体验（2026-08-27 增补）

- [x] **彻底杜绝 mmap 的边界确认**：DeepSeek-V4-Flash 整模型约 162 GB（含 137–148 GB 专家权重）；其中 dense C1+C2 仅 ~11.66 GiB，可常驻 RAM/VRAM，专家权重已 100% 走 DIO 池。明确设计边界："去 mmap"= 专家权重（及 `--ple-cache`）走 DIO 池，dense 权重保持 llama.cpp mmap + OS 页缓存。
- [x] **后台 `.est` 热度预热（默认开启，`--no-moe-warmup` 关闭）**：已落地（`fd2e43a`、`8253084`）。dense 加载完成后由 `stmoe_routeb_lctx_reserve.frag` 触发，按 `.est` 热度只填充空闲槽、遇真实推理立刻暂停（1s 冷却）、首次填满后永久退出且零污染运行时 prefetch/miss 统计。
- [x] **deepseek 快速启动优化**：双盘 `v3chunk` RAID0（`D:`+`N:`）+ `dense_dio` 隔离 + 延后后台预热已落地；满配 `RAM:71680`（5,621 槽）+ `dspark` + `-c 49152` 实测 `/health` 就绪 **27.93 s**，就绪后 5 s 内（总计 **32.96 s**）70 GB 专家池 100% 热满。
- [ ] **短程测试统一 `-c 8192`**（小模型 gemma/Qwen），见 `docs/SMOKE_TESTING.md`。
- [ ] **KV 放置与多副本/分层（`--kv-placement` 已由 `KV:<dev>` 取代）**：独立 `--kv-placement` 参数已移除，长增长 O(`n_ctx`) KV 统一经 `--dense-placement C1:<dev>,C2:<dev>[,KV:<dev>]` 指定（`cf19e5c`、`080f69a`）；多副本/按层分片（hot 层 VRAM、冷层 RAM）作为可选远期优化保留。

## 阶段 6：用户体验项（2026-08-27，用户想试，优先）

- [x] **草稿推理（B11）**：`llama-server --model-draft N:\AI_LLM\DeepSeek-V4-Flash-0731\dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf` 已跑通并统一 CLI（`--draft-expert-pools` / `--draft-dense-placement`），修复 draft `n_ubatch`/池门控/`fc_out` F32/跨设备权重重锚定（`cc57d27`、`dbb5a65`），产出 3 套推荐 spec（2.71–2.77 tok/s）。
- [x] **GPU 加速**：`GGML_VULKAN=ON` / `GGML_CUDA=ON` 构建已就绪；**per-device 整链设备执行已落地**（2026-09-08，docs/M2_DEVICE_EXECUTOR.md §7.9）——VRAM 专家 round 真在 GPU 上算（mm→weightless→fold→acc_d），只回读 acc_d；`--expert-pools RAM:N,Vulkan0:M` / `CUDA0:M`。
- [x] **自造 4K 对齐 GGUF（`stream_moe_convert`）**：v2 块内分支 4K 对齐变体（`stream_moe.branch_align=1`，docs/STREAMMOE_GGUF_FORMAT.md §2.6）+ SoA 列 DIO 直写。
- [x] **数值等价回归**：gemma/deepseek baseline_regression（纯 RAM IDENTICAL；设备混跑 cos gate）。
- [ ] **长程命中率曲线**：`run_long_horizon` 采长历史 + `simulate_cache.js`（LRU/LFU/EST1/OPT）。
- [x] **导出功能重新适配上游**：prefill/KV/expert_history 导出走 vendored server（`--export-dir` / `--prefill-from`）。
- [x] **M4 收尾**：删自研 `src/main.cpp`/`server_main.cpp`/`server/http_server.*`/`engine/llama_engine.*`（被上游替代）。
- [x] **`--moe-preload`** 同步预热参数已落地（启动阻塞等待 `.est` RAM + VRAM 专家池热满再就绪，日常默认保持后台异步）；`--moe-eviction` 已废弃删除（当前为统一自适应多层驱逐策略，不再保留独立弱策略分支）。

---

## 阶段 4：建议的深入基准测试矩阵（待办）

- [ ] **4.1 专家池容量扩展与命中率饱和曲线 (Cache Sizing & Hit Saturation)**
  - `STREAM_MOE_DUMP_IDS`（`SMID` v1 路由跟踪）与 Phase 4.1 受限内存重放（`CUDA0:8192,RAM:6144`，`94.40%` 综合命中率）已落地（见 `docs/QWEN4_35B_A3B_BENCHMARK.md` §10）；完整多池容量扫参曲线待按需用 `simulate_cache.js` 跑。
- [x] **4.2 KV Cache 存放介质实测 (RAM vs VRAM under 4k / 32k / 256k / 1M Context)**
  - `--dense-placement C1:CUDA0,C2:CUDA0,KV:RAM` 已在 Qwen4-35B-A3B（8K/32K/64K/256K/1M）、Gemma-4、DeepSeek-V4-Flash、OLMoE 全模型验证通过（见 `docs/QWEN4_35B_A3B_BENCHMARK.md` §6–§9）。
- [ ] **4.3 异步 Direct I/O 队列深度与并发吞吐 (NVMe QD Sweep)**
  - IOCP 并发队列深度 QD = 1, 4, 16, 64。
- [x] **4.4 投机推理步长与接受率实测（B11）**
  - 已完成 R3/R4/R5 多组合实测（原生 CPU / `C1:CUDA0` / `Vulkan0` / 有限 `RAM:4096` 池），接受率 43.6%–80.0%，默认原生 CPU / `C1:CUDA0` 达 2.71–2.77 tok/s。
- [x] **4.5 4KB 扇区对齐零拷贝与多盘分片（v2 / v3 / `v3chunk` RAID0）**
  - `stream_moe_convert` v2/v3/v3chunk 已落地并在 OLMoE/Gemma/DeepSeek 上验证数值逐字一致；DeepSeek 已切换至 `D:`+`N:` 双盘软 RAID0（`4851972`）。
- [ ] **4.6 多 Agent 并发多会话槽位共享压力测试 (Multi-Slot Concurrency)**
  - `-np 2 -kvu` 双槽位并发 Harness 与 1M 长程实战已完成（`benchmark/dual_slot_harness_bench.js`，`docs/QWEN4_35B_A3B_BENCHMARK.md` §8–§9）；4~16 并发槽位扩展压测待续。

## 阶段 7：dense 位置管理（2026-09，route B 独占专家放置后的下一项）

- [x] **7.1 dense 层 offload 位置管理（Phase 1a 已落地，2026-09-08）**
  - 背景：`--expert-backend` 已隐含 `no_op_offload`（防 llama 自动 offload host 计算），但 **`n_gpu_layers` 默认 -1（auto = 全量 offload）**，RAM-only 遍仍分配 ~2.5GB GPU buffer。
  - 临时方案：frag 隐含 `params.n_gpu_layers = 0`（显式 `-ngl N` 在后覆盖）——实测 GPU 占用 2508MB → 5MB，纯 RAM 遍数值不变。
  - **落地**：`--dense-placement C1:<dev>,C2:<dev>`（`llama_model_params.dense_placement` → route-b `get_layer_buft_list` 钩子），默认全 CPU；`-ngl` 在 `--expert-backend` 下被拒绝；KV/DSV4/recurrent 跟随物理 C1（`dev_layer_physical`）。详见 `docs/DENSE_PLACEMENT.md` §5。
  - **仍待（Phase 1b/2）**：按层区间表（`L<a>-<b>:<dev>`）与动态 C1 迁移（需要 managed C1 weight pool，见该文档 §5/§8）。
- [x] **7.2 默认 offload 语义澄清**：`-ngl` 在 `--expert-backend` 下已显式拒绝（warn + exit），dense 放置只经 `--dense-placement`；`--no-kv-offload` 与 GPU 物理 C1 冲突时报错。见 `docs/DENSE_PLACEMENT.md` §5 与 `docs/CHECKPOINT.md` §2。

- [x] **7.3 C2 细拆（`token_embd` 放 RAM、`output.weight` 留 VRAM）**
  - 已落地：`--dense-placement` 与 `--draft-dense-placement` 支持 `EMBD:<dev>` 与 `HEAD:<dev>` 独立覆写（未指定时回退 `C2`/`GLOBAL` → `CPU`，100% 向后兼容）；`llama-model.cpp` `dev_input` 改走 `route_b_embd_device`，`route_b_inject.cpp` 对单文件与 `v2/v3-chunk` 均完成分流。
  - 全模型实测（`CUDA0` + `Vulkan0`）：
    - **DeepSeek-V4-Flash (`v3chunk`, `CUDA0`)**：`token_embd` 落 `STREAMMOE_DENSE0`、`output.weight` 留 `CUDA0`，净省 **`1,010.00 MiB` VRAM**（`14,013.81 -> 13,003.81 MiB`），输出逐字一致。
    - **Qwen4-35B-A3B (`CUDA0`)**：净省 **`272.82 MiB` VRAM**（`2,597.14 -> 2,324.32 MiB`），答案正确且无 Decode 暴跌。
    - **OLMoE-1B-7B (`CUDA0` & `Vulkan0`)**：两后端均净省 **`55.27 MiB` VRAM**（`296.62 -> 241.35 MiB`），`CUDA0` `71.0 vs 70.6 t/s`、`Vulkan0` `17.7 vs 17.9 t/s`。
    - **Gemma 4 26B-A4B (`CUDA0`, tied embeddings)**：输出 100% 逐字一致且 `output` 稳留 `CUDA0`；因词表与输出头共享权重（`TENSOR_DUPLICATED`），拆分会在 CPU 额外加载 748 MiB 副本、VRAM 持平（`2,459.27 MiB`），tied 模型推荐直接用 `C2:<dev>`。

## 阶段 8：跨模型性能排查与后端完善（待办）

- [x] **8.1 Gemma 4 26B-A4B Decoding 性能排查（已结案，无软件瓶颈）**
  - **结论**：首轮 `short_math` `22.1–26.6 t/s` 根因为**冷启动 SSD Miss**（服务启动 `0.11s` 即接请求，后台预热仅 `34/3840` 专家，`nsys` Turn 1 GPU Idle `40.9%`，其中 `31.0% / 1213 ms` 为 SSD DIO 阻塞）；模型本身无 `per_layer_token_embd.weight`，`--ple-cache` 自动忽略。
  - **热态实测（`CUDA0:8192,RAM:16384`，3-turn）**：Turn 3 稳态裸跑 **`47.7 t/s`（`20.96 ms/tok`）**（vanilla `-ngl 18` 仅 `23.7–24.7 t/s`），`nsys` 下 `39.7 t/s`，**GPU Kernel 占 `82.4%`、GPU Active `87.4%`、GPU Idle 仅 `12.6%`（`3.18 ms/tok`）**，CUDA Graph 覆盖 `1284.1 / 1303` kernels/tok；主要耗时在 P100 硬件算力/带宽（Dense Attn+FFN `24.4%`、MoE `21.2%`、262K LM Head `9.2%`、密集 `rms_norm_f32` `6.5%`）。
  - **附：Pre-pin 下一层 + GPU 路由 IDs 映射算子消同步点评估（暂不立项）**：Gemma 4 热态理论上限 `+3.1%–6.5%`（Qwen4 `draft-mtp` Decode 仅 `1.0%–2.3%` / 总墙钟 `<0.3%`）；受混合卸载 $p^k$ 整层全命中概率（`0.915^8 ≈ 49%` / `0.95^20 ≈ 36%`）与 Pascal（P100 `sm_60`）缺少 CUDA Graph Conditional Nodes 限制，实际净收益仅约 `+1.5%–3.5%`，跨 CUDA/Vulkan 维护成本过高，仅适合未来纯 VRAM（`>=98%` 命中）+ Ampere+ 场景复议。
