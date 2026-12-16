[English](BUBBLE3_NEXT_STEPS.md) | [简体中文](BUBBLE3_NEXT_STEPS.zh-CN.md)

# Bubble #3 后续优化清单（下一步）

## 当前进展
- **Bubble #3（VRAM/RAM 驱逐与晋升震荡）**：已在提交 `3916045` 与 `d18d820` 中解决（自适应容量压力门控 + 非对称 Cushion 后台 Clean-Copy D2H + 带宽自适应 `move_worker` 管线深度与 H2D/D2H 配额隔离）。5-step DSH 实测总墙钟从 `129.2 s` 降至 `111.4 s`（`-13.8%`），稳态 Step 2-5 的 SSD miss 从 `343-780` 降至 `6-18`。

## 1. 优化 `drain_htod` 轮询与跨流同步（`src/backend/scheduler.cpp`）
- **现象（`nsys_b1fix.sqlite`）**：在 Gap #2（`25.54 ms`，`rel=[1043.59, 1069.13] ms`）中，`tid=36400`（`global_expert_scheduler::begin_htod`）提交 `s15` H2D 拷贝后，`drain_htod()` 与 `worker_loop()`（`src/backend/scheduler.cpp:1574-1600`、`3290-3291`）通过 `std::this_thread::yield()` 忙等自旋，在 `140 us` 内触发超过 110 次 `cudaEventQuery`。
- **根因**：
  - `stmoe_routeb_cuda_dma.frag` 中单设备所有异步拷贝共用同一条 FIFO `cudaStream_t`，但 `drain_htod()` 每次 `yield()` 都从 `tokens[0]` 顺序轮询全部排队项。
  - 直接用 `cudaStreamWaitEvent` 替代 `await.wait()` 会与 `settle_loaded(t)` 立即回收 `t->staging` 锁页缓冲冲突，需要跨后端（CUDA + Vulkan）延迟回收队列；而 `d18d820` 后稳态 Step 2-5 每轮仅 6-18 次 SSD miss，当前优先级更高的是先消除 `cudaEventQuery` 驱动锁争用。
- **`src/` 侧优化方案**：
  1. `drain_htod()` 优先检查 `it->tokens.back()`（利用同流 FIFO 序），并用 `busy_pool_mask` 在同 tick 内短路同一 pool 的后续排队项。
  2. `worker_loop()` 对 `drain_htod()` 增加 `>= 30 us` 时间戳节流（上次未 settle 且无新 DIO 完成时跳过轮询），避免 Windows `sleep_for` 15.6 ms 时钟粒度陷阱，同时将 `cudaEventQuery` 频率压低 ~25×。

## 2. PLE 直读路径优化与多模型泛用性（`src/pool/ple_cache.*`、`src/backend/moe_backend.cpp`）
- **现象（5-step DSH `rel_dsh5_cu10752_adaptive.log`）**：在 `--ple-cache direct` 下，PLE DIO 5 步合计耗时 **`4,431 ms`**（`2794.2 / 284.8 / 383.1 / 436.8 / 532.2 ms`，decode 约 `~1.1 ms/vf`）。
- **根因**：
  1. **`stream_moe_prefetch_ple_nodes()` 在 `direct` 模式下白做 16 次同步 D2H（`src/backend/moe_backend.cpp:486-508`）**：未判断 `direct_mode_`，仍逐节点调用同步 `ggml_backend_tensor_get(nd->src[1], ...)`，随后 `ple_cache::prefetch_rows()` 直接返回 `true` 并丢弃结果。
  2. **逐层串行 DIO + 频繁堆分配（`src/pool/ple_cache.cpp:749-935`）**：每个 PLE 层各自做一次同步 DIO 往返（Qwen4 每步 16 次串行卡顿，DeepSeek-V4.1 Engram 每步 2 次），且每次调用局部构造 6 个 `std::vector`。
- **全模型泛用优化方案（兼容 Qwen4 PLE、DeepSeek-V4.1 Engram、Gemma4、HY-V4）**：
  1. 在 `stream_moe_prefetch_ple_nodes()` 中校验 `nd->src[1]` 为已物化图输入（沿 `VIEW`/`RESHAPE` 追溯至 `GGML_OP_NONE`），避免对动态计算索引的模型读到未计算脏数据。
  2. 将热路径 6 个临时 `std::vector` 提升为 `ple_cache` 成员变量复用，消除每层堆分配。
  3. `direct_mode_` 支持单 ubatch 批量直读预取：在图入口汇总所有已物化 PLE 节点的 `row_id` 去重排序，用 **1 次** 4KB 合并异步 DIO 读入有上限（`16 MiB`）的临时缓冲（防止 DeepSeek-V4.1 Engram 等 `264 B/行` 模型在大 `n_t` prefill 时内存暴涨）；`exec_get_rows_direct()` 按 `row_id` 查表命中即零 DIO 反量化，未命中自动回退单层 DIO，保证 100% 比特精确。

## 3. `s13:mc(32768) -> s16/s13`（`draft-mtp` 主/草稿模型切换空泡，`third_party/llama.cpp`）
- **现象（`nsys_b1fix.sqlite`）**：在 `10933.07 ms` 解码窗口中，`s13:mc(32768) -> s16/s13` 的 `>0.5 ms` 间隙合计 **`599.72 ms`**（`s13->s16:mc(4)` `308.41 ms`、`s13->s16:mc(16)` `179.30 ms`、`s13->s13` `112.01 ms`）。
- **根因**：
  - `s13:mc(32768)` 对应 `4 tokens × 2048 × FP32 = 32768 B`；`s16:mc(16)` 与 `s16:mc(4)` 分别为 `ctx_dft` 的 `process()`（4 token 验证追平）与 `draft()`（3 步串行单 token 生成）。
  - `ctx_dft` 在 `n_tokens=4` 与 `n_tokens=1` 间每步交替触发约 2 次 `ggml_backend_sched` 图重置与重分配（`perf_review_brief.md`），叠加 `common/speculative.cpp` 中的同步 `llama_set/get_embeddings_nextn_rows()` 与逐步 CPU 采样同步。
- **下一步**：
  - 落地上述第 1、2 项 `src/` 侧优化后，对新版 Release 进行**冷启动（Step 1）与热稳态（Step 2+）**双轮 `nsys` 剖析，量化剩余 `s13 -> s16` 占比再决定是否对上游 `third_party/llama.cpp` 打补丁。
