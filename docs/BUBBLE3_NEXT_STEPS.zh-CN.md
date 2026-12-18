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

## 4. HEAD（`4dc87e7`）热态 `dsh5` `nsys` 剖析与 Decode GPU 空泡解剖

采样配置：`Qwen4-35B-A3B-UD-Q4_K_XL`（`CUDA0:11520,RAM:24576`，`--spec-type draft-mtp`，`temp/prefill_p3b_dsh5_warm.sqlite`，Ryzen 9 5950X + 128 GB DDR4-3600 + RTX 5070 Ti 16 GB）。

### 4.1 整体耗时拆分
- **Prefill Step 1（冷态 13.9K，墙钟 `41,197.8 ms`）**：Kernel 并集 `60.0%`（`24,723.7 ms`），Memcpy 并集 `8.2%`（`3,394.7 ms`，H2D `30.54 GB @ 12.6 GB/s`，D2H `12.81 GB @ 12.9 GB/s`），GPU 活跃 `66.1%`，空闲 `33.9%`（`13,948.6 ms`）。
- **Prefill Steps 2–5（热态 8.0K，墙钟 `19,523.0 ms`）**：Kernel 并集 `87.5%`（`17,078.2 ms`），Memcpy 并集 `4.1%`（`793.3 ms`），GPU 活跃 `89.9%`，空闲 `10.1%`（`1,962.9 ms`）。
- **Decode Steps 1–5（5×64 tok，墙钟 `8,555.0 ms`）**：Kernel 并集 `64.7%`（`5,536.3 ms`），Memcpy 并集 `17.3%`（`1,477.0 ms`，H2D `13.79 GB / 1,192.7 ms @ 11.6 GB/s`，D2H `3.38 GB / 280.2 ms @ 12.1 GB/s`），GPU 活跃 `73.6%`，**空闲 `26.4%`（`2,256.6 ms`，366,789 个空隙）**。
- **`-1` 哨兵开销验证**：已核实 `third_party/llama.cpp/ggml/src/ggml-cuda/{mmid.cu, mmvq.cu, mmq.cu}` 对 `-1` 零 GEMM/GEMV 浪费；外围辅助算子（`mm_ids_helper` `0.9%`、`quantize_mmq_q8_1` `0.3%`）合计 `< 1–2%` 墙钟。

### 4.2 Decode GPU 空泡分类（总计 `2,256.6 ms`；`>= 20 us` 占 `1,957.1 ms`，其中 `78.0%` / `1,527.4 ms` 为 CUDA Runtime API 之外的纯 CPU C++ 逻辑）
1. **`> 25 ms` 巨型停顿（15 次，`536.4 ms`，占空闲 `23.8%` / 墙钟 `6.3%`）**：
   - **A 类（9 次，`268.1 ms`，单次 `26–39 ms`）**：`n_tokens` 切换时的 CPU 侧图/布局重建（D1–D5 开头的 `1 -> 4` 与 D1–D4 尾部的 `4 -> 2/3`）。
   - **B 类（6 次，`268.3 ms`，单次 `29–72 ms`）**：`llama-server` 回合末的 Gated DeltaNet 循环状态 checkpoint（D1/D3/D4 末段 ~150 ms），触发 `third_party/llama.cpp/ggml/src/ggml-cuda/batch-copy.cu:58,79`（`cudaHostRegister ~2.7 ms` / `cudaHostUnregister ~1.1 ms`）+ `D2D(704K/840K)`。
2. **逐层路由往返（`< 1 ms`，`~550 ms`）**：`D2H->H2D < 1 ms` `309.0 ms`（4,749 次，均 `65.1 us`）、`H2D_SMALL->quantize_q8_1/k_bin_bcast` `215.1 ms`（3,741 次）、`scale_f32->D2H_SMALL` `80.2 ms`（4,075 次）。
3. **`1–10 ms` 中型停顿（193 次，`350.3 ms`）**：`D2H(32K)->H2D(4B)` `121.6 ms`（64 次，均 `1.9 ms`）、`topk_moe_cuda->H2D(32K)` `68.5 ms`（31 次，均 `2.2 ms`）。
4. **专家间 H2D DMA 空隙（`~275 ms`）**：`H2D_EXPERT(>=256K)->H2D_EXPERT` `182.0 ms`（5,183 次，均 `35.1 us`）+ 大小 H2D 交替空隙 `93.6 ms`。
5. **`< 20 us` 发射底噪 + CUDA Graph 重建（`~510 ms`）**：`< 20 us` 空隙 `299.4 ms`（353,380 次）；`>= 20 us` 空隙内的 `cudaGraphLaunch` `108.4 ms`、`cudaGraphInstantiate` `93.2 ms`、`cudaGraphExecDestroy`/`Destroy` `19.6 ms`。

### 4.3 空泡 #1（`H2D_EXPERT -> H2D_EXPERT`，`182.0 ms`）深挖与根因确认
- **流与线程归因（`temp/analyze_h2d_expert_gaps2.py`）**：
  - **`s15 -> s15`（`tid=15784`，`expert_scheduler::move_worker_main()`）**：占 **`170.0 ms`**（占 `182.0 ms` 的 **`93.4%`**，3,675 次，均 `46.3 us`，p50 `21.4 us`，p90 `133.0 us`，覆盖 `16,557` 次专家列 H2D）。
  - **`s14 -> s14`（`tid=29584`，主线程 scratch-slot DMA）**：仅 **`5.4 ms`**（803 次，p50 `1.3 us`）。
- **关键路径验证（`temp/analyze_h2d_enclosing.py`）**：
  - `171.85 ms` 的 `s15 -> s15` 空隙 **100%** 落在 `< 10 ms` 的主计算流（`s14`）停顿窗口内（`< 0.5 ms` 占 `70.1 ms`、`0.5–2 ms` 占 `94.0 ms`、`2–10 ms` 占 `7.8 ms`，外包 `s14` 停顿总计 `~490 ms`，主要为 `s14:ck8_32768 -> s14:ck1_4/2048` 与 `s14:ck1_384 -> quantize_q8_1`），确认 `s15` RAM->VRAM 晋升饥饿**直接位于 Decode 关键路径上**。
- **精确根因（`patches/route-b/common/stmoe_routeb_cuda_dma.frag:253, 349-355`）**：
  - RAM 专家池（`RAM:24576`）为可分页内存（未 pin），`stmoe_cuda_host_ptr_is_pinned(host_ptr)` 返回 `false`，导致每次 `s15` H2D 列搬运都走 64 MiB 锁页 bounce ring，并在 `line 353` 执行**单线程 `std::memcpy(bounce_ptr, host_ptr, bytes)`**。
  - 实测生产者 vs 消费者速率（`temp/analyze_memcpy_vs_pcie.py`）：
    - `589,824 B`：CPU `memcpy` p50 `49.1 us`（`12.0 GB/s`，均 `60.7 us`，p90 `112.4 us`）vs PCIe H2D p50 `46.8 us`（`12.6 GB/s`，均 `49.9 us`）。
    - `720,896 B`：CPU `memcpy` p50 `63.6 us`（`11.3 GB/s`，均 `75.6 us`，p90 `122.4 us`）vs PCIe H2D p50 `56.7 us`（`12.7 GB/s`，均 `59.2 us`）。
    - `860,160 B`：CPU `memcpy` p50 `74.1 us`（`11.6 GB/s`，均 `85.3 us`，p90 `132.5 us`）vs PCIe H2D p50 `67.4 us`（`12.8 GB/s`，均 `70.1 us`）。
  - 由于单线程 `std::memcpy`（`11.3–12.0 GB/s`）叠加逐列 CUDA API 开销（`cudaPointerGetAttributes` ×2、冗余双重 `stmoe_cuda_advance_bounce_head_locked` 触发的 `cudaEventQuery`、逐列 `cudaEventRecord`）**慢于 PCIe DMA（`12.7 GB/s`）**，bounce ring 管线无法将 CPU 拷贝掩盖在 PCIe 传输背后，反而每列让 PCIe DMA 引擎空等 `31–41 us`（5 轮 Decode 累计 `~170 ms` 纯 GPU 空泡），且在 DDR4-3600 上把内存流量放大了 3 倍（读 RAM + 写 bounce + PCIe 读 bounce）。

### 4.4 空泡 #1 解决与方案 A / B 实测对比（`optA_dsh5.sqlite`、`optB_dsh5.sqlite`）
- **方案 A（3 线程并行 bounce `memcpy` — 实测回退；仅保留 API 清理提交 `9580f58`）**：
  - 为 `>= 256 KiB` 未锁页 H2D 加入 2 个自旋拷贝线程后，`720,896 B` 的 CPU 拷贝耗时**并未缩短**（`p50 63.6 us -> 65.4 us`），反而导致 `s15` H2D 带宽下降（`12.13 -> 11.11 GB/s`）、Prefill（`41.2s -> 42.2s`）与 Decode（`9.05s -> 9.13s`）均出现倒退。
  - **硬件原因**：双通道 DDR4-3600（实测上限 ~45–48 GB/s）在 bounce ring 的 3–4× 内存流量放大下（读 RAM + RFO 读 bounce + 写 bounce + PCIe 读 bounce），单核 + PCIe DMA 已跑满内存控制器；多线程只会加剧通道争用。因此回退多线程拷贝，仅保留零副作用的 CUDA API 清理（单卡缓存 `device == 0` 省去 `cudaPointerGetAttributes`、去除重复的 `stmoe_cuda_advance_bounce_head_locked`、D2H `memcpy` 释放 `pool.mtx`）并提交 `9580f58`。
- **方案 B（RAM 专家池启动时 `cudaHostRegister` 锁页直传 — 已落地）**：
  - 在 `src/backend/scheduler.h` 暴露 `ram_pool_mem()` / `ram_pool_size()`，并在 `src/server/route_b_inject.cpp` 中于 CUDA 池启用且满足安全物理内存预算（`<= 50%` 物理内存且剩余可用内存 `> rsz + 4 GiB`，支持 `STREAM_MOE_PIN_RAM_POOL=0/1` 覆盖）时自动一次性锁页，失败静默回退 bounce ring，退出时由 `~model_pool_t()` 按序 `stmoe_dev_host_unregister`。
  - **实测结果（`Qwen4-35B-A3B-UD-Q4_K_XL`，`CUDA0:11520,RAM:24576`，128 GB Windows 11）**：
    - 启动注册：`20,928.0 MiB` 一次性锁页仅耗时 **`737 ms`**。
    - `nsys` 对比（`optB_dsh5.sqlite` vs `prefill_p3b_dsh5_warm.sqlite`）：
      - `s15 -> s15` GPU 空泡：**`171.85 ms` -> `15.83 ms`（`-90.8%`）**，均值 **`46.7 us` -> `1.8 us`**。
      - `720,896 B` CPU 间隔：p50 **`63.6 us` -> `1.4 us`**，p90 **`122.4 us` -> `2.6 us`**；GPU 空隙 p50 **`19.2 us` -> `1.4 us`**。
      - `s15` H2D 带宽：`12.13 -> 12.54 GB/s`；Decode 总 GPU 空闲：**`2,719.4 ms` -> `2,422.5 ms`（`-296.9 ms`，`30.1% -> 27.1%`）**。
    - 无 `nsys` 裸跑 `dsh5`（`bench_p2_dsh5.py base8`）：热态 Decode Steps 2–5 从 `49.9 / 38.2 / 43.3 / 41.2`（均 `43.15 t/s`）提升至 **`52.3 / 42.9 / 46.3 / 47.3`（均 `47.20 t/s`，`+9.4%`）**；热态 Prefill Steps 2–5 从 `371.9` 提升至 **`378.5 t/s`（`+1.8%`）**。

### 4.5 逐层路由往返与 CUDA Graph 重建优化（`719e32a`、`49d76ce`、`d2feee2`）

三项改动均严格控制在 `src/backend/minigraph_exec.cpp` 内（零修改 `third_party/llama.cpp`），并在 `Qwen4-35B-A3B-UD-Q4_K_XL`（`CUDA0:11520,RAM:24576`，`--spec-type draft-mtp`，`dsh5`）上完成实测验证。

- **Step 1 — 同步前异步预取下一层路由 `ids` D2H（`719e32a`）**：
  - 在纯 GPU 与混合 fold 路径满足 `out_fused_head_next && single_dt == &t` 时，于 `ggml_backend_synchronize(t.be)` 之前发起下一层路由 `ids` 的异步 `D2H(3104)`，并在 `host_image()` 中直接消费锁页预取结果。
  - `nsys`（`optB_dsh5.sqlite` -> `step1_dsh5.sqlite`）：
    - `cudaStreamSynchronize` 总次数：`24,508 -> 20,897`（**消除 `-3,611` 次同步**）。
    - `s14:scale_f32 -> s14:D2H(3104)`：p50 **`17.41 -> 4.83 us`**，合计 **`69.71 -> 19.60 ms`（`-71.9%`）**。
    - 端到端 `scale_f32 -> next H2D` 净收益：p50 **`56.00 -> 52.77 us`（`-3.23 us/layer`）**，合计 **`238.00 -> 230.87 ms`（`-7.13 ms`）**（首次同步唤醒 ~11 us 与 `unpin`/计时开销 ~7 us 从 `D2H` 前移至 `D2H` 后）。
- **Step 2A + 2B — Decode P3-A 固定全宽与单调非零 `cgraph->uid`（`49d76ce`，净精简 `-32` 行）**：
  - **2A**：在 Decode P3-A 固定 `w_eff = n_k` 并保留 `raw_slot` 中的 `-1` 哨兵（混合层收敛为每 `(layer, mode, n_t)` 单一缓存图，消除 `w_idx` H2D 与 `k_get_rows_float`），并同步修正 `use_host_w` 按 `raw_slot[q] >= 0` 原位对齐。
  - **2B**：新增 `next_p3a_graph_uid()`（单调非零 `std::atomic<uint64_t>`），在缓存 `pgf`（`cacheable && c.owned.empty()`）与 `gf_fold` 入缓存时赋唯一 `uid`，使 `ggml-cuda.cu:3172, 3589` 命中 O(1) `cgraph->uid == graph->uid` 快路径。
  - `nsys`（`step1_dsh5.sqlite` -> `step2_dsh5.sqlite`）：
    - `H2D(*)->q8_1` `GRAPH_LAUNCH` `cpu_pre_p50`：**`21.2 -> 1.9 us`（`-91.0%`）**，`gap_p50` **`35.1 -> 26.3 us`**，合计 **`98.53 -> 69.87 ms`**。
    - `H2D(32768)->k_bin_bcast` `GRAPH_LAUNCH` `cpu_pre_p50`：**`21.0 -> 1.9 us`（`-91.0%`）**，`gap_p50` **`12.9 -> 4.3 us`**，合计 **`18.85 -> 10.47 ms`**。
    - `H2D(*)->q8_1` 碎片尺寸（`496/480/464/468`）：**`395 -> 0`**。
    - `k_get_rows` 调用次数 / GPU 耗时：`15,414 / 110.93 ms` -> **`14,098 / 100.50 ms`（`-1,316` 次，`-10.43 ms`）**。
    - `cudaStreamBeginCapture` / `cudaGraphInstantiate`：`676 / 572` -> **`573 / 483`（`-15.6%`）**。
    - Step 2 目标空泡合计（`H2D(*)->q8_1` + `H2D(32768)->k_bin_bcast`）：**`402.05 -> 356.59 ms`（`-45.46 ms`）**。
- **Step 2C — 按 `slot_id` 持久化 backing buffer 原地重建 `pctx`（`d2feee2`，`+64 / -2`）**：
  - `ggml-cuda.cu:3162` 以 `cgraph->nodes[0]` 指针作为 CUDA Graph 缓存 key。原先每次 `++g_build_id` 都是先 alloc 新 `pctx` 再 free 旧 `pctx`，导致 `nodes[0]` 漂移、被迫重走 `cudaGraphInstantiate`（`~262 us`）并在 10s 后触发批量 `Destroy` 尖峰。
  - 在 `p3a_graph_cache_t` 中新增 `moe_backing` / `fold_backing`（`prepare_moe_backing()` / `prepare_fold_backing()`）：miss 时先释放旧 `pctx`、清零同槽位持久 `std::vector<uint8_t>`，再原地 `ggml_init` 重建，锁定 `nodes[0]` 地址跨 `build_id` 恒定。
  - `nsys`（`step2_dsh5.sqlite` -> `step2c_dsh5.sqlite`）：
    - `cudaGraphInstantiate` 总次数 / CPU：`483 / 126.86 ms` -> **`208 / 59.22 ms`（`-56.9%`）**。
    - 热态复用步 **D2–D5** `cudaGraphInstantiate`：`368 / 93.87 ms` -> **`92 / 26.19 ms`（`-75.0%`，`-67.68 ms`）**。
    - `cudaGraphExecUpdate`：`194 / 4.42 ms` -> **`457 / 15.52 ms`**（**`82.5%` 原地更新成功**）。
    - `cudaGraphExecDestroy`：`187 / 13.11 ms` -> **`80 / 8.84 ms`（`-57.2%`）**，消除 D4 `Des=106` 尖峰。
    - Step 2 目标空泡合计：**`402.05 -> 356.59 -> 304.81 ms`（相对 Step 1 累计 `-97.24 ms / -24.2%`）**。
- **裸跑 `dsh5` 演进（`bench_p2_dsh5.py base8`，无 `nsys`）**：
  - Step 1（`719e32a`）：`wall_s = 78.6s`，Decode Steps 3–5 `40.6 / 42.5 / 43.6 t/s`。
  - Step 2A+2B（`49d76ce`）：`wall_s = 77.0–77.8s`，Decode Steps 3–5 `40.2 / 46.0 / 41.4` 与 `37.4 / 44.0 / 47.2 t/s`。
  - Step 2C（`d2feee2`）：**`wall_s = 76.4–76.8s`**，Decode Steps 3–5 `38.4 / 47.2 / 44.9` 与 **`40.2 / 45.2 / 50.5 t/s`**。

### 4.6 下一阶段排查（#1a、#1b、#3）与 Step 3B 待办记录
- **#1b（`s36:D2D(720896)`，4× `30–42 ms = 138.1 ms`）— 已结案（不在 Decode 热路径）**：
  - `step2c_dsh5.sqlite` 中 4 次出现的时间戳（`50.3414s / 55.9651s / 63.3089s / 69.5096s`）均位于 D2–D5 最后一次 `mul_mat_vec_q`（`50.256s / 55.894s / 63.226s / 69.428s`）**之后**，归属 `create_checkpoint`（`server-context.cpp:2725`），不影响 Decode `t/s`。
- **#3（`draft-mtp` 交接与采样同步，`~280 ms`）— `-bs` 受 Grammar 限制**：
  - 其中 `176.86 ms` 为 4× FP32 logits（`3,973,120 B` D2H）后的 CPU `common_sampler_sample`，`~105 ms` 为上游 `ctx_dft` 逐 token 调度。
  - 在 `d2feee2` 上裸测 `LLAMA_ARG_BACKEND_SAMPLING=1`（`-bs`）：`wall_s = 77.1s`，Decode 1–5 为 `47.9 / 50.4 / 43.2 / 44.1 / 42.5 t/s`；5 步日志均输出 `W common_sampler_init: backend sampling is not compatible with grammar, disabling`（`common/sampling.cpp:430`）。含 tool-calling/grammar 场景无参数级捷径。
- **#1a（`n_tokens` 切换停顿，D2–D6 14× `23.88–36.23 ms`，合计 `~421 ms`）— 根因确认在 `src/backend/route_b_chain.cpp`**：
  - `base8` 开启 `STREAM_MOE_CHAIN_TIME=1` 实测：常规 Main Decode 重建（`n_nodes=6864`）耗时 **`18–28 ms`**（`verify 1.0–2.0 ms` + `assign 16.8–26.0 ms`，其中 `collect 0.8–1.1 ms`、`mid 6.4–11.5 ms`、`layout 9.1–15.4 ms`、`post 0.05–0.20 ms`）。
  - **Step 3A（已落地）**：在 `route_b_chain.cpp` 引入开放寻址扁平表 `flat_ptr_map_t<V>`、统一 `0..N-1` Dense Node ID、位掩码、`uint8_t` 设备 ID、带 epoch 戳的复用数组、共享 CSR 邻接表、零分配 `name_layer_suffix`、`std::move(plans)`，以及 `verify`/`assign` 复用同一次 `collect_chain`。
    - 实测对比（`base8` + `STREAM_MOE_CHAIN_TIME=1`，常规 Main `n_nodes=6864` Decode 重建）：**`18–28 ms` -> `~6.18 ms`（p50，约 `3.7×` 提速）**，其中 `verify` `1.0–2.0 -> 0.642 ms`、`collect` `0.8–1.1 -> 0.001 ms`、`mid` `6.4–11.5 -> 2.458 ms`、`layout` `9.1–15.4 -> 3.024 ms`、`post` `0.05–0.20 -> 0.003 ms`；常规 Draft `n_nodes=170/171` 从 `~0.52` 降至 **`0.206 ms`**。
    - 全量日志同时暴露 5 步内的 borrow 尖峰次数：Main 15 次（`layout p50 = 19.10 ms`，最高 `57.2 ms`）、Draft 9 次（`layout p50 = 22.66 ms`，最高 `41.2 ms`）。
  - **Step 3B（已落地 — 消除 Main/Draft Prefill Borrow Ping-Pong）**：
    - **根因**：多 ubatch prefill 期间，self-MTP Draft（`n_nodes=171`）同样以 `n_tok=2048`、`want_borrow=true` 进入 `layout_arena`（需求 `~861–868 MiB`，随 KV 长度每 ubatch 增长 `+2.1 MiB`），与 Main 的 `1428.8 MiB`（`carry1/sync/scratch/xfer/moe_base/moe_bump`）发生冲突。由于 `can_reuse` 强制 `req_sum * 4 >= ab.total_bytes * 3` 且重借仅按当前调用方 `reg_sizes` 申请，Main 与 Draft 在每块 prefill ubatch 上反复同步 `CUDA0` 并互相缩容/覆盖对方的 borrow。
    - **修复（`src/backend/route_b_chain.cpp`，`+41 / -10`）**：(1) 移除 `can_reuse` 的 `3/4` 中途缩容门槛，使串行共享同一 `expert_scheduler` 的 Main 与 Draft prefill ubatch 在 `reg_sizes[r] <= ab.grants[r].size` 时直接复用；(2) 同 scheduler 扩容时按逐 region 单调并集 `max(reg_sizes[r], ab.grants[r].size)` 申请，并对扩张 region 增加 `max(12.5%, 32 MiB)` 余量（超 `max_pct` 时回退精确 `reg_sizes`）；(3) `release_device_borrow(D, caller_sched)` 按所属 scheduler 作用域释放，进入 Decode（`n_tok <= resident_ub`）时仍立即全额归还槽位。
    - **实测（`base8` + `STREAM_MOE_CHAIN_TIME=1`）**：Draft（`170/171`）borrow 尖峰 **`9 -> 0`**（`layout p50 = 0.126 ms`，最大 `0.259 ms`）；Step 1 Main 中途 Prefill 尖峰（`build=9..16`）**`8 -> 0`**（消除中途 `n_tok=1928` 重借与驱逐）；Step 1 Prefill **`46.27 s (301.4 t/s)` -> `42.30 s (329.7 t/s)`（`-4.0 s / +9.4%`）**；裸跑 5 步 `wall_s = 76.5 s`，Decode Steps 1–5 `47.8 / 53.7 / 40.9 / 47.6 / 50.0 t/s`。
### 4.7 Candidate A（`s14:D2H(3104) -> s14:H2D(*)`，`220.4 ms` Decode 空泡）— Step 4A 落地与 A2/A4 待办
- **微秒级打点拆解（`base8`，4,558 层 Decode；`L=4000` 细分合计 `333.04 ms`）**：
  - `pure_cpu_cpp`（`cudaStreamSynchronize` 返回 → 下一次 `cudaMemcpyAsync`，`step2c_dsh5.sqlite` 中 `133.6 ms`，`p50=27.7 us`、`p90=66.5 us`）几乎全部分布在 `exec_layer_burst_chain_buckets` 的两段：`S7_bucket_prep`（`190.55 ms`，`p50=6.2 us`、`p90=153.9 us`）与 `S8_p3a_and_graph`（`169.99 ms`，`p50=12.8 us`、`p90=105.7 us`）；其余 `post_sync`、`cmeta`、`host_image`（prefetch 命中）、`ids+publish` 与 `pin_layer` 常规路径均仅 `~0.1–2.1 us` p50。
  - `L=4000` 细分归因：
    1. **A1 — `S7a1_scratch_memcpy`**：**`128.47 ms`**（`n=854`，占 Decode 层 `21.4%`；`p50=131.1 us`、`p90=271.4 us`、`p99=379.4 us`）。尽管 `66dc281` 已将整块 RAM 专家池自动 page-lock（`20928.0 MiB`，`stmoe_dev_host_register`），且 `m.ram_slot` 在同步后 `unpin` 前全程处于 pinned 状态，但 `scratch_dma` 仍无条件申请 `g_pinned_scratch_h2d`，由单核 CPU `std::memcpy` 拷贝后再 `ggml_backend_tensor_set_async`。
    2. **A2 — `S8b_p3a_miss`（待办）**：**`95.46 ms`**（`n=922 / 4000 = 23.1%` miss 率；`p50=88.0 us`、`p90=222.6 us`、`p99=294.6 us`；对比命中 `S8a_p3a_hit` 仅 `1.1 us` p50 / `3.60 ms` 总计）。5 步内约 23 轮全层重建 `ggml_cgraph` 并分配新 `pgf->uid`，同时连带触发下游 `cudaGraphInstantiate`（Candidate C）。
    3. **A3 — 混合层 CPU 建图阻塞 GPU 提交 + 逐层 `std::getenv`**：`S8d_rounds_cpu` 耗时 **`15.19 ms`**（`n=1469`，`p50=9.9 us`），在 `p3a_dt->gf` 已就绪的情况下先构建 `gf_cpu` 才提交 GPU；另 `exec_layer_burst_chain_buckets` 热路径存在 7 处非 `static` 的 `std::getenv()`（Windows UCRT 加锁线性扫描环境变量块）。
    4. **A4 — 纯 GPU 层 Tier2 relay（待办）**：2,531 个纯 GPU 层在 `L5175–5184`（`fix_layer_input_layouts` + `dispatch_tier2_relays_from_list`）存在 **`~9.7 us` p50**（约 `~25 ms` 稳态开销）。
- **Step 4A（已落地 — A1 已 pin RAM 池直连 `scratch_dma` 零拷贝 + A3 热路径 `getenv` 缓存与混合层 GPU 先行提交）**：
  - 在 `expert_scheduler`（`src/backend/scheduler.h`）新增 `ram_pool_pinned()` / `set_ram_pool_pinned(bool)`，在 `src/server/route_b_inject.cpp` 的 `stmoe_dev_host_register(rp, rsz)` 成功后置 `true`。
  - 在 `src/backend/minigraph_exec.cpp` 中：(1) `sched.ram_pool_pinned()` 为 `true` 时，跳过 `scratch_dma`（Wave 0 及 `tl_extra_waves`）的 `g_pinned_scratch_h2d` 分配与 CPU `std::memcpy`，直接由已 pin RAM 池槽位发起异步 H2D DMA（未 pin 或 pin 失败时保留原 staging 兜底）；(2) 将 `exec_layer_burst_chain_buckets` 热路径的 7 处 `std::getenv` 缓存为 `static const`；(3) 在 `p3a_active && has_cpu_round` 且 `tl_extra_waves.empty()` 的混合层中，将 `p3a_dt->gf` 的 `flush_stage_host` + `ggml_backend_graph_compute_async` 提前到 CPU 轮建图之前（CPU 所需设备叶子的 D2H 已通过 `c.deferred_d2h` 延迟至提交后执行，无依赖冲突）。
  - **实测（`bench_p2_dsh5.py base8`，裸跑）**：`cli_rc=0, has_error=false`，`Done 5 steps in 70.0s`（`wall_s=76.7s`）；Decode Steps 1–5 **`49.6 / 55.3 / 43.5 / 48.2 / 43.8 t/s`**（Steps 1–4 较 `47.8 / 53.7 / 40.9 / 47.6 t/s` 全线提升）；Prefill Steps 3–5 `383.2 / 399.6 / 393.1 t/s`。
- **Step 4B（已落地 — A2 `p3a_miss` 重建耗时优化：去 512 KiB 预清零/降下限 + `seed_fusion_use_counts` 扁平化）**：
  - **根因探针（`STREAM_MOE_A2_DIAG=1` on `base8`，`T=4500` Decode 层）**：`hits=3526`，`misses=974 (21.6%)`，miss 总耗时 `83.41 ms`。其中 `cold=221`、`key_mismatch=753`（`build_id=711`、`ex=695`、`moe_out=469`、`arena=491`，仅 `build_id` 变化的 `build_only=7`，`other_key=35`，`stage_fail=0`）。失配几乎均源于 `llama.cpp` 真实整图重建（`ex`/`moe_out`/`arena` 指针真实变化），不可跳过重建；真正瓶颈在单次 miss 重建本身：
    - `M1_prepare_backing`：**`52.29 ms`（62.7%）**（`p50=27.7 us`、`p90=145.2 us`、`max=233.8 us`）— `512 KiB` 硬编码下限导致 221 次冷分配触发 Windows `VirtualAlloc` + 128 页缺页清零，753 次热 miss 每次无脑 `memset` 512 KiB；核对 `ggml.c` 确认 `ggml_init` / `ggml_new_graph_custom` / `ggml_new_tensor_impl` 均自初始化所分配对象。
    - `M4_tail_fix_store`：**`22.65 ms`（27.2%）**（`p50=24.2 us`、`p90=42.7 us`）— `seed_fusion_use_counts` 使用 `thread_local std::unordered_map`，MSVC STL 下每次 miss 反复批量堆分配与释放节点。
    - `M3_chain_fold`：`8.02 ms`（`p50=8.0 us`）；`M2_init_new_graph`：`0.45 ms`（`p50=0.4 us`）。
  - **修复（`src/backend/minigraph_exec.cpp`，`+103 / -23`）**：
    1. 将 `p3a_graph_cache_t` 的 `moe_backing` / `fold_backing` 改为无默认零初始化的 `raw_buf_t`（`std::unique_ptr<uint8_t[]>`），移除 `prepare_moe_backing` / `prepare_fold_backing` 的整块 `std::memset`，去掉 `512 KiB` / `256 KiB` 人为下限改按 `ggml_graph_overhead_custom(gf_cap, false) + (256|64) * ggml_tensor_overhead() + 4096u` 精确分配，并在 `ggml_new_graph_custom` 后仅防御性清零 `pgf->use_counts`（约 4 KiB，`< 0.2 us`）。
    2. 将 `seed_fusion_use_counts` 中的 `thread_local std::unordered_map` 替换为带代数戳的扁平开放定址哈希表 `local_use_map_t`（O(1) 复位、零堆分配）。
  - **实测（`bench_p2_dsh5.py base8`，两轮）**：`cli_rc=0, has_error=false`；Run 1 `Done 5 steps in 70.5s`（`wall_s=76.7s`，Decode 1–5 `47.3 / 53.0 / 40.5 / 47.7 / 45.0 t/s`）；Run 2 **`Done 5 steps in 69.5s`（`wall_s=76.2s`，Decode 1–5 `43.7 / 55.8 / 42.3 / 48.4 / 50.1 t/s`）**。
### 4.8 Candidate B（`s14:topk_moe_cuda -> s14:H2D(32768)`，`143.32 ms -> 5.08 ms`）— 已落地
- **根因（`[PLE_DIAG]` 探针 + `step2c_dsh5.sqlite`）**：
  - Decode 阶段（`n_tokens <= 4`）`moe_backend.cpp`（`set_inputs`）遇到 `matched.size() < 2 && combined.size() <= 128` 时跳过 `ple_cache::prefetch_rows_waves`，导致所有 Decode PLE 行 miss 均在 Graph #1 `cudaStreamSynchronize` 之后回退为 `ple_row_gather` 内的同步 Direct-IO。
  - `[PLE_DIAG]` 同时暴露了 `ple_cache.cpp` 的隐藏状态缺陷：Prefill 期间 `prefetch_prompt_waves` 会残留未消费完的 `cached_prompt_active_ = 1`（如 Step 1 prefill 后 `consumed=4/7`、Step 3 后 `0/2`），导致 `only_if_idle=true` 静默拦截了 100%（95/95）的 Decode 异步预取。
  - `[PLE_DIAG]` 亦确认 Steps 4–5 尖峰根因：缓存仅占用 8%（`used=213,279 / 2,669,102`，`evict=0`、`decay=0`、`deq=8–22 us`），裸跑下 Steps 4–5 同步 DIO 仅 `0.35–0.89 ms`（16–64 次 4 KB 随机 NVMe 读）；此前 nsys 下 `2.5–4.0 ms` 尖峰源于无 DRAM 缓存 NVMe（`Fanxiang S500PRO`）在 nsys 落盘竞争下的延迟抖动。
- **修复（Option A v2 — `src/backend/moe_backend.cpp` `+3 / -1`、`src/pool/ple_cache.cpp` `+19 / -1`，合计 `+22 / -2`）**：
  1. `src/backend/moe_backend.cpp`：对缓存模式（`!b.cache->is_direct_mode()`）移除 `matched.size() < 2 && combined.size() <= 128` 跳过条件，保留 `direct_mode_` 原行为不变，使 Decode 在 `set_inputs` 阶段即可发起异步 PLE 预取，与 Layer 0 GPU Graph #1（`~571 us`）并行隐藏 NVMe DIO。
  2. `src/pool/ple_cache.cpp`（`prefetch_rows_waves`）：对 `!direct_mode_ && total <= kAsyncDirectThreshold`（`128u`）在 `mutex_` 下增加 `< 1 us` 只读命中检查（全命中则直接返回 `true`、不唤醒 `prefetch_thread_`）；存在 miss 时以 `only_if_idle=false` 调用 `enqueue_cached_waves`，干净覆盖 Prefill 残留的 prompt 状态。
- **实测（`step2c_dsh5.sqlite` -> `optA_ple_dsh5.sqlite`，同参数 nsys 采集）**：
  - `s14:topk_moe_cuda -> s14:H2D(32768)`：**`143.32 ms` -> `5.08 ms`（`-138.24 ms`、`-96.5%`，`n=95 -> 96`）**；`min: 0.047 -> 0.033 ms`、**`p50: 0.940 -> 0.047 ms`（20×）**、**`p90: 3.539 -> 0.066 ms`（53.6×）**、**`max: 8.491 -> 0.261 ms`（32.5×）**。
  - 分步合计 / 均值：Step 1 `15.47 -> 1.19 ms`（`0.859 -> 0.070 ms`）、Step 2 `8.98 -> 0.83 ms`（`0.561 -> 0.052 ms`）、Step 3 `13.27 -> 1.13 ms`（`0.632 -> 0.051 ms`）、Step 4 `46.67 -> 0.87 ms`（`2.456 -> 0.046 ms`）、Step 5 `58.94 -> 1.07 ms`（`2.807 -> 0.048 ms`）。Graph #1 之前零新增停顿（`set_inputs` -> `cudaGraphLaunch` #1 = `44 us`，原 `61 us`）。
  - **裸跑 `bench_p2_dsh5.py base8`（2 轮，`cli_rc=0, has_error=false`）**：Run 1 `wall_s=77.6s`（Decode 3–5 `41.6 / 49.0 / 42.1 t/s`）；Run 2 **`wall_s=74.4s`（刷新最优，较 Step 4B `76.2–76.7s` 进一步下降）**，Prefill Steps 3–5 `396.4 / 394.9 / 388.7 t/s`，Decode Steps 3–5 `40.3 / 49.0 / 48.1 t/s`。
- **后续 Decode 空泡待办（基于 `optA_ple_dsh5.sqlite`：Decode GPU 忙碌 `6351.5 ms`，全流 `<50ms` 空泡 `1348.8 ms`）**：
  1. **新发现 #1（`s13:D2H(40) -> s14:H2D(16)`，`154.69 ms`，`n=91`，`p50=0.830 ms`，`p90=1.003 ms`，`max=24.482 ms`）**（另含 `#8 s13:D2H(40) -> s14:H2D(12)` `33.59 ms`，对应 `n_tokens` 重建）：`p50` 处 CUDA Runtime 追踪显示 14 次 `cudaStreamSynchronize` + `cudaStreamWaitEvent` 后存在 **`~691 us` 纯 CPU 空白**才进入 Main verify `set_inputs`。需先定位这 `~691 us` 在 `StreamMoE` 钩子还是上游 `llama.cpp` `llama_decode` 准备路径。
  2. **已知 #3（`s13:D2H(32768) -> s16:H2D(4)`，`152.91 ms` + 相关 `~98.9 ms`）**：带 grammar 的 CPU `common_sampler_sample` + 上游 `ctx_dft` 草稿步（`-bs` 被 grammar 禁用）。
  3. **Candidate A 剩余项（`s14:D2H(3104) -> s14:H2D(*)`，H2D `384/4/589824` 合计 `105.72 ms`，较优化前 `220.4 ms` 已减半）**：含 **Step 4C（A4 — 纯 GPU 层 `~9.7 us` Tier2 relay 开销，`~25 ms`）**（位于 `minigraph_exec.cpp`）。
  4. **CUDA Graph 发射与更新下限**：`s14:H2D(384) -> s14:quantize_q8_1`（`104.96 ms`，`n=2148`，`p50=28 us`，`cudaGraphLaunch` + 小块 H2D staging）与 `s14:H2D(32768) -> s14:k_bin_bcast`（`50.30 ms`，`n=575`，`cudaGraphInstantiate` / `cudaGraphExecUpdate` 长尾）。
  5. **PCIe RAM-miss 专家 DMA 长尾（`s15:H2D(860160) -> s14:H2D(4/2048)`，`46.45 ms`）**：驻留 RAM 专家的物理 PCIe 传输尾延迟。
### Step 4C（A4 — 只读 `GGML_TENSOR_FLAG_INPUT` 叶节点持久 `xfer` 槽位）— 已完成
- **根因**：在 `Qwen4-35B-A3B` 的每个纯 GPU 循环层（`30/40` 层）上，`rs_s_copy` 及伴随的只读 `GGML_TENSOR_FLAG_INPUT` 叶节点每次前向仅在 `set_inputs` 写入一次；但 `route_b_chain.cpp` 原先仅有 2 个按层覆写的 `xfer` 槽位（`TAIL` / `LAYER_FRONT`），导致 `shell_for` 按 `(p, dev_id, stage, layer)` 建键并在每层重复发出 `H2D(4) -> H2D(36) -> H2D(4)` relay（`s14:D2H(3104) -> s14:H2D(4)` 达 `n=987 / 33.94 ms`，Decode 期间 `<=512B` 微小 H2D 累计 `22,512` 次）。
- **新发现 #1 结案（只读剖析）**：拆解 `s13:D2H(40) -> s14:H2D(16/12)`（`n=94 / 188.28 ms`）：其中 `9` 次 `>= 5 ms` 长尾（`117.49 ms`，62.4%）为 `n_tokens` 图重建（`#1a`）+ 1 次上游 `output_reserve(4)` 的 `cudaFreeHost`/`cudaMallocHost`（`10.42 ms`）；其余 `85` 次稳态间隔（`70.78 ms`，`p50=0.795 ms`）中的 `~691 us` 纯 CPU 耗时 100% 位于上游 `third_party/llama.cpp`（`llama-context.cpp:2497` 至 `1986`），`StreamMoE` 钩子仅占 `< 1 us`。归类为上游 / `#1a` 结案。
- **修复（Option A — `src/backend/route_b_chain.cpp`，`+54 / -15`）**：
  1. 新增 `is_persistent_input_leaf(r)`（`GGML_OP_NONE`、`view_src == nullptr`、`GGML_TENSOR_FLAG_INPUT`、非 `OUTPUT`、且不在 `node_idx` 中）。
  2. `shell_for` 对持久化只读输入叶节点按 `(p, dev_id)` 跨层/跨阶段去重，仅在首次消费层生成 1 条 `g_relays`；若同一首次消费层先有 `TAIL` 后有 `LAYER_FRONT`，通过 `shell_relay_idx` 将该条 relay 提升至 `ROUTE_B_XFER_LAYER_FRONT`。
  3. 将 `plan.xfer` 扩展为 3 段布局，新增非覆写持久区 `[persist_base = stride[0] + stride[1] .. persist_base + align_up(persist_bytes)]`。
- **实测（`optA_ple_dsh5.sqlite` -> `step4c_a4_dsh5.sqlite`，同参数 nsys 采集）**：
  - `s14:D2H(3104) -> s14:H2D(4)`（全流空闲）：**`n=987 / 33.94 ms` -> `n=0 / 0.00 ms`（-100%）**。
  - Decode `s14` 微小 H2D（`<=512B`）：**`22,512` 次（DMA `38.27 ms`）-> `6,757` 次（DMA `9.40 ms`）（-15,755 次，-70.0%）**（`H2D(4)`：`5937 -> 205`、`-96.5%`；`H2D(32)`：`5000 -> 664`、`-86.7%`；`H2D(36)`：`2977 -> 102`、`-96.6%`）。
  - Decode 总跨度（busy + idle `<50ms`）：**`7809.6 ms` -> `7616.7 ms`（`-192.9 ms`，`-2.47%`）**。
  - 裸跑 `bench_p2_dsh5.py base8`（2 轮，`cli_rc=0, has_error=false`，KV cache 长度确定性一致 `15487 / 17606 / 19333`）：Run 1 `wall_s=76.8s`（Decode 3–5 `42.7 / 48.5 / 47.3 t/s`）；Run 2 `wall_s=77.1s`（Decode 3–5 `42.3 / 43.5 / 43.2 t/s`）。
