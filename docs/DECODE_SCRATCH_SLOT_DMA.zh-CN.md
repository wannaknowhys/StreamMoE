[English](DECODE_SCRATCH_SLOT_DMA.md) | [简体中文](DECODE_SCRATCH_SLOT_DMA.zh-CN.md)

# Decode 阶段主池尾部 Scratch SoA 槽抢先 DMA 设计

> **状态**：设计已定稿（待代码实现与验证）
> **适用范围**：Decode / 小 batch MoE 层（`n_t <= 8`），命中单一主 GPU 设备池且有少量 RAM miss（`1 <= k <= n_scratch`）的场景

---

## 1. 动机与基线

在 StreamMoE 的混合执行路径（`src/backend/minigraph_exec.cpp`）中，当 decode 或小 batch MoE 层（`n_t` 个激活 token）的大多数专家命中主 GPU 池（原本具备 `single_dev_target` 潜力），但仍有 `k` 个专家只驻留在 RAM 中时：

1. 常规混合执行必须把该层拆分成 GPU 与 CPU 两个子图（`single_dev_target == false`），破坏 Tier-2 `[MoE(L) + Tail(L)]` 整层融合。
2. 这 `k` 个 RAM miss 会引入额外的 host 同步、CPU 桶调度以及跨设备 scatter/归并开销（参照 [`QWEN4_35B_A3B_BENCHMARK.md`](QWEN4_35B_A3B_BENCHMARK.md)，Qwen4-35B-A3B decode 基线约 `~98.3 ms/vf`，其中混合执行长尾税占 `~15-20 ms/vf`）。
3. 另一方面，常规常驻晋升（`promote_expert_nine`）刻意受长半衰期 LFU（`src/pool/expert_stats.cpp` 中 `hl = 2048`）与 `admit_margin = 1.12` 约束，避免偶发性 decode miss 把稳态热门 VRAM 槽位换出。

**核心思路**：在主设备子池（device subpool）的 SoA 列内存**尾部**预留少量**临时（scratch）SoA 槽位**。当小 batch（`n_t <= 8`）出现 `1 <= k <= n_scratch` 个 RAM miss、且硬件代价模型判定“H2D DMA + GPU 计算”优于“CPU 原地计算 + 混合拆图开销”时，计算线程通过 `ggml_backend_tensor_set_async` 将这 `k` 个已 pin 的 RAM 专家异步拷贝进尾部临时 SoA 槽，直接在单次 GPU `MUL_MAT_ID` 内完成全层计算，保住 `single_dev_target == true` 且完全不污染调度器的常驻目录。

---

## 2. 尾部 Scratch SoA 槽存储与三重上限约束

### 2.1 同构 SoA 尾部拼接

每个设备子池 `subpool_t`（`src/backend/scheduler.h`）原本为调度器管理分配 `n_slots` 个槽位的 SoA 列内存（`[slot_begin, slot_begin + n_slots)`）。将每列分配长度从 `n_slots * col_stride` 扩展为 `(n_slots + n_scratch) * col_stride`：

- 常驻热点专家占据本地槽位索引 `[0, n_slots)`。
- 临时抢先 DMA 专家占据本地槽位索引 `[n_slots, n_slots + n_scratch)`。
- 两类专家共享同一组 SoA 列基址与 `col_stride`，因此 `exec_layer_burst_chain_buckets` 只需将 `w3d->ne[2]` 设为 `sp->n_slots + sp->n_scratch`，即可在一个 `MUL_MAT_ID` 算子内同时索引常驻与临时专家，无需拆图或跨设备归并。

仅在支持 GPU 执行的单 chunk 设备子池（或采用多 chunk 时的主 chunk）上分配 scratch 槽；CPU/RAM 子池固定 `n_scratch = 0`。

### 2.2 最小池门槛与三重上限

极小测试池或极度受限的子池不能因预留 scratch 而损失本就稀缺的常驻槽位：

1. **最小池门槛**：当 `n_total < 32`（例如单测或极小池只有 2、5 或 16 个专家槽位）时，`n_scratch = 0`（完全不预留，直接关闭该特性）。
2. **三重封顶**（当 `n_total >= 32` 时）：
   $$n_{\text{scratch}} = \min\!\left(K_{\max},\; \left\lfloor 0.05 \cdot n_{\text{total}} \right\rfloor,\; \left\lfloor \frac{32\text{ MiB}}{S_{\text{exp}}} \right\rfloor\right)$$
   其中：
   - $K_{\max} = 8$（限制单层 decode 值得抢先搬运的 miss 个数上限）；
   - $0.05 \cdot n_{\text{total}}$（百分比封顶：最多占该子池总槽位的 5%）；
   - $\lfloor 32\text{ MiB} / S_{\text{exp}} \rfloor$（绝对显存开销封顶：单子池临时区域不超过 32 MiB，其中 $S_{\text{exp}}$ 为单专家字节大小；若 $S_{\text{exp}} > 32\text{ MiB}$，则 `n_scratch = 0`）。

示例：
- Qwen4-35B-A3B（单专家 `~1.8 MiB`）的大显存池：$\lfloor 32 / 1.8 \rfloor = 17$，最终受 $K_{\max} = 8$ 限制，预留 8 个槽位（约 `14 MiB`）。
- DeepSeek（单专家 `~12.8 MiB`）：受 32 MiB 上限约束，最多预留 $\lfloor 32 / 12.8 \rfloor = 2$ 个槽位（约 `25.6 MiB`）。
- 极小测试池（`n_total = 2`、`5` 或 `16`）：因 `n_total < 32`，`n_scratch = 0`。

---

## 3. 所有权边界与 Pin 生命周期

### 3.1 调度线程与计算线程严格隔离

- **调度器（`expert_scheduler`：`slots_`、`dir_`、`alloc_or_evict`、`move_worker`）**：
  - 仅可见 `[slot_begin, slot_begin + n_slots)`。
  - 常驻槽位计数、驱逐打分、反应式晋升和前瞻预取完全不感知、不分配、不读写、也不驱逐 `[n_slots, n_slots + n_scratch)`。
- **计算线程（`src/backend/minigraph_exec.cpp` 中 `exec_layer_burst_chain_buckets`）**：
  - 是 `[n_slots, n_slots + n_scratch)` 的唯一写入者与使用者。
  - 直接将映射后的临时槽位号 `n_slots + j` 写入本层执行的局部映射表，绕过 `subpool_of_slot`（该函数仅索引调度器管理的全局常驻槽）。
  - 绝不把临时拷贝的 `(layer, expert)` 登记为 `dir_` 中的设备常驻副本。

### 3.2 复用既有 `pin_layer()` 源专家 Pin 机制

源专家位于 RAM 中，在异步 H2D 拷贝与 GPU 计算完成前必须保持 pinned：

- 现有层执行流在发图前已调用 `pin_layer()` 获取 `pins` 句柄（保证源 RAM 槽位 `refcount >= 1`），并严格在层末 `ggml_backend_synchronize(t.be)` 返回后才执行 `unpin`。
- Decode 尾部 scratch DMA **直接复用**这批 `pins` 句柄：从 `ggml_backend_tensor_set_async(...)` 到 `ggml_backend_graph_compute_async(...)` 再到 `ggml_backend_synchronize(t.be)` 的全过程均处于 `pin_layer()` 保护期内，调度器无法在 DMA 期间回收或覆写源 RAM 槽位。

---

## 4. 异步传输（`ggml_backend_tensor_set_async`）与并发安全

### 4.1 流内严格有序异步拷贝

每个需要抢先搬运的 RAM 专家按 SoA 列（例如 gate / up / down 各权重列）逐列拷贝到设备子池对应列偏移 `(n_slots + j) * col_stride`：

- 逐列调用 `ggml_backend_tensor_set_async(t.be, col_tensor, src_host_ptr, dst_byte_offset, col_bytes)`。
- **为什么选择 `ggml_backend_tensor_set_async`**：
  - **CUDA**（`ggml_backend_cuda_set_tensor_async`）：直接向 `cuda_ctx->stream()` 提交 `cudaMemcpyAsync(..., cudaMemcpyHostToDevice, cuda_ctx->stream())`。
  - **Vulkan**（`ggml_backend_vk_set_tensor_async`）：通过 `ggml_backend_vk_set_tensor_2d_async` 提交到同一 Vulkan 后端队列/命令缓冲区。
  - **零额外事件、无锁争用**：拷贝与随后的 `ggml_backend_graph_compute_async` 位于同一计算流/队列上，天然 FIFO 有序；GPU `MUL_MAT_ID` 执行时权重必已就绪，同时不与 `move_worker` 的异步 DMA 流/bounce buffer 产生任何资源竞争。

### 4.2 原子量 `scratch_busy` 保护与无阻塞回退

由于 `subpools_` 存放在 `std::vector<subpool_t>` 中（初始化扩容可能触发元素移动），不能把不可移动的 `std::atomic<bool>` 直接作为 `subpool_t` 的裸成员；应通过可移动封装（如 `std::unique_ptr<std::atomic<bool>>` 或按子池下标索引的并行数组）持有每个设备子池的并发标志：

- **非阻塞抢占**：`!scratch_busy->exchange(true, std::memory_order_acquire)`。
- **跨越 `synchronize` 的 RAII 生命周期**：守卫对象必须覆盖 `ggml_backend_tensor_set_async`、`ggml_backend_graph_compute_async` 以及 `ggml_backend_synchronize(t.be)` 全过程。
- **释放时机（`store(false, std::memory_order_release)`）**：**必须且只能在 `ggml_backend_synchronize(t.be)` 返回之后释放**（含同步清理后的早退/异常路径）。严禁在 `graph_compute_async` 刚入队后就释放标志，否则并发请求可能在首个 GPU 命令仍在读取尾部 scratch 槽位时就提前覆写。
- **抢不到直接退回原地计算**：若 `exchange(true)` 返回 `true`（说明当前子池 scratch 正在被另一路使用），**绝不自旋等待**，立刻无阻塞回退到常规混合执行路径（CPU 原地算 + GPU 协同）。

---

## 5. 触发门槛与 `hw_profile_store` / `expert_stats` 交互

### 5.1 四重准入条件（在 `build_mix_plan` 之前判定）

只有同时满足以下 4 个条件，才走 decode 尾部 scratch DMA 路径：

1. **小 batch 限制**：`n_t <= 8`（decode 或极短投机验证 batch）。
2. **拓扑集中性**：本层只有一个 GPU 目标子池存在常驻命中，其余全部缺失专家（`1 <= k <= sp->n_scratch`）均在 RAM 中，且没有其他非 RAM 设备池参与该层（确保触发后可直接达成 `single_dev_target == true`）。
3. **硬件代价模型门控（`hw_profile_store`）**：
   $$T_{\text{dma}}(k \cdot S_{\text{exp}}) + T_{\text{gpu}}(k, n_t) < T_{\text{cpu}}(k, n_t) + T_{\text{mixed\_overhead}}$$
   其中：
   - $T_{\text{dma}}(k \cdot S_{\text{exp}})$ 由 `hw_profile_store::predict_dma_ns(dev, k * S_exp)` 预测（反映实测 PCIe H2D 带宽与 `50 us` 固定底噪）；
   - $T_{\text{gpu}}(k, n_t)$ 与 $T_{\text{cpu}}(k, n_t)$ 取自 `hw_profile_store::predict_expert_work_ns_unlocked(...)` 对应耗时预测；
   - $T_{\text{mixed\_overhead}} \approx 0.35\text{ ms}$ 代表一旦拆成混合执行就不可避免的跨设备同步、CPU 桶派发与 `[MoE + Tail]` 融合中断开销。
4. **并发原子锁抢占成功**：`!sp->scratch_busy->exchange(true, std::memory_order_acquire)`。

任意条件不满足时，无缝走既有 `build_mix_plan` 分流逻辑。

### 5.2 与 `expert_stats`（`lfu_scores_`，`hl = 2048`）完全正交

- Decode 尾部 scratch DMA 是纯粹的**短时执行搬运优化**。
- 它**不改变** `expert_stats_tracker` 的流量统计更新逻辑（`lfu_scores_` 的 `hl = 2048` 衰减、`adaptive_scores_` 的 `hl ≈ 64`、`ema_scores_`、`markov_counts_` 照常按激活记录），也**不会**把临时搬入的专家登记进 `dir_`。
- 设备 VRAM 的稳态常驻与淘汰依然完全由 `alloc_or_evict`、`maybe_promote_reactive` 和 `maybe_prefetch_ahead` 决定。

### 5.3 防性能画像污染规则（关键）

只要某层走了 decode scratch-slot DMA 路径，**必须跳过该层的 `sched.record_compute_sample(...)` 采样记录**。

原因在于 `ggml_backend_tensor_set_async` 与 `ggml_backend_graph_compute_async` 处于同一个后端流内，层末记录的 `dev_wall_ns`（`sync_t1 - submit_t0`）会将这 `k` 个专家的 H2D 拷贝耗时一并算入设备端挂钟时间。若把这段含拷贝的时间喂给 `hw_profile_store::record_compute`，会严重拉高 `compute_ns_per_tok_mb` 与 `base_overhead_ns`，进而误导 `optimal_dev_work_share` 和后续所有层的设备/CPU 分流决策。

---

## 6. Decode 同步/图开销拆解与分阶段实施顺序

### 6.1 每层固定开销拆解（`~45–50 ms/vf`）

按 Qwen4-35B-A3B（`40` 主层 + `3` MTP 层 = `43` 层）计算，[`QWEN4_35B_A3B_BENCHMARK.md`](QWEN4_35B_A3B_BENCHMARK.md) §10.3 中的 `~45–50 ms/vf` 固定调度与主机同步开销折合 **每层 ~1.05–1.16 ms**。结合 `src/backend/minigraph_exec.cpp` 与 `third_party/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu` 源码，可直接定位出三块根因开销：

1. **每层隐藏 `4–7` 次同步 `cudaStreamSynchronize`（合计 `~180–300 次/vf`）**：
   - 上游 CUDA buffer 的同步接口（`ggml_backend_cuda_buffer_memset_tensor`、`ggml_backend_cuda_buffer_set_tensor`、`ggml_backend_cuda_buffer_get_tensor`）每次调用都会触发 `cudaStreamSynchronize(cudaStreamPerThread)`。
   - 即使 100% VRAM 命中、零 CPU 回合，单层仍包含：
     - **回传 `top_k` 路由 IDs**：`host_image` 调用 `ggml_backend_tensor_get_async` + `ggml_backend_synchronize(be)`（`+1` 次硬同步，并触发 GPU 空转气泡）。
     - **同步清零 `t.acc`**：CUDA 无 `arena_map`，`minigraph_exec.cpp` 会调用 `ggml_backend_tensor_memset(t.acc, 0, 0, acc_bytes)`；且 `direct_out == true` 时 `!direct_out && single_dev_target && ...` 会落入 `else` 分支白清一次（`+1` 次硬同步）。
     - **控制面小索引张量同步上传**：`bucket_upload_leaf` 走的是同步 `tensor_write_host`（`ggml_backend_tensor_set`），每层 GPU 轮次连续调用 `1–4` 次（`ids_leaf`，以及非 `tok_full`/`cell_full`/`direct_out` 时的 `cur` gather 索引、路由权重 gather 索引、`SET_ROWS` scatter 索引）（`+1` 到 `+4` 次硬同步）。
     - **层末同步与 Tier-2 断图回退**：层末 `ggml_backend_synchronize(t.be)`（`+1` 次硬同步）；一旦因混合计算打破 Tier-2 融合，紧接着的 `exec_fused_tail_and_head` $\to$ `run_dense_subgraph` $\to$ `ggml_backend_graph_compute` 又多出 `+1` 次硬同步。
2. **CUDA Graph 命中率为 0% 且附带无效检查税**：
   - 上游 `ggml-cuda.cu` 以 `cgraph->nodes[0]` 指针为 key（`ggml_cuda_graph_get_key`），要求连续两次提交所有节点 `data`/`ne`/`nb` 完全一致才捕获图（`ggml_cuda_graph_update_required`）。
   - 当前每层都在临时 `ctx` 重新 `ggml_new_graph_custom` + `ggml_new_tensor_*` 构图，每层都在换 `nodes[0]`，不仅退化为每步 `~1,200+` 次逐 kernel 发射（`43 层 * ~30 ops`），每次提交还要空跑 `ggml_cuda_graph_check_compability` 与逐节点 `memcpy`/`memcmp`。
3. **GPU 空转气泡内的 CPU 串行开销**：
   - 在 `host_image` 同步拉回路由结果到 `ggml_backend_graph_compute_async` 提交之间，GPU 空等 CPU 串行执行 `pin_layer`、`build_mix_plan`、局部 `std::vector`/`unordered_map`/`unordered_set` 分配、`select_relays` 线性扫描 `route_b_relays()` 以及上述同步 `bucket_upload_leaf`。

### 6.2 分阶段实施顺序

1. **Phase 1 — 控制面上传异步化与同步消除（`src/backend/minigraph_exec.cpp`）** *（改动面最小、风险最低，也是 Phase 2 的前置基础）*：
   - `direct_out == true` 时跳过 `t.acc` 的分配与清零。
   - 将小规模 decode `t.acc` 的同步 `ggml_backend_tensor_memset` 改为在 `t.be` 流内有序异步清零（绕开 `cudaStreamPerThread` + `cudaStreamSynchronize`）。
   - 将逐张同步 `bucket_upload_leaf`（`tensor_write_host`）改为通过 pinned staging（`g_pinned_h2d`）合并写入 `t.stage` 的连续区域，并在 `ggml_backend_graph_compute_async` 前用单次/批 `ggml_backend_tensor_set_async` 流内有序提交，把计算前 `3–5` 次硬同步直接降为 `0`。
   - 压缩主机端串行气泡（将 `route_b_relays()` 按层建立索引避免全表扫描；复用 `thread_local` 临时容器）。
2. **Phase 2 — Decode 阶段主池尾部 Scratch SoA 槽抢先 DMA（`src/backend/scheduler.h/.cpp`、`src/backend/minigraph_exec.cpp`）** *（直接建立在 Phase 1 异步提交流之上）*：
   - 落地本文 §§2–5 完整设计（`n_total >= 32` 门槛 + 三重封顶、调度器/计算线程严格隔离、`pin_layer()` 复用、逐列 `ggml_backend_tensor_set_async`、原子 `scratch_busy` RAII 守卫、`hw_profile_store` 门控、跳过 `record_compute_sample` 防污染）。
   - 拉满 `single_dev_target == true` 与 Tier-2 `[MoE(L) + Tail(L) + Head(L+1)]` 融合率，同时消灭 `~15–20 ms/vf` 混合 CPU 长尾税与 `exec_fused_tail_and_head` 额外同步，使 GPU 单层收敛到 **1 次 `host_image` 同步 + 1 次异步整块提交**。
3. **Phase 3 — 固定拓扑 Decode 图复用与原生 CUDA Graph 捕获** *（中长期性能天花板）*：
   - 针对稳态 decode 形状（如 `n_t = 1` 或 MTP `n_t = 4`），按 `(layer, n_t)` 持久化 `ggml_context` + `ggml_cgraph`，固定 `w3d->ne[2] = n_slots + n_scratch` 以及 `stage`/`arena` 偏移和 `ggml_tensor*` 节点地址。
   - 步间仅通过 `ggml_backend_tensor_set_async` 刷新缓冲区内容（`ids_slot` 与 scratch 权重），不改动任何张量地址与形状，从而接通 `ggml-cuda` 对 `[MoE(L) + Tail(L) + Head(L+1)]` 的原生 CUDA Graph 捕获与回放（把每步 `~1,200+` 次 kernel launch 压缩到 `~43` 次 `cudaGraphLaunch`）。

### 6.3 构建与测量策略

- **无需先专门编译 `StreamMoE_dump_dbg` 跑改动前计时**：Phase 1 与 Phase 2 的硬同步根因已在源码级确认，且已有 [`QWEN4_35B_A3B_BENCHMARK.md`](QWEN4_35B_A3B_BENCHMARK.md) 的 `~98.3 ms/vf` 基线（况且当前 `dbg` 构建里 `STREAM_MOE_TMR` 仅按 `n_t == 1` 判定 decode，MTP `n_t = 4` 会误入 `*_pre` 桶）。
- **直接合入 Phase 1 + Phase 2 后统一编译**：空闲后一起实现 Phase 1 与 Phase 2（顺手把 `#ifdef STREAM_MOE_TEMP` 下 `STREAM_MOE_TMR` 的 decode 判定从 `n_t == 1` 放宽为 `n_t <= 8`，方便后续诊断 MTP），随后一次性执行 `.\build.bat llamalibs dual` 同步更新生产/转储/上游产物并跑回归与基准验证。
- **按需后置精准剖析**：只有在 Phase 1 + Phase 2 落地实测后、准备切入 Phase 3 之前需要微秒级细分账单时，再编一次 `StreamMoE_dump_dbg`（`STREAM_MOE_TMR=1`）或用 `nsys` 抓 timeline。

---

## 7. 落地后验证计划

代码实现并执行 `.\build.bat llamalibs dual` 同步构建后，按项目既有门禁完成验证：

1. **单元测试**：校验 `n_total < 32` 时 `n_scratch == 0`、三重封顶在不同 `S_exp` 下的计算结果、`scratch_busy` 并发抢占失败时的原地计算回退路径，以及 `slots_` / `dir_` 不被临时槽污染。
2. **数值与冒烟回归**：运行 `baseline_regression/run_baseline.bat`、`tools/run_export.js`（确认 Gemma 129-token prefill 满足 `>= 90%` token `cos >= 0.99`）以及混合池冒烟 `tools/smoke_cli.js`。
3. **Decode 性能对比**：在受限 `RAM + GPU` 混合池（带 `--cache-ram 0`）下实测 Qwen4-35B-A3B decode 耗时与混合执行同步占比，与 [`QWEN4_35B_A3B_BENCHMARK.md`](QWEN4_35B_A3B_BENCHMARK.md) 中的 `~98.3 ms/vf` 基线对比，并确认 `hw_profile.json` 校准曲线无异常漂移。
