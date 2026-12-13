[English](DECODE_SCRATCH_SLOT_DMA.md) | [简体中文](DECODE_SCRATCH_SLOT_DMA.zh-CN.md)

# Decode 阶段主池尾部 Scratch SoA 槽抢先 DMA 设计

> **状态**：Phase 1 与 Phase 2 已实现并验证（`c0e7fd7`）；**P3-A** 已实现并验证（`249b5a3` + `patches/streammoe-macros.patch` 放行 Pascal CUDA Graph）；**P3-B** 暂缓按需评估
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

1. **Phase 1 — 控制面上传异步化与同步消除（`src/backend/minigraph_exec.cpp`）** *（已完成，`c0e7fd7`）*：
   - `direct_out == true` 时跳过 `t.acc` 的分配与清零。
   - 将小规模 decode `t.acc`（`<= 256 KiB`）的同步 `ggml_backend_tensor_memset` 改为在 `t.be` 流内通过 `g_pinned_zero` 有序异步清零（绕开 `cudaStreamPerThread` + `cudaStreamSynchronize`）。
   - 将逐张同步 `bucket_upload_leaf`（`tensor_write_host`）改为通过专用 pinned staging（`g_pinned_stage_h2d`）合并写入 `t.stage` 的连续区域，并在 `ggml_backend_graph_compute_async` 前用流内有序 `ggml_backend_tensor_set_async` 提交，把计算前 `3–5` 次硬同步降为 `0`。
   - 压缩主机端串行气泡（将 `route_b_relays()` 按层建立索引避免全表扫描；复用 `thread_local` 临时容器），Qwen4 DSH 28-step MTP decode 延迟从 `98.13` 降至 `90.53 ms/vf`（`-7.7%`）。
2. **Phase 2 — Decode 阶段主池尾部 Scratch SoA 槽抢先 DMA（`src/backend/scheduler.h/.cpp`、`src/backend/minigraph_exec.cpp`）** *（已完成，`c0e7fd7`）*：
   - 落地本文 §§2–5 完整设计（`n_total >= 32` 门槛 + 三重封顶、调度器/计算线程严格隔离、`pin_layer()` 复用、通过专用 `g_pinned_scratch_h2d` 逐列 `ggml_backend_tensor_set_async`、原子 `scratch_busy` RAII 守卫、`hw_profile_store` 门控、跳过 `record_compute_sample` 防污染）。
   - 增加整组全量常驻保护（`reg.n_slots >= g_total_experts` 时预留 `0` 个 scratch 槽，使 Qwen4 MTP `group 3` 恢复满额 `256/256` 槽位）以及按 `hw_profile` 自适应决定 `n_scratch` 预留（`should_reserve_decode_scratch_slots` 在 P100 PCIe 3.0 + 16 核 DDR4 上因 CPU 并行原地计算更优而自动关闭预留，恢复全部 `14,600` 常驻槽位）。
3. **Phase 3 — 固定拓扑 Decode 图持久化与原生 CUDA Graph 捕获** *（拆分为 P3-A + 暂缓的 P3-B）*：
   - **P3-A — 固定拓扑 Decode 图持久化与原生 CUDA Graph 捕获（覆盖纯 GPU + ~80% 混合层）** *（已完成，`249b5a3` + `patches/streammoe-macros.patch`）*：
     - **Batch 门槛与 Prefill 跳过（`n_t <= 8`）**：严格按 `n_t <= 8` 门槛触发（与 `MMVQ_MAX_BATCH_SIZE = 8` 及 Phase 2 对齐，覆盖常规 `n_t = 1` decode 与 `n_t = 2..8` MTP / 投机验证）。所有 `n_t > 8` 的 prefill 一律跳过 P3-A，继续走紧凑 token 子集 `build_mix_plan`（prefill 属计算密集型、每次 prompt 长度变化且若补齐到 `[w_cap, n_t]` 会放大中间显存与算力浪费）。极短 prefill（`n_t <= 8`）无需专门设置 `is_prefill` 标志：`ggml-cuda` 要求连续两次节点属性完全一致（`warmup_complete`）才会调用 `cudaStreamBeginCapture`，单次极短 prompt 零捕获税；若其图拓扑与后续 decode 不同，也会通过 `route_b_build_id()` 递增自动失效重建缓存条目。
     - **统一固定宽度 `w_cap` + `ids_slot = -1` 布局（同时覆盖纯 GPU 与 ~80% 混合层）**：在 P100 混合池（`CUDA0:8192,RAM:24576`）下约 `80.6%` 的 decode 层为 GPU+CPU 混合层；若只持久化 `single_dev_target` 纯 GPU 层，将有约 80% 的层吃不到图捕获。P3-A 将持久化的 GPU MoE 图统一固定为 `[w_cap, n_t]`（`w_cap = n_k(layer)`、`w3d->ne[2] = sp->n_slots + sp->n_scratch`、`tok_full == true`）：
       - **纯 GPU 层（`single_dev_target == true`）**：按单张融合图持久化 `[MoE(L) + Tail(L) + Head(L+1)]`（若 head 不可融合则为 `[MoE(L) + Tail(L)]`）对应的 `ggml_context` + `ggml_cgraph`，结果直写 `moe_out`。
       - **混合层（`GPU + CPU`）**：持久化两张独立固定拓扑的 GPU 图：
         1. **GPU `MoE(L)` 图**：固定 `[w_cap, n_t]` 尺寸并将结果直接写出到固定地址 `t.acc`（因 `n_active == n_t` 无需稀疏 `SET_ROWS` scatter，且直接覆写 fold 输出可省去 `t.acc` 预先清零）。分配给 CPU（或未来被裁剪）的槽位填 `ids_slot = -1`、`ids_exp = 0`（若走 host staging 权重则同步置 `weight = 0.0f`）：`ggml-cuda` 的 `mmvq.cu` 原生检查 `if (id < 0)` 并直接写 `0.0f` 返回，零 HBM2 权重读取、零乘加计算；CPU 侧 `build_mix_plan` 则原生忽略 `e < 0`。
         2. **稠密 `[Tail(L) + Head(L+1)]` 图**：待 CPU 算完 RAM 专家并归并写入 `moe_out` 后执行，当 `llama_context` 复用计算图（`res->can_reuse(gparams)`）时，`nodes[0]` 与 `plan_tail->tail` / `plan_head_next->head` 张量指针均保持不变，可直接复用持久化 `ggml_cgraph`。
     - **缓存键、Epoch 失效、`t.stage` 固定布局与 `uid` 安全规则**：
       - 按 `(layer, mode)` 缓存，一旦 `route_b_build_id()` 发生变化（每次 `layout_arena()` / 重建图递增）或 `subpool`、`dev_buf`、`w_cap`、`n_t`、`moe_out->data` 任意一项改变，立即原地失效替换——仅保留当前代次，避免不同 prompt 长度无限堆积旧图。
       - 冻结 `t.stage` 偏移（固定 `ids_slot` 偏移，并为未来 host 改写的 `weights` / `ids_exp` 预留可选固定偏移），步间仅通过 `g_pinned_stage_h2d` + `ggml_backend_tensor_set_async` 刷新缓冲区内容后提交 `ggml_backend_graph_compute_async`。
       - 在同一 `build_id` 内，除非能证明每个节点及所有 `src[j]`（`data`、`ne`、`nb`、`op_params`）步间严格不变，否则保持 `cgraph->uid = 0`，让 `ggml_cuda_graph_update_required` 安全检查 `Head(L+1)` 中 KV/position 元数据的潜在变化。
       - **后端通用性**：固定拓扑图复用与后端无关且对 Vulkan 安全（`ids_slot = -1` 已在 `c0e7fd7` 通过 RX 590 Vulkan0 冒烟验证）；CUDA Graph 捕获与回放由 `ggml-cuda` 透明自动接管。
     - **对后续动态路由 / Eq. 4 实验的兼容性**：按 `(layer, n_t)` 固定的 `w_cap` + `ids_slot = -1` + 可选固定 `t.stage` 权重槽，原生兼容分层静态 $k_l$ + Eq. 4 与动态 `top_p` 截断（$r(t) \in [k_{\min}, k_{\max}]$，取 `w_cap = k_max`）。
   - **P3-B — 暂缓：设备端 `dev_slot_table[L][E]` 查表 kernel** *（仅当 P3-A 落地实测后，确认每层 `host_image` 回传 + host 查表气泡仍占显著耗时，例如 > 10–15 ms/vf，再立项推进）*：
     - 在设备端维护一张按层组织的驻留映射表 `dev_slot_table[n_layer][n_expert]`（Qwen4 全量仅 `~41 KiB`），由调度器晋升/驱逐时同步更新（VRAM 命中存 `local_slot >= 0`，RAM miss 存 `-1`）。
     - 通过轻量 CUDA 查表 kernel 直接在设备端把 `selected_experts` 原地映射为 `ids_slot`（严格数学无损：GPU 经 `mmvq` 跳过 `-1`，CPU 仍照常计算 RAM miss；纯 VRAM 命中层可进一步免除 host 唤醒）。
     - **有损设备感知门控**（丢弃冷 RAM 专家）明确**不纳入本路线**：为保证科研对照的确定性与缓存状态无关的可复现性，当前保持关闭；未来若做探索，应直接落入该查表 kernel 并强制增加逐 token 核心保护底线（`rank < k_core` 或 $p_i \ge \tau_{\text{must}}$ 绝不丢弃）及仅喂原始未过滤路由结果的 `expert_stats` 遥测，以防调度器“饿死”。

### 6.3 构建与测量策略

- **无需先专门编译 `StreamMoE_dump_dbg` 跑改动前计时**：Phase 1 与 Phase 2 的硬同步根因已在源码级确认，且已有 [`QWEN4_35B_A3B_BENCHMARK.md`](QWEN4_35B_A3B_BENCHMARK.md) 的 `~98.3 ms/vf` 基线（况且当前 `dbg` 构建里 `STREAM_MOE_TMR` 仅按 `n_t == 1` 判定 decode，MTP `n_t = 4` 会误入 `*_pre` 桶）。
- **直接合入 Phase 1 + Phase 2 后统一编译**：空闲后一起实现 Phase 1 与 Phase 2（顺手把 `#ifdef STREAM_MOE_TEMP` 下 `STREAM_MOE_TMR` 的 decode 判定从 `n_t == 1` 放宽为 `n_t <= 8`，方便后续诊断 MTP），随后一次性执行 `.\build.bat llamalibs dual` 同步更新生产/转储/上游产物并跑回归与基准验证。
- **按需后置精准剖析**：只有在 Phase 1 + Phase 2 落地实测后、准备切入 Phase 3 之前需要微秒级细分账单时，再编一次 `StreamMoE_dump_dbg`（`STREAM_MOE_TMR=1`）或用 `nsys` 抓 timeline。

### 6.4 P3-A+ 命中热路径元数据缓存与主机调度消除（`H1–H9`）

在 P100（`CUDA0:8192,RAM:24576`，`temp=0`，`--spec-type draft-mtp`，`4c369ea`）开启 `STREAM_MOE_TMR=1` 实测了两套负载的精确瀑布账单（Workload A 短上下文三轮：`eval_dec = 81.67 ms/vf`；Workload B DSH 5 步 `14k–22k` 上下文：`eval_dec = 82.28 ms/vf`）：
- **GPU 计算**：`~50–53 ms/vf`（`gpu_fold_th_exec_dec 28.32 / 31.10`、`gpu_pure_sync_dec 9.13 / 9.64`、`head_dec 7.25 / 7.53`、`eval_tail_&_ple 4.61 / 5.05`）。
- **CPU MoE（与 GPU `MoE(L)` 并发重叠）**：`cpu_moe_dec = 13.56 / 13.88 ms/vf`（覆盖约 83% 混合层）。
- **路由 ID 回传（原 P3-B 目标）**：`router_read_dec = 0.47–0.48 ms/vf`（仅 `0.011 ms/层`），实锤 **P3-B 继续暂缓**。
- **主机侧准备与调度管理税（`~12–14 ms/vf`）**：`chain_rounds_dec = 4.42–4.52`、`gpu_fold_th_prep_dec = 3.57–3.63`、`relay_dec = 1.89–2.06`、`burst_host_self = 1.93–2.00`、`pin_dec = 2.15`（热态 DSH）。

为在不改任何数值语义的前提下跨全 MoE 架构彻底削掉主机端管理开销，按以下 9 项逐一优化：

1. **H1 — 延迟并消除 Tier-2 incoming relay 的主机同步（`skip_h2d_sync_dev`）**：在 `dispatch_tier2_incoming_relays` 中向 `dispatch_relay_batch(..., dev_name)` 传入 `skip_h2d_sync_dev = dev_name`，且仅在 P3-A 图查找/构建彻底成功后、紧邻提交 `t.gf` / `fentry.gf` 之前再发送 incoming relay（消除每 vf `40+` 次隐藏 `cudaStreamSynchronize` 同步屏障，同时确保 `g_pinned_h2d` 零竞争）。同步复用 `dispatch_relay_batch` 内部 `thread_local` 扁平容器。
2. **H2 — 将 Tier-2 融合判定与预过滤 relay 列表缓存进 `g_p3a_cache`**：按 `(chain_key, layer, next_layer, be)` 缓存 `p3a_tier2_meta_t`（由 `build_id`、`moe_out_same_dev`、`plan_tail`、`plan_head_next`、`graph_cap`、`base_nodes` 校验），预存 `tier2_fusion_check_t` 与静态 `incoming_relays` / `outgoing_relays` 列表；命中时跳过逐层 `is_segment_on_device`、`ggml_backend_supports_op`、`std::unordered_set` 分配与 `select_relays` 扫描。
3. **H3 — 将 MoE 闭包几何元数据缓存进 `g_p3a_cache`**：按 `(chain_key, layer)` 缓存 `p3a_closure_meta_t`（由 `build_id`、`ex` 校验），一次性预计算 `lsum`、`max_out`、`ids`、`d_out`、`d_in`、`ext_ref`、`n_per_slot`、`extra_per_active_f32`、`moe_out`、`moe_out_host`、`moe_out_contiguous`、`zero_safe`，消除每层 7 次线性 / $O(N^2)$ 扫描。
4. **H4 — 按 `ggml_backend_dev_t` 静态缓存 `SET_ROWS` 算子能力**：全局缓存 `ggml_backend_dev_supports_op(..., GGML_OP_SET_ROWS)`，消除每层 4 次临时 probe 张量创建与查询。
5. **H5 — 消除 `exec_layer_burst_chain_buckets` 中的 6 个每层 `unordered_map` 并惰性分配 `gf_cpu`**：将 `dev_targets`、`pool_bump`、`hw_dev_*` 合并为单个 `thread_local` 扁平向量；仅当 `has_cpu_round == true` 时才分配 `gf_cpu`（`n_t <= 8` 时容量 `512`）；复用 `thread_local` `dev_accs`/`accs`。
6. **H6 — 在 `exec_moe_closure`、`moe_exec_mul_mat_id` 与 `exec_dense_head` 中全量复用 `thread_local` 容器**：复用 `ids_host`、`ids_compact`、`keys`、`pins`、`layers`、`active_layers`、`executed_relays`，并在 `exec_dense_head` 中直接以 `const &` 传递 `plan->head` 避免拷贝。
7. **H7 — 将 `n_t` 纳入 `p3a_slot_id_t` 哈希键并内联 `uploads`**：在 `p3a_slot_id_t` 加入 `uint8_t n_t` 防止 MTP 验证步长变化触发频繁驱逐；在 `p3a_moe_entry_t` 中改用定长 `std::array<p3a_stage_upload_t, 16>`，使 `find_moe` 热路径做到零堆分配。
8. **H8 — `sched.register_pool_device_name` 快速幂等检查**：用轻量 `thread_local` `(sched, pool_mask)` 掩码跳过每层重复的设备名字符串查找与加锁。
9. **H9 — 直接在 `device_target_t` 持有 `acc_buf` / `acc_data`**：P3-A 命中路径完全跳过 `ggml_new_tensor_2d(ctx, ...)` 为 `t.acc` 分配图张量对象。

### 6.5 后续路线：显存池配额放宽测试与 Decode 自适应晋升阈值调优

对照本机 Strata（`strata-q4-lite 0.1.77` 在 P100 DSH 跑出 `54–60 t/s`：给到 `11.28 GiB` / `5,799` 显存专家槽 + `every 2 steps / 192 swaps / decay 0.92` 自适应换入达成 `94–97%` 命中率）：
- **Step A（显存池参数放宽实测）**：在 `P3-A+`（`H1–H9`）落地验证后，在 P100 上对 DSH 5 步重放扫测 `CUDA0:10240,RAM:24576` 与 `CUDA0:10752,RAM:24576`（同步监控 `nvidia-smi` 峰值显存确保 16 GiB 内安全余量），量化混合层比例下降与 `cpu_moe_dec` 收缩带来的净增速。
- **Step B（Decode 自适应晋升阈值调优与离线分析）**：结合 `src/backend/scheduler.cpp` 中 `maybe_promote_reactive` 的 `admit_margin`（当前 `1.12`）、晋升窗口周期与统计半衰期 `hl` 进行离线模拟 / 策略评估，形成下一阶段调优参数依据。

---

## 7. 落地后验证计划

代码实现并执行 `.\build.bat llamalibs dual` 同步构建后，按项目既有门禁完成验证：

1. **单元测试**：校验 `n_total < 32` 时 `n_scratch == 0`、三重封顶在不同 `S_exp` 下的计算结果、`scratch_busy` 并发抢占失败时的原地计算回退路径，以及 `slots_` / `dir_` 不被临时槽污染。
2. **数值与冒烟回归**：运行 `baseline_regression/run_baseline.bat`、`tools/run_export.js`（确认 Gemma 129-token prefill 满足 `>= 90%` token `cos >= 0.99`）以及混合池冒烟 `tools/smoke_cli.js`。
3. **Decode 性能对比**：在受限 `RAM + GPU` 混合池（带 `--cache-ram 0`）下实测 Qwen4-35B-A3B decode 耗时与混合执行同步占比，与 [`QWEN4_35B_A3B_BENCHMARK.md`](QWEN4_35B_A3B_BENCHMARK.md) 中的 `~98.3 ms/vf` 基线对比，并确认 `hw_profile.json` 校准曲线无异常漂移。
4. **P3-A 与 Pascal CUDA Graph 实测验证（2026-12-13，已完成）**：
   - **单测与 RX 590 Vulkan0 回归**：`.\build.bat test StreamMoE`（`check_tensor_data` 100 文件 0 违规，`8/8` 全部通过）与 `node tools/smoke_cli.js`（Vulkan0 + RAM 混合池，6.29s 通过，文本连贯）。
   - **数值一致性（OLMoE P100，`n=64`，`temp=0, top_k=1`）**：开关 `GGML_CUDA_DISABLE_GRAPHS=1` 在纯 GPU（`CUDA0:8192`）与混合池（`CUDA0:1536,RAM:8192`）下均实现 **`EXACT MATCH: True`**（逐字完全一致）。
   - **图捕获稳定性（`GGML_CUDA_GRAPH_DEBUG=1`，P100 Qwen4-35B-A3B）**：`disabling CUDA graphs: 0`；非 MTP `llama-cli` 进入稳态后 **0 reset / 0 update failed**（`143` 次 warmup complete）；MTP 模式下 `ctx_tgt` 全 41 层（`n_t = 4`）稳态 **0 reset / 0 update failed**（仅 `ctx_dft` 单层草稿模型随上游草稿步长切换每步 reset 2 次，属预期现象）。
   - **同二进制 P100 A/B 实测加速（`CUDA0:8192,RAM:24576`，对比 `GGML_CUDA_DISABLE_GRAPHS=1`）**：
     - `llama-cli`（`n_t = 1`，`c=4096`）：**`12.0 → 13.0 t/s`**（`83.3 → 76.9 ms/tok`，**`-6.4 ms/步` / `+8.3%`**）。
     - `llama-server` MTP（`n_t = 4`，Turn 2+3 去除 SSD stall）：**`82.18 → 77.47 ms/vf`**（**`-4.71 ms/vf` / `+6.1%`**）。*（注：不同轮次 Qwen4 server 间输出哈希变化系 `.stream_moe.est` 常驻专家状态漂移所致，关 CUDA Graph 同样变化，与 CUDA Graph 无关。）*
5. **P3-A+（`H1–H9`）实测验证与 `STREAM_MOE_TMR=1` 对比（2026-12-13，已完成）**：
   - **正确性门禁**：`.\build.bat test StreamMoE`（`check_tensor_data` 100 文件 0 违规、`8/8` 全部通过，耗时 `10.27s`）、`node tools/smoke_cli.js`（RX 590 `Vulkan0:5120,RAM:8192` `6.11s` 通过）与 OLMoE P100 对拍（`n=32`，`temp=0`，`seed=1`：纯 GPU `CUDA0:8192` 与混合池 `CUDA0:1536,RAM:8192` 下开关 `GGML_CUDA_DISABLE_GRAPHS=1` 均为 **`EXACT MATCH: True`**）。
   - **P100 `STREAM_MOE_TMR=1` 实测增速（`CUDA0:8192,RAM:24576`，对比 `4c369ea` 基线）**：
     - **Workload A（3-turn 短对话，`640` dec tok / `259.07` vf，`34.39 t/s`）**：`eval_dec` 从 **`81.67 → 69.84 ms/vf`（`-11.83 ms/vf` / `-14.5%`）**（其中 `gpu_fold_th_prep_dec 3.57 → 1.19`、`relay_dec 1.89 → 1.19`、`chain_rounds_dec 4.52 → 3.85`、`burst_host_self_est 2.00 → 1.36`、`head_dec 7.25 → 6.23`、`gpu_fold_th_exec_dec 28.32 → 25.62`）。
     - **Workload B（DSH 5 步 `14k–22k` 上下文，`1182` dec tok / `417.48` vf，`37.20 t/s` 对比 `37.02 t/s`）**：`eval_dec` 从 **`82.28 → 71.54 ms/vf`（`-10.74 ms/vf` / `-13.1%`）**，端到端 `wall ms/vf` 从 **`87.21 → 76.11 ms/vf`（`-11.10 ms/vf` / `-12.7%`）**（`gpu_fold_th_prep_dec 3.63 → 1.21`、`relay_dec 2.06 → 1.27`、`chain_rounds_dec 4.42 → 3.72`、`burst_host_self_est 1.93 → 1.41`、`head_dec 7.53 → 6.63`、`gpu_fold_th_exec_dec 31.10 → 28.59`；绝对 `t/s` 仅由 `37.02 → 37.20` 系跨重启运行 `.stream_moe.est` 命中差异导致 MTP 均值步长从 `3.23` 降为 `2.83 tok/vf`）。
6. **P100 显存池放宽扫测与 Decode 自适应晋升机制剖析（2026-12-13，已完成）**：
   - **`-c 32768 -b 2048 -ub 2048` 显存天花板**：在 16,384 MiB WDDM P100（空闲 `16,280 MiB`）下，`CUDA0:10240,RAM:24576` 在初始化阶段 `h_nextn_dev_alloc`（64 MiB）即报 OOM；`CUDA0:9216,RAM:24576`（`9,214 MiB` 专家池 / `4,618` 槽位）可启动服务，但在 Task 0 首个 `n_t = 2048` prefill ubatch 分配暂存图缓冲区时 OOM（`ggml-cuda.cu:650`）。
   - **改用 `-b 512 -ub 512` 释放预填充暂存区后完成宽池扫测（DSH 5 步重放，`STREAM_MOE_TMR=1`）**：
     - `CUDA0:8192`（`-b 2048 -ub 2048`，`4,104` 槽位）：prefill `281.50 t/s`，decode `37.20 t/s`（`2.83` tok/vf），`eval_dec = 71.54 ms/vf`，`wall = 76.11 ms/vf`，混合层 **`83.5%`**，`cpu_moe_dec = 12.61 ms/vf`，Step 4 `CUDA0` 命中率 `76.6%`。
     - `CUDA0:10240`（`-b 512 -ub 512`，`5,131` 槽位）：峰值显存 `15,027 MiB`（余量 `1,357 MiB`），prefill `251.72 t/s`，decode **`39.12 t/s`**（`2.92` tok/vf），`eval_dec = 68.61 ms/vf`，`wall = 74.71 ms/vf`，混合层 **`75.6%`**，`cpu_moe_dec = 8.33 ms/vf`，Step 4 `CUDA0` 命中率 **`83.1%`**。
     - `CUDA0:10752`（`-b 512 -ub 512`，`5,387` 槽位 / 占全模型 51.3%）：峰值显存 `15,536 MiB`（余量 `848 MiB`），prefill `255.24 t/s`，decode **`39.07 t/s`**（`2.87` tok/vf），`eval_dec = 68.21 ms/vf`，**`wall = 73.58 ms/vf`**，混合层 **`66.1%`**，`cpu_moe_dec = 6.89 ms/vf`，Step 4 `CUDA0` 命中率 **`86.0%`**（Step 5 `78.1%`）。
   - **结合 [`src/pool/expert_stats.cpp`](../src/pool/expert_stats.cpp) 与 [`src/backend/scheduler.cpp`](../src/backend/scheduler.cpp) 的自适应晋升诊断与调优方向**：
     - **为何 51.3% 显存容量下命中率仍停在 `78–86%`（混合层仍有 `66.1%`）**：`lfu_scores_` 采用长半衰期（`hl = 2048` token，`exp2(-n_t / 2048)`），启动时又被 `.stream_moe.est` 的全寿命计数初始化为 `64.0 * sc`，且 prefill 阶段（`counts[i]` 可达 `512..2048`）会向大量泛化专家灌入高额历史权重，使短暂 decode 窗口（`150–512` token）的热门专家难以快速翻盘。
     - **为何 `maybe_promote_reactive` 换入偏慢**：`admit_margin = 1.12` 叠加非多副本 VRAM victim 的 `miss_cost = 1.25` 惩罚形成等效 **`1.40x`** 准入门槛，且一遇到首个未过门槛的候选立即 `break;`（`scheduler.cpp:2154-2156`）并受限于全局 `MAX_REACTIVE_IF = 12` / 单层 `per_layer_cap = 8`，在 `~39 t/s` 高速 decode 下工作集切换速度跟不上（在 `n_t = 4` 验证步每层激活 `~20–24` 个去重专家，只要有 `1–3` 个 miss 就退回混合层）。
     - **后续调优抓手建议**：
       1. 为 VRAM 驻留打分引入独立短窗 decode 分数（如 `hl = 256..512` token，或对 `n_t >= 16` 的 prefill 贡献做 `counts[i] / sqrt(n_t)` 阻尼），把 `hl = 2048` / `.est` 保留给冷启动与 RAM/SSD 层。
       2. 将 decode 反应式晋升的 `admit_margin` 从 `1.12` 下调至 `1.03–1.05`（用适度冷却窗口替代静态 `1.40x` 门槛与一票 `break`）。
       3. 视设备异步 DMA 带宽放宽 decode 期 Path A 单步换入上限（`MAX_REACTIVE_IF` / `per_layer_cap`），加快上下文切换后的热点收敛速度。
7. **离线 C 策略扫测（`S0–S7`）与 P100 实机 Decode 自适应晋升（`S1e-throttled`）验证（2026-12-13，已完成）**：
   - **离线 C 模拟器扫测（`temp/sim_promo.c`，基于 28 步 `temp/qwen4_dsh_ids12130540.bin`，206,871 条记录，`.est` 热启）**：
     - **`CUDA0:8192`（`4,104` 槽位 / 39.1%）**：`S0`（`hl=2048, .est=64, m=1.12`）早期 420vf 命中 `75.2%` / 纯 GPU 层 `13.7%`（全 28 步 `85.0%` / `23.4%`）；`S1b`（`hl=256, prefill = counts/sqrt(n_t), .est=4, m=1.05`）升至 **`87.5%` / `30.2%`**（全 28 步 `91.1%` / `41.8%`）；**`S1e`**（`hl=512, prefill = counts/sqrt(n_t), m=1.05`）达 **`87.1%` / `29.4%`**（全 28 步 `90.6%` / `40.6%`）且换入更省（`14.0`/`6.0` vs `16.9`/`9.1` swaps/vf）。对比之下，Strata 周期批量重平衡（`S3a`, `P=2, B=192, d=0.92`）为 `87.7%` / `30.1%` 早期（全 28 步 `91.3%` / `40.1%`）但换入达 `26.1`/`18.9` swaps/vf；Belady Oracle（`S7c`）理论上界为 `90.7%` / `33.4%`（全 28 步 `95.9%` / `59.6%`）。
     - **`CUDA0:10752`（`5,387` 槽位 / 51.3%）**：`S0` 早期 `86.0%` / `25.3%`（全 28 步 `92.3%` / `41.4%`）；`S1b` 达 **`93.5%` / `46.5%`**（全 28 步 `95.4%` / `59.0%`）；**`S1e`** 达 **`93.4%` / `46.6%`**（全 28 步 `95.3%` / `58.5%`）且仅 `11.5`/`5.6` swaps/vf（距 Belady Oracle `94.9%` / `51.3%` 仅差约 `1.3 ms/vf`）。
   - **P100 实机 A/B 发现（`S1b` PCIe 争用 vs `S1e-throttled` 胜出方案）**：
     - **未限流 `S1b`（`hl=256, MAX_REACTIVE_IF=24, m=1.05` + Path A decode 驱逐）**：成功将混合层腰斩（`8G`: `83.5% → 52.6%`；`10.75G`: `66.1% → 28.1%`），**但**导致后台 H2D 换入暴增约 8.5 倍（`10.75G` `waste=10,360`），在 WDDM 拷贝队列争用下反而拖慢 `eval_dec`（`8G-A`: `69.84 → 70.64 ms/vf`；`10.75G`: `68.21 → 70.79 ms/vf`）。
     - **最终合入 **`S1e-throttled`**（[expert_stats.cpp](../src/pool/expert_stats.cpp) + [scheduler.cpp](../src/backend/scheduler.cpp)：`hl=512`、`prefill = 1/sqrt(n_t)`、`.est` 种子 `8.0`、`admit_margin=1.08`、`miss_cost=1.0/1.08`、`MAX_REACTIVE_IF=4`、`per_layer_cap=4`、去早退 `break` 改 `continue`、decode 满池跳过 Path A 投机性驱逐）**：
       - **`CUDA0:8192` Workload A（3-turn，`-ub 2048`）**：`eval_dec` 从 **`69.84 → 67.38 ms/vf`（`-2.46 ms/vf`）**、`wall` 从 **`71.82 → 69.40 ms/vf`（`34.39 → 35.00 t/s`）**、混合层从 **`84.6% → 51.3%`**、Turn 2/3 `CUDA0` 命中升至 **`92.0% / 91.0%`**。
       - **`CUDA0:8192` Workload B（DSH 5 步，`-ub 2048`）**：`eval_dec` 从 **`71.54 → 69.26 ms/vf`（`-2.28 ms/vf`）**、`wall` 从 **`76.11 → 74.46 ms/vf`（`37.20 → 37.97 t/s`）**、混合层从 **`83.5% → 52.1%`**、`cpu_moe_dec` 从 **`12.61 → 6.64 ms/vf`**、Step 4 `CUDA0` 命中从 **`76.6% → 87.5%`**。
       - **`CUDA0:10752` DSH 5 步（`-b 512 -ub 512`）**：混合层降至 **`26.2%`**（73.8% 纯 GPU 层）、Step 4 `CUDA0` 命中达 **`90.2%`**、`cpu_moe_dec` 降至 **`3.20 ms/vf`**、`chain_tail_dec` 从 **`46.77 → 45.42 ms/vf`**（`waste` 相比 `S1b` 砍半至 `5,140`），`eval_dec = 68.73 ms/vf`、`wall = 73.67 ms/vf`（`37.99 t/s`）。*（`10.75G` 在 `86%` 命中时 CPU 并行计算已能藏进 GPU 窗口，故收益主要落在更紧约束的 `8G` 池与更低混合层比例上。）*
   - **`S1e-throttled` 终态门禁**：`.\build.bat test StreamMoE`（`check_tensor_data` 100 文件 0 违规，`8/8` 全部通过，8.30s）、`node tools/smoke_cli.js`（6.13s PASS）以及 OLMoE P100 `EXACT MATCH: True`（纯 GPU 与混合池均一致）。
