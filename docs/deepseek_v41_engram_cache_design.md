# DeepSeek-V4.1-Flash Engram 本地缓存管理设计（面向 llama.cpp 单流推理）

> 适用场景：本地魔改 `llama.cpp`，单流顺序推理（无多请求并发，MoE 专家权重已池化），由**独立调度线程**全权管理 Engram 缓存，计算线程通过**无锁环形队列（SPSC Ring Buffer）**投递预取请求。

---

## 1. 底层前提：DeepSeek-V4.1-Flash Engram 寻址机制

Engram **不是**直接拿原始 Token 序列查权重表，而是经过确定性的**词表压缩 + 多头哈希**流水线：

1. **词表压缩（Tokenizer Compression）**：通过离线多对一映射表，将大小写、空白、重音等语义等价的 Token 规范化为压缩 ID（例如 `" The"` / `"the"` / `"THE"` 归一）。
2. **N-gram 后缀构造**：取当前 Token 及前 3 个压缩 Token ID，组成 **2-gram、3-gram、4-gram**。
3. **多头确定性哈希**：每组 N-gram 经 **8 个哈希头**（乘法哈希 + 异或混合后对各表行数取模）映射为物理行号。
4. **表规模与单步负载**：
   - 挂载位置：**Layer 1（Table 0）** 与 **Layer 14（Table 1）**（共 40 层中的 2 层）。
   - 每层查表行数：`3 (n-gram) × 8 (heads) = 24` 行；两层合计 **48 行 / Token**。
   - 单行大小：**264 B**（256 个 FP8 权重 + 8 个 1-byte scale），每 Token 总读取量约 **12.4 KiB**；完整表体积约 **188.8 GiB**（若采用 MXFP4 量化约减半）。

**关键设计结论**：
- **缓存 Key 必须用 `global_row_id`（`uint64_t`）**，而不是原始 Token 序列。整型哈希只需几纳秒，没必要缓存；按物理行号缓存还能自动合并不同 Token 序列压缩或碰撞后的重复行。
- `global_row_id` 编码示例：
  ```cpp
  // bit 63:      layer_idx (0 = Layer 1, 1 = Layer 14)
  // bit 58..62:  subtable_idx (0..23, 即 3种 n-gram × 8 heads)
  // bit 0..57:   row_idx (表内行号)
  inline uint64_t make_global_row_id(uint8_t layer_idx, uint8_t subtable_idx, uint64_t row_idx) {
      return (uint64_t(layer_idx & 0x1) << 63)
           | (uint64_t(subtable_idx & 0x1F) << 58)
           | (row_idx & ((1ULL << 58) - 1));
  }
  ```

---

## 2. 架构总览：单调度线程 + SPSC 无锁环形队列

因为没有多线程并发查表，**缓存内部完全不需要加锁，也不需要做分片（Sharding）**。所有 Hash Map 查找、频次更新、淘汰决策和后端 I/O 都由**唯一调度线程**串行完成，彻底消灭锁竞争。

```text
+--------------------+   SPSC Ring (PrefetchReq)   +------------------------+
|   Compute Thread   | --------------------------> |   Engram Scheduler     |
|  (llama.cpp 主流)  |                             |   (单线程独占缓存结构)   |
|                    | <-------------------------- |                        |
|  - 算 compressed ID|   SPSC Ring (ReadyResp)     | - Flat Hash Map (O(1)) |
|  - 推进 step_epoch |   或 atomic ready_epoch     | - Aging-LFU 频次桶      |
|  - 读 Slot Pool    |                             | - 固定 Slot Pool 写入   |
+--------------------+                             | - SSD/DRAM 异步预取     |
         |                                         +------------------------+
         | 只读 pool[slot_id]                                  |
         v                                                     | 覆盖写入已逐出槽位
+--------------------------------------------------------------+
|          Fixed-Size Slot Pool (连续对齐内存 / Pinned RAM)       |
|  [ 子池 0: Layer 1 (75%~80%配额) ] [ 子池 1: Layer 14 (20%~25%) ] |
+--------------------------------------------------------------+
```

### 为什么拆分两个子池（不对称配额）？
- **Layer 1（Table 0）** 的预取窗口极窄（只有 Layer 0 单个 Block 的计算时间），一旦缓存未命中并落盘读 SSD，极易阻塞计算流。
- **Layer 14（Table 1）** 有 13 个 Block 的计算时间做异步预取，完全能掩盖 DRAM 甚至 NVMe SSD 的随机读延迟。
- 因此建议将固定槽位池按 **75:25 或 80:20** 拆为两个独立子池（各自维护 Hash Map 和淘汰器），把稀缺的热内存优先留给 Layer 1。

---

## 3. 核心数据结构设计（零堆分配、缓存行友好）

### 3.1 定长槽位池（Fixed-size Slot Pool）
- 启动时一次性分配连续对齐内存（推荐 `posix_memalign` 或 `cudaHostAlloc` Pinned Memory，避免推理解析时的内存抖动）。
- 每行 264 B 建议按 **272 B 或 320 B**（64 字节缓存行对齐）作为 `ROW_STRIDE`，或采用 **SoA 拆分布局**（256 B 权重数组 + 8 B scale 数组分离存放），便于 AVX-512 / NEON / GPU 向量化读取。

### 3.2 槽位元数据数组（`SlotMeta[C]`）
与槽位下标 `slot_id`（`0 .. C-1`）一一对应，无需动态分配节点：

```cpp
constexpr uint32_t INVALID_SLOT = UINT32_MAX;

enum class SlotState : uint8_t {
    EMPTY = 0,
    LOADING,   // 正在从 SSD/DRAM 异步加载中
    READY      // 数据就绪，可供计算线程读取
};

struct SlotMeta {
    uint64_t key;            // 当前持有的 global_row_id（逐出时反向删 Hash Map 用）
    uint64_t pin_epoch;      // 被锁定到的推理步/层号；只要 pin_epoch > completed_epoch 就不可逐出
    uint32_t freq;           // 命中计数（带衰减）
    uint32_t prev_slot;      // 侵入式双向链表前驱（存 slot_id，省一半内存）
    uint32_t next_slot;      // 侵入式双向链表后继
    SlotState state;
};
```

> **核心修正（关于 Pin 保护与「逐出清零」）**：
> 1. **绝对不要把 `slot_id` 置 0 表示无效**：`0` 是合法槽位！应使用 `INVALID_SLOT = UINT32_MAX`，并在逐出时直接从 Hash Map 中删除旧 `key`，然后将该 `slot_id` **原地复用**给新 `key`。
> 2. **用 `pin_epoch` 替代显式 `unpin` 消息**：在单流顺序推理里，计算线程每消费完一个 Engram 层，只需把一个原子变量 `std::atomic<uint64_t> completed_epoch` 加 1（`memory_order_release`）。调度线程在逐出时只要检查 `meta[s].pin_epoch <= completed_epoch.load(acquire)`，即可确认该槽位已安全释放，**省去全部 `ReleaseReq` 队列通信开销**。

### 3.3 查找索引（Open-Addressing Flat Hash Map）
- 映射：`global_row_id (uint64_t) -> slot_id (uint32_t)`。
- 因为总槽位数 `C` 固定，启动时按 `2 × C`（向上取 2 的幂次）预分配开放寻址哈希表（线性探测 + 后移删除 Backward-Shift Deletion，避免墓碑累积）。
- 保证全程 **$O(1)$ 查找、插入、删除**，且无任何运行时扩容。

### 3.4 淘汰器：$O(1)$ Aging-LFU（频次桶 + 定期衰减）
相比最小堆（每次命中需 $O(\log C)$ 调整且需维护反向索引），**侵入式频次桶**在单线程下实现极简且严格 $O(1)$：

- 维护 `buckets[MAX_FREQ]`（每个桶存 `head_slot` / `tail_slot`）以及一个 `uint32_t min_freq`。
- **上限截断（Capping）**：`MAX_FREQ` 设为一个小常量即可（如 `64` 或 `256`）。频次达到上限后不再增长，这样 `buckets` 只是个极小的固定数组，无需动态哈希桶。
- **命中更新（$O(1)$）**：若 `freq < MAX_FREQ - 1`，将该 `slot_id` 从 `buckets[freq]` 链表摘下，挂到 `buckets[freq + 1]` 头部；若原 `min_freq` 桶变空，则 `min_freq++`。
- **定期衰减（Aging）**：每累计访问 `decay_interval` 次（例如 `4 × C` 次），线性扫描一遍 `SlotMeta[C]`，将所有槽位 `freq >>= 1` 并重挂到对应频次桶。
  - 这解决了纯 LFU 的**历史包袱问题**（旧对话的超高频 N-gram 会随时间自然衰减退场）。
  - 扫描 `SlotMeta` 只需遍历连续数组，几万个槽位耗时不到 1 毫秒，且可安排在 Layer 14 空闲窗口或两次请求间隙执行。
- **逐出选槽**：从 `buckets[min_freq]` 的**尾部**（同频次内最久未用，天然兼具 LRU 效果）向前找第一个满足 `pin_epoch <= completed_epoch` 的槽位；若当前桶内全部被 Pin，则顺延查找 `min_freq + 1`。

> **备选更简策略（S3-FIFO）**：如果你希望代码量再减半且完全免去 Aging 扫描，可以把淘汰器换成 **S3-FIFO**（10% Small FIFO 过滤一次性冷行 + 90% Main FIFO + 2-bit 访问计数），对 Zipf 分布的 N-gram 热点命中率通常与 Aging-LFU 持平甚至略优。

---

## 4. 环形队列协议与单步执行流水线

### 4.1 SPSC 环形队列消息体

```cpp
struct EngramReq {
    uint64_t step_epoch;          // 单调递增：每层的每次 Engram 访问分配唯一 epoch
    uint8_t  layer_idx;           // 0 = Layer 1, 1 = Layer 14
    uint8_t  num_rows;            // Decode 通常 24；Prefill 可按 chunk 打包或分批
    uint64_t row_ids[24];         // 本步所需的 global_row_id 列表
};

struct EngramResp {
    uint64_t step_epoch;
    uint8_t  layer_idx;
    uint32_t slot_ids[24];        // 返回给计算线程的槽位下标，保证已 READY 且已 Pin
};
```

### 4.2 推理单步时序（Decode 阶段）

1. **Token 刚确定（进入 Layer 0 前）**：
   - 计算线程根据当前 Token 与前 3 个压缩 Token ID，算出 Layer 1 的 24 个 `row_id` 和 Layer 14 的 24 个 `row_id`。
   - **优先投递 Layer 1 请求**（`epoch = E`），紧接着投递 Layer 14 请求（`epoch = E + 1`）进 SPSC 队列。
2. **计算线程跑 Layer 0 的同时，调度线程处理 Layer 1 请求**：
   - 遍历 24 个 `row_id`：
     - **Hit**：查 Hash Map 得 `slot_id`，置 `pin_epoch = E`，`freq++` 并挪桶。
     - **Miss**：向淘汰器申请空闲槽或逐出一个 `pin_epoch <= completed_epoch` 的槽位，删旧 Key、插新 Key、置 `pin_epoch = E`、`freq = 1`、`state = LOADING`。
   - 将所有 Miss 的行去重后，一次性批量提交给后端读取（DRAM `memcpy` 或 SSD `io_uring` 批量 `pread`），写完后置 `state = READY`，推入 `EngramResp` 队列。
3. **计算线程到达 Layer 1 Engram 节点**：
   - 从 `EngramResp` 队列取出 `slot_ids[24]`（若调度线程已提前完成则零等待）。
   - 直接按 `slot_ids` 从 `Slot Pool` 读取 24 行向量，完成 Gate 融合计算。
   - 更新 `completed_epoch.store(E, std::memory_order_release)`，自动解锁这 24 个槽位。
4. **计算线程跑 Layer 1 ~ 13 的同时**：
   - 调度线程有充足时间完成 Layer 14 请求（`epoch = E + 1`）的查表与 SSD/DRAM 预取，计算线程到达 Layer 14 时几乎必定零等待命中。

---

## 5. 本地 SSD 后端与 llama.cpp 落地注意事项

1. **SSD 4 KiB 页读放大问题**：
   - 单行只有 264 B，而 NVMe SSD 最小读粒度为 4 KiB（约 15~16 行）。
   - **开发初期推荐方案**：直接对 Engram 权重文件做 `pread`（走 OS Page Cache，不加 `O_DIRECT`），把你的 `Slot Pool` 当作 L1 显存/Pinned 内存热缓存，把操作系统剩余空闲内存自然当作 4 KiB 粒度的 L2 缓存，省心且能自动吸收邻近行预读。
   - **进阶零拷贝方案**：若主机内存吃紧、必须 `O_DIRECT` 绕过 Page Cache，则使用 `io_uring` 将一次 Miss 的多行（最多 24 行）批量提交，并用线程局部的 4 KiB 对齐中转缓冲读入后再拷贝所需的 264 B 进 `Slot Pool`。
2. **Prefill 长 Prompt 阶段的 Pin 容量保护**：
   - Decode 每次只占 24 个槽位，几乎不可能把池子 Pin 满；但 Prefill 一次处理几百上千个 Token 时，若一口气把整个 Prompt 的请求全塞进队列，可能瞬间 Pin 满整个槽位池导致死锁。
   - **防护规则**：Prefill 必须按小块（如 `chunk_size = 32` 或 `64` tokens）分批投递，确保在途（in-flight）被 Pin 的槽位总数严格小于子池容量 `C` 的 **50%**。
3. **与 llama.cpp 权重管理的边界**：
   - 将 Engram 权重表独立于 GGUF 主模型内存映射之外管理，避免与主干 MoE 专家池互相挤占虚拟内存或触发 OS 频繁换页。
   - 在 `llama_graph_compute` 调度前（构建/执行计算图前）触发 SPSC 预取，在自定义 `ggml_op_engram` 算子内阻塞等待对应 `step_epoch` 就绪并推进 `completed_epoch`。
