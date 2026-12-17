# Prefill 借槽优化与先验-BBR 自适应专家搬运设计

> 状态：设计稿（基于 `main @ 10aa400` 实测与 `nsys` 稳态剖析）
> 关联代码：`src/backend/scheduler.{h,cpp}`、`src/backend/route_b_chain.{h,cpp}`、`src/backend/minigraph_exec.cpp`
> 相关备忘：`docs/TODO.md` §7.3（C2 细拆 `token_embd:RAM + output.weight:CUDA0`）

---

## 1. 背景与实测基线

在 Tesla P100-16GB (`16,287 MiB`) 运行 `Qwen4-35B-A3B-UD-Q4_K_XL`（`-c 32768 -b 2048 -ub 2048 --ple-cache 256 --spec-type draft-mtp`，`C1:CUDA0,C2:CUDA0`）时，合入 `REG_MOE_EXEC`（`10aa400`）后已可在不 OOM 的前提下将 CUDA0 专家池推到 **`11.5 GiB`（`CUDA0:11776`，峰值 `16,221 MiB`）**。

但对 `CUDA0:11776` 稳态 Prefill（`t = 22s..40s`，18.0 s 窗口）进行 `nsys`（`cupti129`）剖析后，暴露出三大结构性损耗：

| 现象 | 实测数据（`10aa400`, `CUDA0:11776`） | 根因定位 |
| :--- | :--- | :--- |
| **借槽浪费 2.6× 专家槽位** | 借 `1,428.8 MiB` 消耗 **`1,848 / 5,879` 槽（`31.4%`）**，约 **`2.25 GiB`** 显存空置 | `scheduler.cpp:3419, 3467` 仅从 SoA 最后一列 `last_col_stride()` 尾部切分，`col0(gate)` 与 `col1(up)` 同段尾部完全闲置 |
| **GPU 纯气泡高达 33.5%** | 18 s 内 GPU 纯空闲 **`6,036.5 ms (33.5%)`**，算力空闲 **`7,274.9 ms (40.4%)`**；PCIe H2D 带宽 `11.51 GB/s` 但 **90.6% 时间闲置** | 两大停顿：① Router 后等待 pin/搬运（`2,497.8 ms / 13.9%`）；② GPU MoE 后等待 CPU MoE 收尾（`1,862.0 ms / 10.3%`，单层最长 `143.4 ms`） |
| **Decode 优化负干扰 Prefill** | 稳态 Prefill 出现 **`4.20 GB` D2H（`446 ms`）**；长 prompt `ub=2048` 实际占比仅 `CUDA0 66.8% : RAM 26.1%`（最优算力比约 `87% : 13%`） | `bbr_promo_cc` 状态跨模式串味、`maybe_clean_copy_vram()` 抢占 `stream 15`、`t_layer_ns` EMA 滞后、`active_present_` 门控与 `eff_r_gpu = 1.0` 硬编码 |

本设计从三个正交模块彻底解决上述问题：
1. **同 Subpool 多列对称借槽 + 槽位感知规划**（直接回收 `+1,100` GPU 专家槽 / `~2.2 GiB` 缓存）；
2. **借槽前 D2D 内部热专家紧缩 + 按 `next_n_tok` 与常规淘汰完全一致的 D2H/丢弃判定**；
3. **先验 `n_tok` 前馈 + 隔离 BBR 反馈的统一搬运控制律**。

---

## 2. 模块一：同 Subpool 多列对称借槽与槽位感知规划

### 2.1 内存布局现状

`expert_scheduler::subpool_t` 在单块连续设备缓冲 `dev_buf` 中采用 **SoA（Structure-of-Arrays）按列连续排布**：

```text
dev_buf (total_bytes):
├── col 0 (gate): [ slot 0 .. active_slots-1 | borrowed_tail | n_scratch ]  stride = s0 (576~704 KB)
├── col 1 (up)  : [ slot 0 .. active_slots-1 | borrowed_tail | n_scratch ]  stride = s1 (576~704 KB)
└── col 2 (down): [ slot 0 .. active_slots-1 | borrowed_tail | n_scratch ]  stride = s2 (704~840 KB)
```

每条列的物理容量为 `(n_slots + n_scratch) * c.stride`，列偏移为 `c.off`。当某个 subpool 缩减 `borrowed_slots = k`（即 `active_slots = n_slots - k`）时，**全部 `M` 列（2 列或 3 列）的尾部 `[active_slots, n_slots + n_scratch)` 同时变得不可被专家访问**，可借总字节数为：

$$\text{avail\_bytes}(sp, k) = (k + n_{\text{scratch}}) \sum_{c=0}^{M-1} c.\text{stride} = (k + n_{\text{scratch}}) \cdot sp.\text{expert\_size}$$

当前实现只使用了最后一列 `cols.back()`，利用率仅 $s_{M-1} / \sum s_c \approx 36\%\text{–}38\%$。

### 2.2 档 A：多列对称尾部分配（零 Kernel 改动）

将 `process_borrow_cmd()` 的规划粒度从 **subpool 级** 下沉到 **`(subpool, col)` 列尾槽位级**：

1. **候选列尾状态**：为每个候选 subpool `sp` 维护每列已用字节 `col_used[c]`（`c = 0..M-1`），该 subpool 当前实际需要退让的槽位数由最深一列决定（木桶公式）：
   $$k_{\text{evict}}(sp) = \max_{0 \le c < M} \max\left(0,\; \left\lceil \frac{\text{col\_used}[c]}{c.\text{stride}} \right\rceil - n_{\text{scratch}}\right)$$
2. **贪心最平衡装箱（Largest-First Min-Delta-Evict）**：
   - 将所有非零请求 `region_sizes[r]`（`align_up_4k` 后）按从大到小排序；
   - 对每个 region `r`，遍历所有 `(sp, c)`，筛选满足 `col_used[c] + sz <= (max_evict + n_scratch) * c.stride` 且增量 `delta_evict` 不超 `max_total_evict` 的候选；
   - **打分优先级**：
     1. 优先选择 **`delta_evict == 0`**（免费塞进已被其他列拉开的“影子空闲列尾”！）；
     2. 其次选择 `delta_evict` 最小；
     3. 同 `delta_evict` 下优先选择剩余容量占比最大（跨 subpool 均衡）的 `(sp, c)`。
3. **返回地址与安全不变量**：
   - 授予地址位于该列尾段内部：
     $$\text{base\_off} = c.\text{off} + (n_{\text{slots}} + n_{\text{scratch}}) \cdot c.\text{stride} - \text{col\_used\_after}[c]$$
   - 强不变量（单测与运行期断言）：
     - `base_off >= c.off + active_slots * c.stride`（绝不侵入保留区 `[0, active_slots)`）；
     - `base_off + sz <= c.off + (n_slots + n_scratch) * c.stride`（绝不越界到下一列）；
     - 同一 `(sp, c)` 内各 region 严格互不重叠，且每个 region 仍为单段连续设备地址，`route_b_chain` 与 `minigraph_exec` 无需改动任何算子或指针语义。

**预期收益（`Qwen4-35B-A3B`, `CUDA0:11776`, `-ub 2048`）**：
- `1,428.8 MiB` 的 6 个 region（`592 + 350 + 250 + 150 + 70 + 16 MiB`）对称落入 2–3 个 subpool 的 3 列尾部；
- 借槽槽位从 **`1,848` 槽（`31.4%`）** 降至 **`~720–780` 槽（`12.2%–13.3%`）**，凭空还回 **`+1,070` 个常驻 GPU 专家槽（`~2.15 GiB`）**。

### 2.3 档 B：大 Region 槽位感知切分（可选增强）

在档 A 下，单块最大的 `REG_MOE_EXEC`（`~592 MiB`）会单独把某 1 列拉深约 `~840` 槽，若其他 5 个 region 合计不足以填平同 subpool 另两列的影子尾段，会产生少量列间不平衡。

可在档 A 落地并验证后再视需要启用档 B：
- 将 `REG_MOE_EXEC` 拆为两个自然边界的独立子 region：`REG_MOE_ACC`（激活/累加器，约 `~120–160 MiB`）与 `REG_MOE_BUMP`（中间临时缓冲，约 `~430–470 MiB`），或按 `route_b_chain` 中各张量的 `tensor_alloc` 直接向 scheduler 申请多段小 region（slot-aware bin packing）；
- 拆完后单块上限压到 `< 450 MiB`，3 列尾深偏差 `< 5%`，总借槽损耗逼近理论下界 **`~680` 槽（`11.5%`）**。

---

## 3. 模块二：借槽前腾挪（D2D 紧缩）与按 `next_n_tok` 统一的淘汰判定

### 3.1 设计原则：淘汰口径唯一性

借槽本质上是**一次性批量收缩设备缓存容量**（从 `n_slots` 缩至 `active_slots`），其被挤出专家的去留（保留在设备内 vs 写回 RAM vs 丢弃回 SSD）**必须与 `alloc_or_evict()` 走完全一致的边际价值与副本判定逻辑**，禁止在 `process_borrow_cmd()` 里另起一套硬编码规则。

接口同步扩展，将即将执行的微批大小 `next_n_tok`（即马上要来的 `ub`）传入借槽请求：
```cpp
bool borrow_device_regions(const char* dev_name,
                           const size_t region_sizes[kBorrowRegionCount],
                           uint32_t max_pct,
                           uint32_t next_n_tok, // 即将执行的 ub，驱动统一价值与 D2H/丢弃判定
                           borrowed_region_grant_t out_grants[kBorrowRegionCount],
                           borrow_summary_t* out_summary = nullptr);
```

### 3.2 Phase 2 两步腾挪流程

在 Phase 1 锁定 `sp.active_slots = sp.n_slots - k_evict`（阻断任何新分配/预取进入尾部 `[active_slots, n_slots)`）并排空尾部 in-flight IO/DMA/pin 后，对每个有借槽的 subpool 执行两步腾挪：

#### Step 1：设备内 D2D 热专家紧缩重排（最优先、最快）

1. 收集尾部区间 `[b_lo, b_hi)` 内全部 `SLOT_READY && refcount == 0` 的专家，调用统一价值函数计算其在 **`b_eff = next_n_tok`** 下的边际价值 `val_tail = eval_slot_value(L, e, pool, next_n_tok)`，按 `val_tail` **降序**排列。
2. 收集保留区间 `[slot_begin, b_lo)` 内的可用落点：
   - 优先全部 `SLOT_EMPTY` 空槽（价值记为 `0.0`）；
   - 其次按 `eval_slot_value(..., next_n_tok)` **升序**取最冷的 `SLOT_READY && refcount == 0` 受害者槽。
3. 逐一配对：只要 `val_tail > val_head * d2d_margin`（空槽时恒成立，非空槽时 `d2d_margin` 可取 `1.05` 防抖动）：
   - 通过设备内异步 D2D 拷贝（`cudaMemcpyAsync(..., cudaMemcpyDeviceToDevice)`，按 `cols` 逐列拷贝该专家数据）将尾部热专家迁入保留区目标槽；
   - **原子目录切换**：先将原保留区冷专家（若非空）记入 `evicted_list` 并 `clear` 其目录项，再将热专家目录项从 `s_tail` 切换至 `s_head`，最后释放 `s_tail` 为 `SLOT_EMPTY`；
   - 批量提交所有 D2D 拷贝后仅做 **1 次** `stream_sync`（P100 HBM2 带宽 `~500–732 GB/s`，单专家 `~4–5 μs`，即便重排 300 个热专家也仅 `~1.5 ms`）。
4. 未能迁入保留区的尾部冷专家，与被顶出的保留区冷专家，全部汇总到 **`evicted_list`** 进入 Step 2。

> **失败降级**：若后端未注册 D2D 拷贝回调或某次 D2D 返回失败，该尾部专家不重试，直接安全回退至 Step 2（按正常淘汰处理），保证借槽永不阻塞或破坏目录一致性。

#### Step 2：按 `next_n_tok` 统一判定的 D2H 写回 vs 丢弃

对 `evicted_list` 中的每个待淘汰专家 `(L, e)`，执行与常规淘汰一致的分支判定：

1. **下级池（RAM）已有副本（`has_replica_in_lower(L, e) == true`）**
   - **零成本直接丢弃**（`dir_->clear(L, e, pool)` + `slots_[s].release_to_empty()`）。
   - 在 `RAM >= 模型专家总量`（如 `RAM:24576`）的常见配置下，绝大多数专家走此分支，借槽耗时接近 `0 ms`。

2. **VRAM 孤本（`has_replica_in_lower(L, e) == false`，如 RAM 池受限场景）**
   - 不盲目写回，也不盲目丢弃，而是代入即将到来的 **`B_next = next_n_tok`** 做统一的收益-成本判定：
     - **预期未来命中概率**（由该专家 LFU/EST 频率 $p_1(L, e)$ 外推到即将到来的 `ub`）：
       $$p_{\text{hit}}(L, e \mid B_{\text{next}}) = 1 - \big(1 - p_1(L, e)\big)^{B_{\text{next}}}$$
     - **期望 SSD 重载净惩罚**（扣除大 `ub` 下可被异步预取隐藏的比例 $\eta(B_{\text{next}}) \in [0, 0.8]$）：
       $$E_{\text{miss}}(L, e \mid B_{\text{next}}) = p_{\text{hit}}(L, e \mid B_{\text{next}}) \cdot \big(1 - \eta(B_{\text{next}})\big) \cdot t_{\text{ssd\_miss}}(\text{exp\_mb})$$
     - **同步 D2H 写回阻塞代价**：
       $$C_{\text{d2h}} = t_{\text{d2h}}(\text{exp\_mb})$$
     - **RAM 准入检查**（与常规降级完全一致）：若 RAM 无空槽，取 RAM 最冷受害者 `v_ram`，要求 `val(L, e | B_next) > val(v_ram | B_next) * demote_margin`（避免为了保一个冷孤本把 RAM 里的热专家挤掉）。
   - **统一判据**：
     - 满足 **RAM 准入通过** **且** **$E_{\text{miss}}(L, e \mid B_{\text{next}}) > C_{\text{d2h}}$** **且** 本次借槽累计 D2H 耗时未超过软上限（例如 `min(50 ms, 0.15 * T_layer_prior(B_next) * n_layer)`）→ 批量异步 **D2H 写回 RAM** 并更新目录到 RAM；
     - 否则 → **直接丢弃**（释放回 SSD，不拖慢即将开始的 `B_next` 批处理）。

> **直觉验证**：
> - 若马上要来的是中等 `ub=64~256` 且该孤本是高频热专家：$p_{\text{hit}}$ 高、同步 D2H (`~0.2 ms`) 远小于 SSD miss (`~2 ms`) → **写回 RAM**，避免下一层卡 SSD；
> - 若马上要来的是超大 `ub=2048` 且该孤本很冷，或者 RAM 已被更热专家塞满：同步 D2H 不仅挤占热槽还阻塞首层启动，而大 `ub` 的长层窗口能异步隐藏 SSD 预取 → **直接丢弃**。

---

## 4. 模块三：消除 Decode 干扰与先验-BBR 自适应搬运控制

### 4.1 已定位的 4 处 Decode → Prefill 负干扰

1. **`bbr_promo_cc` 状态跨模式污染（`scheduler.cpp:762-780, 2273, 2344`）**：Decode 下单层仅 `~0.5–1 ms`，BBR 将 `bbr_promo_max_if_` 压至 `1`、`bbr_promo_admit_margin_` 顶至 `4.0x`，切入 Prefill 后继续生效，直接掐死响应式晋升。
2. **`maybe_clean_copy_vram()` 抢占 PCIe（`scheduler.cpp:2278, 2353`）**：Prefill 期间 `stream 15` 上出现 `4.20 GB` D2H（`446 ms`），与 H2D 竞争总线。
3. **`t_layer_ns` EMA 切换滞后 + `active_present_` 门控（`scheduler.cpp:2499, 2550`）**：Decode→Prefill 瞬间 `t_layer_ns` 仍停留在 Decode 量级导致 `time_cap` 严重偏小；且只要当前层存在任意 SSD miss（`active_present_ == true`），Path A 整条 RAM→VRAM 流水线停摆。
4. **目标 GPU 占比硬编码 `1.0`（`scheduler.cpp:2537-2543`）**：`dev_faster == true` 时强行把 `eff_r_gpu = 1.0`，不顾实际 GPU/CPU 算力平衡点，槽位受限时反而引发自驱逐抖动。

### 4.2 两级统一控制律（前馈先验 + BBR 反馈）

将 Decode 与 Prefill 纳入同一套**无魔数、跨硬件**的两级闭环：

#### 第一级：基于 `B = n_tok` 的前馈先验（Feedforward，零切换滞后）

每次收到新微批大小 `B` 时，直接从 `hw_profile_store` 计算先验工作点：

1. **期望激活规模**：
   $$E_{\text{act}}(B) = \min(N_{\text{exp}},\; B \cdot k), \qquad \bar{\tau}(B) = \max\left(1.0,\; \frac{B \cdot k}{E_{\text{act}}(B)}\right)$$
2. **反解最优 GPU 算力占比**（消除 `eff_r_gpu = 1.0` 硬编码）：
   $$r^*_{\text{gpu}}(B) = \frac{t_{\text{cpu}}(\bar{\tau})}{t_{\text{gpu}}(\bar{\tau}) + t_{\text{cpu}}(\bar{\tau})}$$
   （在 P100 `ub=2048` 下自然落到 `~87%`，使 `n_gpu * t_gpu ≈ n_cpu * t_cpu`，消灭 CPU 拖尾气泡）。
3. **反推本层可掩盖的先验计算窗口与搬运激进上限**：
   $$T_{\text{layer\_prior}}(B) = t_{\text{dense}}(B) + \max\big(n_{\text{gpu}}\,t_{\text{gpu}}(\bar{\tau}),\; n_{\text{cpu}}\,t_{\text{cpu}}(\bar{\tau})\big)$$
   $$M_{\text{prior}}(B) = \min\left(\max\big(0,\; \lceil r^*_{\text{gpu}}(B)\,E_{\text{act}}(B) \rceil - n_{\text{gpu\_ready}}\big),\; \left\lfloor \frac{\alpha \cdot T_{\text{layer\_prior}}(B)}{t_{\text{dma}}} \right\rfloor\right)$$
   - `B = 1..8`（Decode）：`T_layer_prior ≈ 0.5–1.5 ms` → `M_prior` 自动收敛到 `2–4`，保持低延迟温和搬运；
   - `B = 512..2048`（Prefill）：`T_layer_prior ≈ 40–80 ms` → `M_prior` 自动放开到 `60–150`（受限于 GPU 缺口与活跃槽位保护），**切换瞬间生效，零 EMA 滞后**。

#### 第二级：隔离 BBR 自适应反馈微调（Feedback）

1. **双态隔离**：按 `regime = (B >= 16) ? PREFILL : DECODE` 维护两组独立的 BBR 状态（`bbr_max_if_[2]`、`bbr_admit_margin_[2]`、`bbr_alpha_[2]`），彻底杜绝 Decode 的亚毫秒拥塞状态污染 Prefill。
2. **BDP 动态并发深度**：
   $$\text{in\_flight\_cap} = \text{clamp}\left(\left\lceil \frac{\text{BtlBw} \cdot \text{RTprop} \cdot \text{pacing\_gain}}{\text{exp\_mb}} \right\rceil,\; 2,\; \text{bounce\_ring\_cap}\right)$$
   不再把 Prefill 硬锁死在 `<= 8` 或被 Decode 压成 `1`。
3. **真实 Stall 驱动的拥塞退让**：
   - 仅当 **DMA RTT 显著膨胀（`t_dma_obs > 1.5 * RTprop`）且 GPU 实际出现等待 DMA 的 stall** 时，才收紧 `admit_margin` 与窗口系数 $\alpha$；
   - 只要搬运被完全掩盖在 $T_{\text{layer\_prior}}(B)$ 内、不拖慢 GPU 计算，就不触发保守退让。
4. **Prefill 期间门控非必要 D2H & 解除 `active_present_` 误杀**：
   - `B >= 16` 时暂停 `maybe_clean_copy_vram()` 的预防性 D2H（将 PCIe 100% 留给 H2D，彻底消除 `4.20 GB` 无效 D2H）；
   - 将 Path A 的 `if (!active_present_)` 细化为“仅当当前层**正在等待 DMA**时让路”，当前层在等 SSD I/O 时，PCIe 仍可继续把 RAM 中已就绪的下一层专家搬往 VRAM（SSD 与 PCIe 真正并行）。

### 4.3 Phase 3 可选演进：Prefill 过载 RAM 专家流式 Scratch DMA

即使通过三列对称借槽收回 `+1,100` 槽，若某模型总专家体积远大于 VRAM 池（例如单卡仅装得下全模型 50% 专家），在 `ub=2048` 全专家激活时 GPU 常驻命中率仍可能低于 `r*_gpu (~87%)`。

后续可在不扩大常驻池的前提下，允许 Prefill 将超出 CPU 配额（`> 1 - r*_gpu`）的 RAM 专家通过**双缓冲 scratch 槽位流式 DMA 到 GPU 计算**（每层多搬 ~40 专家 ≈ `80 MB`，H2D 仅 `~7 ms` 且与常驻 GPU 专家计算重叠），将剩余 CPU 拖尾气泡压至接近 `0%`。

---

## 5. 分阶段落地计划与验证矩阵

| 阶段 | 范围 | 涉及文件 | 核心验收指标 |
| :--- | :--- | :--- | :--- |
| **Phase 1** | 同 Subpool 多列对称借槽（档 A）+ 借槽前 D2D 热专家紧缩 + 按 `next_n_tok` 统一的 D2H/丢弃判定 | `src/backend/scheduler.{h,cpp}`、`src/backend/route_b_chain.cpp`、`tests/test_scheduler.cpp` | ① `CUDA0:11776, ub=2048` 借槽占比 `31.4% → ~12–13%`；② 新增单测覆盖 3 列对称装箱、越界不变量、D2D 重排与孤本 D2H/丢弃分支；③ `peak_vram` 不涨、零 fallback |
| **Phase 2** | 先验 `B` 反推（`r*_gpu` / `T_layer_prior` / `M_prior`）+ Decode/Prefill 隔离 BBR + Prefill 暂停预防性 D2H + 解除 SSD-stall 误杀 Path A | `src/backend/scheduler.{h,cpp}`、`tests/test_scheduler.cpp` | ① `nsys` 稳态 18 s 窗口：D2H `4.20 GB → ~0 GB`，GPU 纯气泡 `33.5% → < 15%`；② DSH Step 1/2 Prefill 显著提速（稳态向 `430–480 t/s` 靠拢），Decode TG 不回退（维持 `53–55 t/s`） |
| **Phase 3**（按需） | 大 Region 槽位感知切分（档 B）+ Prefill 过载专家流式 Scratch DMA | `route_b_chain.cpp`、`minigraph_exec.cpp`、`scheduler.cpp` | 借槽占比压至 `~11.5%`；低 VRAM 池下仍维持 GPU/CPU 算力平衡 |
