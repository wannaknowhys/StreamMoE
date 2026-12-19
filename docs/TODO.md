# StreamMoE 待办任务清单 (TODO.md)

> 本文档仅保留当前**未完成**的研发、优化与评测待办项；已完成的历史里程碑已归档至 [`docs/DONE.md`](DONE.md)。

## 工程与功能待办

- [ ] **C1 按层区间放置与动态迁移（Phase 1b/2）**
  - 按层区间表（`L<a>-<b>:<dev>`）与动态 C1 迁移（需 managed C1 weight pool，见 `docs/DENSE_PLACEMENT.md` §5/§8）。
- [ ] **KV 多副本 / 按层分片（远期）**
  - 长增长 O(`n_ctx`) KV 已支持经 `--dense-placement ...,KV:<dev>` 独立放置；hot 层留 VRAM、冷层落 RAM 的细粒度按层分片作为远期可选优化保留。
- [ ] **短程测试统一 `-c 8192`**
  - 小模型（Gemma / Qwen / OLMoE）短程测试脚本统一 `-c 8192`，见 `docs/SMOKE_TESTING.md`。

## 深入基准测试与评测矩阵

- [ ] **4.1 专家池容量扩展与命中率饱和曲线 (Cache Sizing & Hit Saturation)**
  - `STREAM_MOE_DUMP_IDS`（`SMID` v1 路由跟踪）与 Phase 4.1 受限内存重放（`CUDA0:8192,RAM:6144`，`94.40%` 综合命中率）已落地（见 `docs/QWEN4_35B_A3B_BENCHMARK.md` §10）；完整多池容量扫参曲线待按需用 `simulate_cache.js` 跑。
- [ ] **4.3 异步 Direct I/O 队列深度与并发吞吐 (NVMe QD Sweep)**
  - IOCP 并发队列深度 QD = 1, 4, 16, 64 对比实测。
- [ ] **4.6 多 Agent 并发多会话槽位共享压力测试 (Multi-Slot Concurrency)**
  - `-np 2 -kvu` 双槽位并发 Harness 与 1M 长程实战已完成（`benchmark/dual_slot_harness_bench.js`，`docs/QWEN4_35B_A3B_BENCHMARK.md` §8–§9）；4~16 并发槽位扩展压测待续。
- [ ] **长程命中率曲线**
  - `run_long_horizon` 采长历史 + `simulate_cache.js`（LRU / LFU / EST1 / OPT）对比。
