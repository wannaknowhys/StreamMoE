[English](BUBBLE3_NEXT_STEPS.md) | [简体中文](BUBBLE3_NEXT_STEPS.zh-CN.md)

# Bubble #3 后续优化清单（下一步）

## 1. 优化 `drain_htod` 轮询与跨流同步
- **现象（`nsys_b1fix.sqlite`）**：在 Gap #2（`25.54 ms`，`rel=[1043.59, 1069.13] ms`）中，`tid=36400`（`global_expert_scheduler::begin_htod`）提交 `s15` H2D 拷贝后，`drain_htod()` 与 `worker_loop()`（`src/backend/scheduler.cpp:1502-1528`、`3019-3020`）通过 `std::this_thread::yield()` 忙等自旋，在 `140 us` 内触发超过 110 次 `cudaEventQuery`。
- **下一步**：
  - 将 `drain_htod()` / `worker_loop()` 的高频 `yield()` + `cudaEventQuery` 忙等改为退避轮询或事件唤醒；评估使用 `cudaStreamWaitEvent` 跨流同步替代主解码线程 `await.wait()` 硬阻塞。

## 2. 排查 `s13:mc(32768) -> s16/s13`（`draft-mtp` 同步空泡，`599.72 ms`）
- **现象（`nsys_b1fix.sqlite`）**：在 `10933.07 ms` 解码窗口中，`s13:mc(32768) -> s16/s13` 的 `>0.5 ms` 间隙合计 **`599.72 ms`**（`s13->s16:mc(4)` `308.41 ms`、`s13->s16:mc(16)` `179.30 ms`、`s13->s13` `112.01 ms`）。在 `5.45 ms` 样本（`[7031.62..7037.07] ms`）中，`tid=36164` 每 `~0.5 ms` 触发一次 `5x+1x` 的 `cudaStreamSynchronize` 突发同步（`draft-mtp` / 多后端 Vulkan PLE 同步特征）。
- **下一步**：
  - 在完成 Bubble #3（VRAM/RAM 驱逐与晋升震荡）治理后，顺着 `minigraph_exec.cpp` / `route_b_chain.cpp` 与 `draft-mtp` 路径定位 `s13:mc(32768)` 来源并消除不必要的 `cudaStreamSynchronize`。
