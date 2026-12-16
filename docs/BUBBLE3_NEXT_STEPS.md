[English](BUBBLE3_NEXT_STEPS.md) | [简体中文](BUBBLE3_NEXT_STEPS.zh-CN.md)

# Bubble #3 Follow-Up & Next Optimization Steps

## 1. `drain_htod` Polling & Cross-Stream Synchronization
- **Observation (`nsys_b1fix.sqlite`)**: In Gap #2 (`25.54 ms`, `rel=[1043.59, 1069.13] ms`), after `tid=36400` (`global_expert_scheduler::begin_htod`) issues `s15` H2D copies, `drain_htod()` + `worker_loop()` (`src/backend/scheduler.cpp:1502-1528`, `3019-3020`) spins with `std::this_thread::yield()`, firing >110 `cudaEventQuery` calls in `140 us`.
- **Next Step**:
  - Replace tight `yield()` + `cudaEventQuery` spinning in `drain_htod()` / `worker_loop()` with adaptive backoff / event-driven wait, and evaluate `cudaStreamWaitEvent` cross-stream synchronization instead of blocking the main decode thread in `await.wait()`.

## 2. `s13:mc(32768) -> s16/s13` (`draft-mtp` Vulkan PLE Sync, `599.72 ms`)
- **Observation (`nsys_b1fix.sqlite`)**: Across the `10933.07 ms` decode window, `s13:mc(32768) -> s16/s13` accounts for **`599.72 ms`** of `>0.5 ms` GPU idle gaps (`s13->s16:mc(4)` `308.41 ms`, `s13->s16:mc(16)` `179.30 ms`, `s13->s13` `112.01 ms`). During the `5.45 ms` sample (`[7031.62..7037.07] ms`), `tid=36164` issues periodic `5x+1x` `cudaStreamSynchronize` bursts every `~0.5 ms` (characteristic of `draft-mtp` / multi-backend Vulkan PLE synchronization).
- **Next Step**:
  - Investigate `s13:mc(32768)` origin in `minigraph_exec.cpp` / `route_b_chain.cpp` / `draft-mtp` execution path after Bubble #3 (VRAM/RAM eviction & promotion thrashing) is resolved.
