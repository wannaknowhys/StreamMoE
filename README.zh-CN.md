[English](README.md) | [简体中文](README.zh-CN.md)

# StreamMoE

**StreamMoE** 是一款物理内存有界的 MoE 推理引擎。针对超大 MoE 模型（DeepSeek-V4 / Qwen2-MoE / Mixtral），通过自定义 ggml backend 接管 `MUL_MAT_ID`，将**专家权重从 `mmap` 中移出、装入自研紧凑槽私有池**（Direct I/O 装载），dense 层保持 llama.cpp 默认行为，从而让物理内存受控于池预算。

---

## 核心技术特性

1. **真实推理引擎**：基于 vendored `libllama`，完整驱动 DeepSeek-V4、Qwen4、Gemma-4、OLMoE、Mixtral 等现代 MoE 架构的前向计算。
2. **MoE 去 `mmap`（Route B）**：专家权重置于自管理多级槽池（`--expert-pools RAM:...,CUDA0:...,Vulkan0:...`），通过异步 Direct I/O（DIO）与 GPU DMA 按需装载，物理内存严格受池预算控制，与原版图数值等价。
3. **正交 Dense / KV / PLE 放置**：通过 `--dense-placement C1:<dev>,C2:<dev>[,KV:<dev>]` 分别控制逐层 dense（`C1`）、全局 dense（`C2`）与长增长 KV Cache（`KV:<dev>`），并通过 `--ple-cache` 提供有界 RAM 或零缓存直读 PLE/Engram 词表。
4. **按需装载 + 自适应驱逐与预取**：命中专家通过紧凑桶引擎在 CPU / CUDA / Vulkan 上立即计算；未命中专家异步预取，支持独占式 VRAM/RAM 晋升降级与 EST1 / Markov 驱逐预取。
5. **OpenAI 兼容 API 服务端**：上游 `llama-server`（动态后端 DLL：`ggml-cuda.dll`、`ggml-vulkan.dll`、`ggml-cpu-*.dll`，`--expert-backend` 开启 Route B）——`/v1/chat/completions`（SSE 流式）、`/v1/completions`、`/v1/models`、`/health`、`/metrics`、`/slots`。
6. **交互式多轮对话 CLI**：上游 `llama-cli`（注入 Route B 插件），支持单轮与多轮流式对话。
7. **投机解码**：支持内置 MTP（`--spec-type draft-mtp`）以及外挂 DSpark / DFlash / 草稿模型（解耦参数 `--draft-dense-placement` 与 `--draft-expert-pools`）。

---

## 工具链与文档索引

- 预编译发布包选型、前置依赖与使用指南：**[`docs/RELEASE_GUIDE.zh-CN.md`](docs/RELEASE_GUIDE.zh-CN.md)**（[English](docs/RELEASE_GUIDE.md)）
- 统一 CLI 放置参数规范：**[`docs/CLI_PARAMETERS.zh-CN.md`](docs/CLI_PARAMETERS.zh-CN.md)**（[English](docs/CLI_PARAMETERS.md)）
- Qwen4-35B-A3B（128K / 256K / 1M）与 Phase 1–4 基准报告：**[`docs/QWEN4_35B_A3B_BENCHMARK.md`](docs/QWEN4_35B_A3B_BENCHMARK.md)**
- 项目布局与构建 tag 规范：**[`docs/PROJECT_STRUCTURE.md`](docs/PROJECT_STRUCTURE.md)**
- 布局吞吐基准工具（`tools/run_bench.js`）：**[`docs/BENCHMARK.zh-CN.md`](docs/BENCHMARK.zh-CN.md)**（[English](docs/BENCHMARK.md)）

| 可执行程序 / 工具 | 职责说明 | 状态 |
| :--- | :--- | :--- |
| **`build/StreamMoE/llama-build/bin/llama-cli.exe`** | 上游 CLI + Route B 插件（动态后端 DLL） | **已就绪** |
| **`build/StreamMoE/llama-build/bin/llama-server.exe`** | 上游 OpenAI 兼容 HTTP/SSE 服务端 + Route B 插件 | **已就绪** |
| **`build/StreamMoE/bin/stream_moe_convert.exe`** | 4KB 扇区对齐零拷贝 GGUF 转换器（`v2` / `v3` / `v3chunk`） | **已就绪** |
| **`tools/run_bench.js`** | 多维布局与吞吐基准评测工具 | **已就绪** |

---

## 编译与测试指引

### 环境要求

- 支持 C++17 和 OpenMP 的 Clang / LLVM、CMake 与 Ninja（开启 `CUDA0` 需 CUDA Toolkit）
- Windows（`build.bat`）或 Linux / POSIX（`Makefile`）

### Windows 编译

```powershell
# 编译旗舰动态多 DLL 构建（Route B + Vulkan + CUDA；`main` 自动别名到 `StreamMoE`）
.\build.bat llamalibs StreamMoE

# 原子同步编译回归三件套（StreamMoE + StreamMoE_dump + upstream_dump）
.\build.bat llamalibs dual

# 编译 4KB 对齐 GGUF 转换器（stream_moe_convert.exe）
.\build.bat convert StreamMoE

# 运行张量访问铁律检查 + 单元测试（7/7 PASS；启用 CUDA 时 8/8）
.\build.bat test StreamMoE

# 清理编译产物（全部 tag）
.\build.bat clean
```

### Linux 编译

```bash
make apply-patches
make llamalibs
make convert
make test
```

---

## 快速使用

> 两个可执行程序均为注入 Route B 插件的上游 `llama-cli` / `llama-server`。通过 `--expert-backend`（或 `--expert-pools ...`）开启专家池；MoE 模型建议同时加上 `--fit off --no-warmup`（跳过启动空跑前向，避免开机冷盘读专家）。完整放置参数见 [`docs/CLI_PARAMETERS.zh-CN.md`](docs/CLI_PARAMETERS.zh-CN.md)。

### 1. 交互式多轮对话 CLI 模式

```powershell
# 启动交互式 REPL，配置显存 + 内存混合专家池
build\StreamMoE\llama-build\bin\llama-cli.exe `
    -m "<path/to/model.gguf>" `
    --expert-backend --fit off --no-warmup `
    --dense-placement C1:CUDA0,C2:CUDA0 `
    --expert-pools CUDA0:8192,RAM:8192 `
    -c 16384 -t 16 `
    -p "Hello" -i
```

### 2. 启动 OpenAI 兼容 API 服务端

```powershell
# 在 8080 端口启动 API 服务（内存受限机器请保留 --cache-ram 0）
build\StreamMoE\llama-build\bin\llama-server.exe `
    -m "<path/to/model.gguf>" `
    --expert-backend --fit off --no-warmup --no-webui `
    --dense-placement C1:CUDA0,C2:CUDA0 `
    --expert-pools CUDA0:8192,RAM:8192 `
    --cache-ram 0 -np 1 `
    --host 127.0.0.1 --port 8080 `
    -c 32768 -t 16
```

> [!IMPORTANT]
> **内存受限机器使用 `llama-server` 时务必显式传 `--cache-ram 0`（或较小的 MiB 上限，如 `--cache-ram 512`）。**
> 上游 `llama-server` 默认开启 **`--cache-ram 8192`（8 GiB）** 宿主机 RAM Prompt Cache。它启动时 0 字节按需分配，但在多会话 / 多话题请求下会把历史 KV 快照持续累积到最高 **8 GiB**，且**独立于 `--expert-pools RAM:<MB>` 之外**（即使单条 KV 很小的模型也会凑多条涨满）。如果你把专家池限在 `RAM:6144`，不加 `--cache-ram 0` 仍可能让物理内存吃满到 `6 + 8 = 14 GiB`。

#### API 端点（上游 `llama-server`）

- `POST /v1/chat/completions`（支持 `"stream": true` 流式 SSE）
- `POST /v1/completions`
- `GET /v1/models`
- `GET /health`
- `GET /metrics` / `GET /slots`（上游可观测性）

---

## 许可证

MIT License.
