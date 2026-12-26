[English](RELEASE_GUIDE.md) | [简体中文](RELEASE_GUIDE.zh-CN.md)

# StreamMoE 预编译发布包使用指南

本文档说明 [GitHub Releases](https://github.com/wannaknowhys/StreamMoE/releases) 中每个预编译产物的内容、系统/驱动/硬件前置要求，以及开箱运行方法。

---

## 1. 产物选型对比

| 产物包 | 适用平台 | 内置后端 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **`StreamMoE-win-x64.zip`** | Windows 10/11 x64 | CPU（全 x86 微架构变体，IOCP 异步 DIO）+ **Vulkan** + 静态 **LibreSSL 4.4.1** | 所有 Windows 用户（纯 CPU，或 AMD / Intel / NVIDIA Vulkan 推理） |
| **`StreamMoE-win-x64-cuda12.9.zip`** | Windows 10/11 x64（覆盖扩展包） | **`ggml-cuda.dll`（CUDA 12.9.1）** + 自带 `cudart64_12.dll` / `cublas64_12.dll` / `cublasLt64_12.dll` | 有 NVIDIA 显卡的 Windows 用户（解压覆盖到 `StreamMoE-win-x64.zip` 同目录即可） |
| **`StreamMoE-linux-x64-gpu-glibc.tar.gz`** | Linux x64（`glibc >= 2.35`） | CPU（全 x86 变体）+ **Vulkan** + **CUDA 12.9.1** + 自带 `libomp.so.5` + 静态 `liburing` + 静态 **LibreSSL 4.4.1** | Ubuntu 22.04+、Debian 12+、Fedora 36+、Arch 等现代 glibc Linux（支持 NVIDIA/AMD/Intel GPU 与 CPU） |
| **`StreamMoE-linux-x64-static-cpu.tar.gz`** | 任意 Linux x64 发行版 | **纯静态 CPU-only**（`clang` + `lld` + `musl` + `libc++` + 静态 `liburing` + 静态 **LibreSSL 4.4.1**） | Alpine Linux、极简 initramfs / 无分区 UEFI Linux、老 glibc 服务器或离线环境（纯 CPU） |

### 每个基础包内含可执行程序

- **`llama-cli`**（`llama-cli.exe`）：注入 StreamMoE Route B 专家池插件的上游 `llama-cli`（`--expert-backend` 开启）。
- **`llama-server`**（`llama-server.exe`）：OpenAI 兼容 HTTP/HTTPS/SSE API 服务端（`/v1/chat/completions`、`/v1/completions`、`/v1/models`、`/health`、`/metrics`、`/slots`），内置静态 LibreSSL 4.4.1 TLS 支持。
- **`stream_moe_convert`**（`stream_moe_convert.exe`）：离线 GGUF 转换工具，将专家权重重排为 4KB 扇区对齐的 `v2` / `v3` / `v3chunk` 格式以启用零拷贝 Direct I/O。

---

## 2. 各产物前置环境与硬件要求

### A. Windows x64（`StreamMoE-win-x64.zip` + 可选 `StreamMoE-win-x64-cuda12.9.zip`）

- **操作系统**：Windows 10 / 11（64 位）。
- **C++ 运行库**：Microsoft Visual C++ 2015–2022 Redistributable (x64)（绝大多数系统已自带）。
- **CPU**：任意 x86-64 CPU，运行时按指令集自动挑选最优 `ggml-cpu-*.dll`（`SSE4.2`、`AVX`、`AVX2/Haswell`、`AVX512`、`Alderlake` 等）。
- **Direct I/O**：内置 Windows IOCP 异步 DIO，零额外依赖。
- **HTTPS / TLS**：静态链接 LibreSSL 4.4.1，无需额外 OpenSSL DLL。
- **Vulkan（`Vulkan0`，可选）**：需支持 Vulkan 1.2+ 的显卡驱动（`vulkan-1.dll`）。无 Vulkan 驱动时插件自动跳过，CPU 推理不受影响。
- **CUDA（`CUDA0`，通过 `StreamMoE-win-x64-cuda12.9.zip` 扩展）**：
  1. 先解压 `StreamMoE-win-x64.zip`。
  2. 再将 `StreamMoE-win-x64-cuda12.9.zip` 解压到**同一父目录**（确保 `ggml-cuda.dll`、`cudart64_12.dll`、`cublas64_12.dll`、`cublasLt64_12.dll` 与 `llama-cli.exe` 在同一文件夹）。
  3. **无需单独安装 CUDA Toolkit**（运行库 DLL 已内置），只需安装支持 CUDA 12.9 的 NVIDIA 显卡驱动即可。
  4. **支持的 NVIDIA 显卡**：Maxwell（`sm_50`）、Pascal（`sm_60` P100 / `sm_61` GTX 10 与 P40）、Volta（`sm_70`）、Turing（`sm_75`）、Ampere（`sm_80` / `sm_86`）、Ada（`sm_89`）、Hopper（`sm_90`）、Blackwell（`sm_103` / `sm_120a` / `sm_121a`）。带 `-virtual` 的架构首次启动会由驱动做一次 PTX JIT 并本地缓存。

### B. Linux x64 GPU glibc（`StreamMoE-linux-x64-gpu-glibc.tar.gz`）

- **操作系统 / libc**：任意 `glibc >= 2.35` 且含 `libstdc++.so.6` 的 x86-64 Linux（如 Ubuntu 22.04+、Debian 12+、Fedora 36+、Arch Linux 等）。
- **OpenMP / `liburing` / TLS**：包内已自带 `libomp.so.5`，`liburing` 与 LibreSSL 4.4.1 已静态编入；二进制内置 `RPATH=$ORIGIN`，解压后直接运行 `./llama-cli` / `./llama-server` 即可，无需设置 `LD_LIBRARY_PATH`。
- **Direct I/O**：Linux 内核 `>= 5.1` 自动启用 `io_uring`（推荐 5.6+ 以获得完整异步 `O_DIRECT`）；若内核较老或容器 seccomp 禁用 `io_uring`，自动降级至 Linux AIO（`io_submit`）或 `pread`。
- **CUDA（`CUDA0`，可选）**：
  - 需宿主机装有 NVIDIA 驱动（`libcuda.so.1`）及 **CUDA 12.x 运行库**（`libcudart.so.12`、`libcublas.so.12`、`libcublasLt.so.12`，例如安装 `cuda-cudart-12-9` 与 `libcublas-12-9`，或完整 CUDA 12.x Toolkit）。
  - 显卡架构覆盖与 Windows CUDA 12.9.1 一致（Maxwell → Blackwell 全覆盖）。
- **Vulkan（`Vulkan0`，可选）**：需系统安装 Vulkan loader（`libvulkan.so.1`）及对应显卡厂商的 Vulkan ICD 驱动。
- **动态插件容错**：未安装 CUDA 或 Vulkan 驱动时不会阻止启动，缺失的 GPU 插件会被自动跳过，CPU 变体仍正常工作。

### C. Linux x64 静态 CPU（`StreamMoE-linux-x64-static-cpu.tar.gz`）

- **操作系统 / libc**：**零外部 `.so` / libc 依赖**（纯 LLVM + `musl` + `libc++` + `libunwind` + 静态 `liburing` + 静态 LibreSSL 4.4.1）。可直接在 Alpine、Debian、Ubuntu、NixOS、BusyBox 或极简 initramfs 环境中运行。
- **CPU 基线**：要求 **`x86-64-v3`**（**AVX2 + FMA + F16C + BMI2**，Intel Haswell / AMD Zen 1 及以上）。不支持 AVX2 的老旧 CPU 请改用 glibc 动态包。
- **内核要求**：Linux `>= 5.1` 启用 `io_uring`，更老内核自动降级至 `io_submit` / `pread`。
- **限制**：纯 CPU 版本（静态 musl 禁用 `dlopen`，不含 GPU 插件；`GGML_OPENMP=OFF`，使用 `ggml-cpu` 原生 `pthread` 线程池）。

---

## 3. 快速上手

### 第一步：将 MoE GGUF 转为 4KB 对齐格式（推荐）

原始 GGUF 可直接推理，但转为 4KB 对齐的 `v3` 格式可避免 NVMe/SSD 非对齐读的额外拷贝：

```bash
# 单文件 4KB 对齐 v3（推荐）
./stream_moe_convert -m model.gguf -o model-v3.gguf --format v3

# 多文件分片 v3chunk（可选，适合 FAT32 或单文件大小受限场景）
./stream_moe_convert -m model.gguf -o model-v3c.gguf --format v3chunk
```

### 第二步：交互式 CLI 推理（`llama-cli`）

**NVIDIA CUDA + RAM 混合池：**

```bash
./llama-cli -m model-v3.gguf \
  --expert-backend --fit off --no-warmup \
  --dense-placement C1:CUDA0,C2:CUDA0 \
  --expert-pools CUDA0:8192,RAM:8192 \
  -c 16384 -t 16 -p "Hello" -i
```

**Vulkan + RAM 混合池（AMD / Intel / 未装 CUDA 的 NVIDIA 显卡）：**

```bash
./llama-cli -m model-v3.gguf \
  --expert-backend --fit off --no-warmup \
  --dense-placement C1:Vulkan0,C2:Vulkan0 \
  --expert-pools Vulkan0:6144,RAM:8192 \
  -c 16384 -t 16 -p "Hello" -i
```

**纯 CPU（或 Linux 静态 CPU 包）：**

```bash
./llama-cli -m model-v3.gguf \
  --expert-backend --fit off --no-warmup \
  --expert-pools RAM:8192 \
  -c 8192 -t 16 -p "Hello" -i
```

### 第三步：启动 OpenAI 兼容 API 服务（`llama-server`）

```bash
./llama-server -m model-v3.gguf \
  --expert-backend --fit off --no-warmup --no-webui \
  --dense-placement C1:CUDA0,C2:CUDA0 \
  --expert-pools CUDA0:8192,RAM:8192 \
  --cache-ram 0 -np 1 \
  --host 127.0.0.1 --port 8080 \
  -c 32768 -t 16
```

> [!IMPORTANT]
> 内存受限主机运行 `llama-server` 时务必加上 `--cache-ram 0`（或较小上限如 `--cache-ram 512`）。上游默认开启 `--cache-ram 8192`（8 GiB），会在 `--expert-pools RAM:<MB>` **之外**额外累积历史 KV 快照。

完整放置与专家池语法（`KV:RAM`、逐层 `L0:CUDA0,L1:RAM`、`--ple-cache`、`--moe-warmup`、`CUDA0+Vulkan0+RAM` 三级混合池、投机解码等）见 [`CLI_PARAMETERS.zh-CN.md`](CLI_PARAMETERS.zh-CN.md)。

---

## 4. 校验与常见问题

- **完整性校验**：
  ```bash
  # Linux
  sha256sum -c SHA256SUMS.txt

  # Windows (PowerShell)
  Get-Content SHA256SUMS.txt
  Get-FileHash StreamMoE-win-x64.zip -Algorithm SHA256
  ```
- **Linux 未识别到 `CUDA0`**：运行 `ldd ./libggml-cuda.so`，若 `libcudart.so.12` 或 `libcublas.so.12` 显示 `not found`，请安装 CUDA 12.x 运行库（如 Ubuntu/Debian 的 `cuda-cudart-12-9`、`libcublas-12-9`），或将 CUDA `lib64` 目录加入 `LD_LIBRARY_PATH`。
- **CUDA 首次启动较慢**：对 `-virtual` 架构（`sm_50` / `60` / `61` / `70` / `75` / `80` / `90`）属于正常现象，NVIDIA 驱动仅首次做 PTX JIT 编译并自动落盘缓存，后续启动即恢复正常速度。
- **Docker 内使用 `io_uring`**：如希望在容器内启用 `io_uring`，需加 `--security-opt seccomp=unconfined`（或在 seccomp 策略中放行 `io_uring_setup`/`io_uring_enter`）；否则引擎会自动降级到 `io_submit` / `pread`，不影响正确性。
