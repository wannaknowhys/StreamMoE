## Release Packages / 发布包说明

Full bilingual deployment & troubleshooting guide: **[English](https://github.com/wannaknowhys/StreamMoE/blob/main/docs/RELEASE_GUIDE.md) | [简体中文](https://github.com/wannaknowhys/StreamMoE/blob/main/docs/RELEASE_GUIDE.zh-CN.md)**

| Package / 产物包 | Target Platform / 适用平台 | Included Backends / 内置后端 | Key Prerequisites / 前置环境要求 |
| :--- | :--- | :--- | :--- |
| **`StreamMoE-win-x64.zip`** | Windows 10/11 x64 | CPU (all x86 variants, IOCP async DIO) + **Vulkan** + static **LibreSSL 4.4.1** | VC++ 2015–2022 Redistributable; Vulkan 1.2+ GPU driver (optional, for `Vulkan0`) |
| **`StreamMoE-win-x64-cuda12.9.zip`** | Windows 10/11 x64 (NVIDIA GPU overlay) | **`ggml-cuda.dll` (CUDA 12.9.1, Maxwell → Blackwell)** + bundled `cudart64_12.dll` / `cublas64_12.dll` / `cublasLt64_12.dll` | Extract into the same folder as `StreamMoE-win-x64.zip`; NVIDIA driver supporting CUDA 12.9 (no CUDA Toolkit install needed) |
| **`StreamMoE-linux-x64-gpu-glibc.tar.gz`** | Linux x64 (`glibc >= 2.35`, Ubuntu 22.04+ / Debian 12+ / Fedora 36+ / Arch) | CPU (all x86 variants) + **Vulkan** + **CUDA 12.9.1 (Maxwell → Blackwell)** + bundled `libomp.so.5` + static `liburing` + static **LibreSSL 4.4.1** | `glibc >= 2.35`, `libstdc++.so.6`; for `CUDA0`: NVIDIA driver + CUDA 12.x runtime (`libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12`); for `Vulkan0`: `libvulkan.so.1` + GPU Vulkan ICD |
| **`StreamMoE-linux-x64-static-cpu.tar.gz`** | Any Linux x64 distro (Alpine, Debian, Ubuntu, minimal/initramfs) | **Pure static CPU-only** (`clang` + `lld` + `musl` + `libc++` + static `liburing` + static **LibreSSL 4.4.1**) | **Zero external `.so` / libc dependencies**; CPU **`x86-64-v3` (AVX2 + FMA + F16C + BMI2)**; Linux kernel `>= 5.1` for `io_uring` (auto-falls back to `io_submit`/`pread` on older kernels) |

### What's Inside Each Package / 包内可执行文件

- **`llama-cli`** (`llama-cli.exe`): Upstream `llama-cli` with StreamMoE Route B expert pool injected (`--expert-backend`).
- **`llama-server`** (`llama-server.exe`): OpenAI-compatible HTTP/HTTPS/SSE API server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics`, `/slots`) with built-in **LibreSSL 4.4.1** TLS support.
- **`stream_moe_convert`** (`stream_moe_convert.exe`): Offline 4KB-aligned GGUF converter (`--format v2` / `v3` / `v3chunk`) for zero-copy Direct I/O expert streaming.

> **CUDA 12.9.1 GPU Coverage / 显卡架构覆盖**：`__CUDA_ARCHS__`
> Covers NVIDIA Maxwell (`sm_50`), Pascal (`sm_60` P100 / `sm_61` GTX 10 & P40), Volta (`sm_70`), Turing (`sm_75`), Ampere (`sm_80` / `sm_86`), Ada (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_103` / `sm_120a` / `sm_121a`). Architectures marked `-virtual` compile from PTX on first launch and are cached by the NVIDIA driver.

---

## Quick Start / 快速上手

### 1. (Optional, recommended) Convert MoE GGUF for 4KB-aligned Direct I/O / 转换 4K 对齐格式

```bash
# Single-file v3 (recommended for SSD/NVMe Direct I/O)
./stream_moe_convert -m model.gguf -o model-v3.gguf --format v3
```

### 2. Run Interactive CLI / 运行交互式 CLI

```bash
# Hybrid VRAM + RAM bounded expert pool (Linux/Windows same flags; binaries use RPATH=$ORIGIN on Linux)
./llama-cli -m model-v3.gguf \
  --expert-backend --fit off --no-warmup \
  --dense-placement C1:CUDA0,C2:CUDA0 \
  --expert-pools CUDA0:8192,RAM:8192 \
  -c 16384 -t 16 -p "Hello" -i
```

### 3. Run OpenAI-Compatible API Server / 启动 API 服务

```bash
# Add --cache-ram 0 on memory-constrained hosts so upstream's default 8 GiB prompt cache does not stack on top of --expert-pools RAM
./llama-server -m model-v3.gguf \
  --expert-backend --fit off --no-warmup --no-webui \
  --dense-placement C1:CUDA0,C2:CUDA0 \
  --expert-pools CUDA0:8192,RAM:8192 \
  --cache-ram 0 -np 1 --host 127.0.0.1 --port 8080 -c 32768 -t 16
```

- **Windows CUDA**: Extract `StreamMoE-win-x64.zip`, then extract `StreamMoE-win-x64-cuda12.9.zip` into the **same directory** (no separate CUDA Toolkit installation required).
- **CPU-only / Alpine static**: Use `--expert-pools RAM:8192` (omit `--dense-placement` or set `C1:RAM,C2:RAM`).
- **73/73 MoE architectures**: Full upstream `llama.cpp` MoE coverage including Looped MoE (`metis16`), MoVA (`k2-horizon`), DeepSeek-V4/V4.1 (Engram PLE + DSA), Qwen4, Gemma-4, Llama-4, Mixtral, GPT-OSS, and OLMoE. See [CLI_PARAMETERS.md](https://github.com/wannaknowhys/StreamMoE/blob/main/docs/CLI_PARAMETERS.md) for full options.

---

## Checksum Verification / 完整性校验

```bash
# Linux / macOS
sha256sum -c SHA256SUMS.txt

# Windows (PowerShell)
Get-Content SHA256SUMS.txt
Get-FileHash StreamMoE-win-x64.zip -Algorithm SHA256
```
