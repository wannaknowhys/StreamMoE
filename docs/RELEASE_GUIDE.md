[English](RELEASE_GUIDE.md) | [简体中文](RELEASE_GUIDE.zh-CN.md)

# StreamMoE Prebuilt Release Guide

This document describes every prebuilt archive published on [GitHub Releases](https://github.com/wannaknowhys/StreamMoE/releases), what binaries and plugins each archive contains, its exact OS/driver/hardware prerequisites, and how to run it.

---

## 1. Choosing the Right Package

| Archive | Target OS | Included Backends | Best For |
| :--- | :--- | :--- | :--- |
| **`StreamMoE-win-x64.zip`** | Windows 10/11 x64 | CPU (all x86 variants, IOCP async DIO) + **Vulkan** + static **LibreSSL 4.4.1** | All Windows users (CPU-only, AMD/Intel/NVIDIA Vulkan) |
| **`StreamMoE-win-x64-cuda12.9.zip`** | Windows 10/11 x64 (overlay) | **`ggml-cuda.dll` (CUDA 12.9.1)** + bundled `cudart64_12.dll` / `cublas64_12.dll` / `cublasLt64_12.dll` | Windows users with an NVIDIA GPU (extract on top of `StreamMoE-win-x64.zip`) |
| **`StreamMoE-linux-x64-gpu-glibc.tar.gz`** | Linux x64 (`glibc >= 2.35`) | CPU (all x86 variants) + **Vulkan** + **CUDA 12.9.1** + bundled `libomp.so.5` + static `liburing` + static **LibreSSL 4.4.1** | Ubuntu 22.04+, Debian 12+, Fedora 36+, Arch, or any modern glibc Linux with NVIDIA/AMD/Intel GPU or CPU |
| **`StreamMoE-linux-x64-static-cpu.tar.gz`** | Any Linux x64 distro | **Pure static CPU-only** (`clang` + `lld` + `musl` + `libc++` + static `liburing` + static **LibreSSL 4.4.1**) | Alpine Linux, minimal/initramfs/UEFI deployments, air-gapped or older-glibc Linux servers (CPU-only) |

### Executables Included in Every Base Archive

- **`llama-cli`** (`llama-cli.exe`): Upstream `llama-cli` with StreamMoE Route B expert pool injected (`--expert-backend`).
- **`llama-server`** (`llama-server.exe`): OpenAI-compatible HTTP/HTTPS/SSE API server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics`, `/slots`) with LibreSSL 4.4.1 TLS built in.
- **`stream_moe_convert`** (`stream_moe_convert.exe`): Offline GGUF converter that repacks MoE expert weights into 4KB-aligned `v2` / `v3` / `v3chunk` layouts for zero-copy Direct I/O streaming.

---

## 2. Detailed Prerequisites per Package

### A. Windows x64 (`StreamMoE-win-x64.zip` + optional `StreamMoE-win-x64-cuda12.9.zip`)

- **OS**: Windows 10 or Windows 11 (64-bit).
- **C++ Runtime**: Microsoft Visual C++ 2015–2022 Redistributable (x64) — already present on most Windows desktops.
- **CPU**: Any x86-64 CPU; the runtime automatically loads the fastest matching `ggml-cpu-*.dll` variant (`SSE4.2`, `AVX`, `AVX2/Haswell`, `AVX512`, `Alderlake`, etc.).
- **Direct I/O**: Built-in Windows IOCP async DIO (zero extra dependencies).
- **HTTPS / TLS**: Statically linked LibreSSL 4.4.1 (no external OpenSSL DLL required).
- **Vulkan (`Vulkan0`, optional)**: Requires a Vulkan 1.2+ capable GPU driver (`vulkan-1.dll`). If unavailable, the Vulkan plugin is skipped automatically and CPU execution still works.
- **CUDA (`CUDA0`, optional via `StreamMoE-win-x64-cuda12.9.zip`)**:
  1. Extract `StreamMoE-win-x64.zip`.
  2. Extract `StreamMoE-win-x64-cuda12.9.zip` into the **same parent directory** (so `ggml-cuda.dll`, `cudart64_12.dll`, `cublas64_12.dll`, and `cublasLt64_12.dll` sit directly next to `llama-cli.exe`).
  3. **No CUDA Toolkit installation is needed** — the runtime DLLs are bundled. You only need an NVIDIA display driver compatible with CUDA 12.9.
  4. **Supported NVIDIA GPUs**: Maxwell (`sm_50`), Pascal (`sm_60` P100 / `sm_61` GTX 10 & P40), Volta (`sm_70`), Turing (`sm_75`), Ampere (`sm_80` / `sm_86`), Ada (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_103` / `sm_120a` / `sm_121a`). Architectures built as `-virtual` JIT-compile from PTX on first launch and are cached by the NVIDIA driver.

### B. Linux x64 GPU glibc (`StreamMoE-linux-x64-gpu-glibc.tar.gz`)

- **OS / libc**: Any x86-64 Linux distribution with **`glibc >= 2.35`** and `libstdc++.so.6` (e.g. Ubuntu 22.04+, Debian 12+, Fedora 36+, Arch Linux, openSUSE Tumbleweed).
- **OpenMP / `liburing` / TLS**: `libomp.so.5` is bundled in the archive; `liburing` and LibreSSL 4.4.1 are statically linked. Binaries set `RPATH=$ORIGIN`, so run `./llama-cli` / `./llama-server` directly from the extracted directory without modifying `LD_LIBRARY_PATH`.
- **Direct I/O**: Uses Linux `io_uring` automatically on kernel `>= 5.1` (5.6+ recommended for full async `O_DIRECT`); falls back transparently to Linux AIO (`io_submit`) or `pread` if `io_uring` is unavailable or restricted by seccomp.
- **CUDA (`CUDA0`, optional)**:
  - Requires a host NVIDIA driver (`libcuda.so.1`) **and** system CUDA 12.x runtime libraries (`libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12`, e.g. from NVIDIA's `cuda-cudart-12-9` + `libcublas-12-9` packages or a CUDA 12.x toolkit).
  - Covers the same full Maxwell → Blackwell SM set as Windows CUDA 12.9.1.
- **Vulkan (`Vulkan0`, optional)**: Requires system Vulkan loader (`libvulkan.so.1`) and your GPU vendor's Vulkan ICD driver.
- **Dynamic plugin safety**: Missing CUDA or Vulkan libraries do **not** prevent startup — `ggml` simply skips unavailable GPU plugins and runs on the best matching `libggml-cpu-*.so` variant.

### C. Linux x64 Static CPU (`StreamMoE-linux-x64-static-cpu.tar.gz`)

- **OS / libc**: **Zero external `.so` or libc dependencies** (`statically linked` / `static-pie linked` with pure LLVM + `musl` + `libc++` + `libunwind` + static `liburing` + static LibreSSL 4.4.1). Runs on Alpine, Debian, Ubuntu, NixOS, BusyBox, or minimal initramfs environments.
- **CPU Baseline**: **`x86-64-v3`** (**AVX2 + FMA + F16C + BMI2**, Intel Haswell / AMD Zen 1 or newer). Older CPUs without AVX2 are not supported by this static build (use the glibc archive for legacy SSE4.2/AVX dynamic CPU variants).
- **Kernel**: Linux `>= 5.1` for `io_uring` (automatic fallback to `io_submit` / `pread` on older kernels).
- **Limitations**: CPU-only (static musl disables `dlopen`, so no GPU plugins; uses `ggml-cpu`'s native `pthread` threadpool with `GGML_OPENMP=OFF`).

---

## 3. Quick Start

### Step 1: Convert a MoE GGUF for Zero-Copy Direct I/O (Recommended)

Raw upstream GGUFs work directly, but converting to 4KB-aligned `v3` eliminates unaligned read bounce copies on NVMe/SSD:

```bash
# Single-file 4KB-aligned v3 (recommended)
./stream_moe_convert -m model.gguf -o model-v3.gguf --format v3

# Multi-file sharded v3chunk (optional, e.g. for FAT32 or 4 GiB shard caps)
./stream_moe_convert -m model.gguf -o model-v3c.gguf --format v3chunk
```

### Step 2: Run Interactive CLI (`llama-cli`)

**Hybrid VRAM + RAM (NVIDIA CUDA):**

```bash
./llama-cli -m model-v3.gguf \
  --expert-backend --fit off --no-warmup \
  --dense-placement C1:CUDA0,C2:CUDA0 \
  --expert-pools CUDA0:8192,RAM:8192 \
  -c 16384 -t 16 -p "Hello" -i
```

**Vulkan + RAM (AMD / Intel / NVIDIA without CUDA):**

```bash
./llama-cli -m model-v3.gguf \
  --expert-backend --fit off --no-warmup \
  --dense-placement C1:Vulkan0,C2:Vulkan0 \
  --expert-pools Vulkan0:6144,RAM:8192 \
  -c 16384 -t 16 -p "Hello" -i
```

**CPU-only (or Linux Static CPU):**

```bash
./llama-cli -m model-v3.gguf \
  --expert-backend --fit off --no-warmup \
  --expert-pools RAM:8192 \
  -c 8192 -t 16 -p "Hello" -i
```

### Step 3: Run OpenAI-Compatible API Server (`llama-server`)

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
> Always pass `--cache-ram 0` (or a small cap such as `--cache-ram 512`) to `llama-server` on memory-constrained hosts. Upstream `llama-server` defaults to `--cache-ram 8192` (8 GiB), which accumulates historical prompt KV snapshots **on top of** `--expert-pools RAM:<MB>`.

For the complete placement and pool syntax (`KV:RAM`, per-layer `L0:CUDA0,L1:RAM`, `--ple-cache`, `--moe-warmup`, multi-tier `CUDA0+Vulkan0+RAM`, speculative decoding), see [`CLI_PARAMETERS.md`](CLI_PARAMETERS.md).

---

## 4. Troubleshooting & Checksums

- **Checksum verification**:
  ```bash
  # Linux
  sha256sum -c SHA256SUMS.txt

  # Windows (PowerShell)
  Get-Content SHA256SUMS.txt
  Get-FileHash StreamMoE-win-x64.zip -Algorithm SHA256
  ```
- **Linux `CUDA0` not detected**: Check `ldd ./libggml-cuda.so` — if `libcudart.so.12` or `libcublas.so.12` shows `not found`, install CUDA 12.x runtime packages (e.g. `cuda-cudart-12-9` and `libcublas-12-9` on Ubuntu/Debian) or add your CUDA `lib64` directory to `LD_LIBRARY_PATH`.
- **Slow first launch on CUDA**: Normal for `-virtual` architectures (`sm_50`, `sm_60`, `sm_61`, `sm_70`, `sm_75`, `sm_80`, `sm_90`) — NVIDIA JIT-compiles PTX once and caches the result for subsequent runs.
- **Linux `O_DIRECT` / `io_uring` in Docker**: Pass `--security-opt seccomp=unconfined` (or allow `io_uring_setup` / `io_uring_enter` in your seccomp profile) to enable `io_uring`; otherwise StreamMoE automatically falls back to `io_submit` / `pread`.
