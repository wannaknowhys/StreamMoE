[English](README.md) | [简体中文](README.zh-CN.md)

# StreamMoE

**StreamMoE** is a memory-bounded Mixture-of-Experts (MoE) inference engine. For
large MoE models (DeepSeek-V4 / Qwen2-MoE / Mixtral) it keeps physical memory
bounded by routing **expert weights away from `mmap`** into a compact private
slot pool (custom ggml backend handling `MUL_MAT_ID`), while dense layers keep
the default `llama.cpp` behavior.

---

## Key Features

1. **Real inference engine**: vendored libllama drives the full forward pass across modern MoE architectures (DeepSeek-V4, Qwen4, Gemma-4, OLMoE, Mixtral).
2. **MoE without `mmap` (Route B)**: expert weights live in a self-managed multi-tier slot pool (`--expert-pools RAM:...,CUDA0:...,Vulkan0:...`) backed by async Direct I/O (DIO) and GPU DMA, keeping physical memory bounded by your pool budget while remaining numerically equivalent to the stock graph.
3. **Orthogonal dense, KV & PLE placement**: control per-layer dense (`C1`), global dense (`C2`), and long-growing KV caches (`KV:<dev>`) via `--dense-placement C1:<dev>,C2:<dev>[,KV:<dev>]`, plus bounded or zero-cache DIO PLE/Engram tables via `--ple-cache`.
4. **On-demand loading + adaptive eviction & prefetch**: hits execute immediately on CPU/CUDA/Vulkan via compact bucket execution; misses prefetch asynchronously with exclusive VRAM/RAM promotion/demotion and EST1/Markov eviction.
5. **OpenAI-compatible API server**: upstream `llama-server` with dynamic backend DLLs (`ggml-cuda.dll`, `ggml-vulkan.dll`, `ggml-cpu-*.dll`) and Route B injected via `--expert-backend` — `/v1/chat/completions` (SSE), `/v1/completions`, `/v1/models`, `/health`, `/metrics`, `/slots`.
6. **Interactive REPL CLI**: upstream `llama-cli` with the Route B plugin for single-shot or multi-turn streaming chat.
7. **Speculative decoding**: supports built-in MTP (`--spec-type draft-mtp`) as well as external DSpark / DFlash / draft models via decoupled `--draft-dense-placement` and `--draft-expert-pools`.

---

## Toolchain & Documentation

- Prebuilt release packages, prerequisites & quick start: [`docs/RELEASE_GUIDE.md`](docs/RELEASE_GUIDE.md) ([简体中文](docs/RELEASE_GUIDE.zh-CN.md))
- Canonical CLI placement reference: [`docs/CLI_PARAMETERS.md`](docs/CLI_PARAMETERS.md) ([简体中文](docs/CLI_PARAMETERS.zh-CN.md))
- Qwen4-35B-A3B (128K / 256K / 1M) & Phase 1–4 benchmarks: [`docs/QWEN4_35B_A3B_BENCHMARK.md`](docs/QWEN4_35B_A3B_BENCHMARK.md)
- Project layout & build tags: [`docs/PROJECT_STRUCTURE.md`](docs/PROJECT_STRUCTURE.md)
- Placement benchmark runner (`tools/run_bench.js`): [`docs/BENCHMARK.md`](docs/BENCHMARK.md) ([简体中文](docs/BENCHMARK.zh-CN.md))

| Binary | Description | Status |
| :--- | :--- | :--- |
| **`build/StreamMoE/llama-build/bin/llama-cli.exe`** | Upstream CLI + Route B plugin (dynamic backend DLLs) | **Ready** |
| **`build/StreamMoE/llama-build/bin/llama-server.exe`** | Upstream OpenAI-compatible HTTP/SSE server + Route B plugin | **Ready** |
| **`build/StreamMoE/bin/stream_moe_convert.exe`** | 4KB-aligned v2 / v3 / v3chunk GGUF optimizer (`build.bat convert`) | **Ready** |
| **`tools/run_bench.js`** | Multi-dimensional placement & throughput benchmark runner | **Ready** |

---

## Build & Test Instructions

### Prerequisites

- Clang / LLVM (supporting C++17 and OpenMP), CMake, and Ninja (CUDA Toolkit optional for `CUDA0` support)
- Windows (`build.bat`) or Linux / POSIX (`Makefile`)

### Windows Build

```powershell
# Flagship dynamic multi-DLL build (Route B + Vulkan + CUDA; `main` aliases to `StreamMoE`)
.\build.bat llamalibs StreamMoE

# Atomic triple-build for regression suites (StreamMoE + StreamMoE_dump + upstream_dump)
.\build.bat llamalibs dual

# Build the 4KB-aligned GGUF converter (stream_moe_convert.exe)
.\build.bat convert StreamMoE

# Run iron-rule tensor guard + unit tests (7/7 PASS; 8/8 with CUDA)
.\build.bat test StreamMoE

# Clean build artifacts (all tags)
.\build.bat clean
```

### Linux Build

```bash
make apply-patches
make llamalibs
make convert
make test
```

---

## Usage

> Both executables are upstream `llama-cli` / `llama-server` with the Route B plugin injected. Enable the expert pool with `--expert-backend` (or `--expert-pools ...`). MoE models should pass `--fit off --no-warmup` to skip the empty startup forward pass and avoid cold disk reads at boot. See [`docs/CLI_PARAMETERS.md`](docs/CLI_PARAMETERS.md) for the full placement matrix.

### 1. Interactive Multi-Turn CLI Mode

```powershell
# Launch interactive REPL with a bounded RAM + CUDA0 expert pool
build\StreamMoE\llama-build\bin\llama-cli.exe `
    -m "<path/to/model.gguf>" `
    --expert-backend --fit off --no-warmup `
    --dense-placement C1:CUDA0,C2:CUDA0 `
    --expert-pools CUDA0:8192,RAM:8192 `
    -c 16384 -t 16 `
    -p "Hello" -i
```

### 2. OpenAI-Compatible API Server Mode

```powershell
# Start HTTP/SSE API server on port 8080 (add --cache-ram 0 on memory-constrained hosts)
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
> **Memory-constrained hosts: explicitly set `--cache-ram 0` (or a small cap like `--cache-ram 512`) on `llama-server`.**
> Upstream `llama-server` enables a **8192 MiB (`8 GiB`)** host RAM prompt cache (`--cache-ram 8192`) by default. It allocates 0 bytes at startup, but across multiple independent conversations or topics it keeps accumulating historical KV snapshots up to 8 GiB **on top of `--expert-pools RAM:<MB>`** (even for models with small per-request KV). If you cap RAM experts at e.g. `RAM:6144`, omitting `--cache-ram 0` can allow total physical RAM usage to reach `6 + 8 = 14 GiB`.

#### API Endpoints (upstream `llama-server`)

- `POST /v1/chat/completions` (OpenAI format, supports `"stream": true`)
- `POST /v1/completions`
- `GET /v1/models`
- `GET /health`
- `GET /metrics` / `GET /slots` (upstream observability)

---

## License

MIT License.
