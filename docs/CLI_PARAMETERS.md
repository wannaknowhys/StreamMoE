[English](CLI_PARAMETERS.md) | [简体中文](CLI_PARAMETERS.zh-CN.md)

# StreamMoE Unified CLI Parameters (Route B Placement)

## 1. Design Principles

StreamMoE uses an orthogonal **`[scope] x [resource]`** CLI design for Route B placement:

- **Main model** flags have no scope prefix (`--dense-placement`, `--expert-pools`, `--expert-files`).
- **Draft model** flags consistently take the `draft-` prefix (`--draft-dense-placement`, `--draft-expert-pools`).
- **Single placement model**: Both main and draft models share the exact same `C1:<dev>,C2:<dev>[,KV:<dev>]` dense syntax (`KV` defaults to `C1` when omitted) and `<DEV>:<MB>[,...]` multi-tier expert pool syntax.
- **Decoupled draft dense and draft expert pools**: Under `--expert-backend`, `--draft-dense-placement` works with or without `--draft-expert-pools`.
- **No legacy bloat**: Superseded `--moe-*` pool aliases and `--kv-placement` have been removed.

## 2. Canonical Parameter Reference

### 2.1 Core & Placement Flags

| Resource Dimension | Main Model | Draft Model | Format | Semantics |
| :--- | :--- | :--- | :--- | :--- |
| **Route B Opt-in** | `--expert-backend` | *(shared)* | flag | Enables StreamMoE Route B backend (also auto-enabled when `--expert-pools` is specified). |
| **Dense + KV Placement** | `--dense-placement` | `--draft-dense-placement` | `C1:<dev>,C2:<dev>[,L<a>[-<b>]:<dev>...][,EMBD:<dev>][,HEAD:<dev>][,KV:<dev>]` | `C1` = per-layer dense weights; `C2` (alias `GLOBAL`) = default for global dense weights; `EMBD` = input `token_embd` override (falls back to `C2`/`GLOBAL`); `HEAD` = output head (`output`/`output_norm`) override (falls back to `C2`/`GLOBAL`; note: tied-embedding models such as Gemma 4 keep `output` on `HEAD` and load a duplicate `token_embd` on `EMBD`, so keep `C2:<dev>` for tied models); `KV` = long-growing O(`n_ctx`) KV caches (full-attention KV, `swa_full`, DSV4 `csa`/`hca`/`lid`; defaults to `C1` when omitted). Small fixed-size O(1) states (DeltaNet/SSM recurrent state, non-full SWA KV, DSV4 `comp_state`) always follow `C1`. `<dev>` = `RAM` \| `CPU` \| `Vulkan0` \| `CUDA0` \| ... Empty = all dense on CPU. |
| **MoE Expert Pools** | `--expert-pools` | `--draft-expert-pools` | `<DEV>:<MB>[,...]` | Multi-tier expert residency pools (e.g. `RAM:71680,Vulkan0:5120`). `0` = auto (main RAM: 75% free RAM; draft RAM: full resident, no eviction). |
| **Multi-file Shards** | `--expert-files` | — | `path1;path2;...` | Semicolon-separated extra v2/v3-chunk strip files beyond `-m` (soft-RAID0). |
| **PLE / Engram Cache** | `--ple-cache` | — | `RAM:<MB>` \| `direct` | Bounded RAM + Direct I/O cache for PLE/Engram tables (e.g. `RAM:2048`, Aging-LFU eviction, zero mmap); `direct` or `RAM:0` enables zero-cache direct-read mode. |
| **Skip Startup Warmup** | `--no-moe-warmup` | *(shared)* | flag | Disables background `.est`-ordered expert pool warmup on startup. |
| **Sync Startup Preload** | `--moe-preload` | *(shared)* | flag | Blocks on startup until `.est`-ordered expert pool warmup (RAM + VRAM) completes before serving (useful for warm first-turn benchmarks; default remains async background warmup). |

### 2.2 Auxiliary & Debug Flags

| Flag | Format | Semantics |
| :--- | :--- | :--- |
| `--prompt-log` | `PATH` | Append every `/v1/chat/completions` request body to `PATH`. |
| `--export-dir` | `DIR` | Export prefill/embedding/top-4 logits (`STREAM_MOE_PREFILL_EXPORT`). |
| `--prefill-from` | `PATH` | Prefill-only mode: load tokens (`.bin` u32 array or `.txt`), prefill KV, export, and exit. |

**Environment variables (diagnostic)**:
- `STREAM_MOE_DUMP_IDS=<path>`: Writes a binary `SMID` v1 routing trace (`magic="SMID"`, `version=1`, `n_layer`, `n_expert`, followed by per-step routed expert IDs) for offline cache policy simulation. Unset or empty disables dumping with zero overhead.

### 2.3 Recommended Upstream `llama-server` Memory-Bound Flags

> [!IMPORTANT]
> **Memory-constrained deployments MUST pass `--cache-ram 0` (or a small MiB cap such as `--cache-ram 512`).**
> Upstream `llama-server` defaults to `--cache-ram 8192` (8 GiB host RAM prompt cache). Allocation is lazy (0 bytes at startup), so single-conversation / single-prompt runs stay small, **but** across multiple independent conversations or topics `server_prompt_cache` accumulates historical KV snapshots up to 8192 MiB **independently of `--expert-pools`**—even on small-KV models (its token limit scales dynamically to fill `limit_size`). On a host with a tight expert budget (e.g. `--expert-pools RAM:6144`), omitting `--cache-ram 0` can silently grow total physical RAM to `6 + 8 = 14 GiB` or push working memory into swap.

Companion upstream flags for tight memory budgets or strict cross-request isolation:
- `--cache-ram 0` (alias `-cram 0`): Disables the server-level RAM prompt cache (`8192` MiB default, `-1` = unlimited).
- `-np 1` (`--parallel 1`): Fixes server slots to 1 (`-1` auto defaults to `4` slots + `kv_unified`), eliminating multi-slot batch sharing and reserving the entire `-c` context for one sequence.
- `--no-context-shift`: Already default (`false`); explicitly prevents silent middle-context dropping when hitting `n_ctx`.

## 3. Validation & Runtime Behavior

1. **Main model exclusivity**: Under `--expert-backend`, standard llama.cpp main-model placement flags (`-ngl`, `--device`, `--main-gpu`, `--split-mode`, `--tensor-split`, `--cpu-moe`, `-ncmoe`, `-ot`, `--kv-offload`, `--op-offload`, `--no-host`, `--fit on`) are rejected.
2. **Draft model placement under `--expert-backend`**:
   - Specifying `--draft-dense-placement` or `--draft-expert-pools` rejects standard llama.cpp draft placement flags (`-ngld`, `--device-draft`, `--spec-draft-override-tensor`, `-cmoed`, `-ncmoed`).
   - **With `--draft-expert-pools`**: draft MoE experts use the StreamMoE pool; draft dense + KV follow `--draft-dense-placement` (empty = CPU/RAM).
   - **Without `--draft-expert-pools` (decoupled `--draft-dense-placement`)**: draft dense + KV follow `--draft-dense-placement`, while any draft MoE experts stay natively on CPU (`llm_ffn_exps_cpu_override()`, zero Route B callback overhead).
   - If neither `--draft-dense-placement` nor `--draft-expert-pools` is set, standard llama.cpp draft flags (e.g. `-ngld 0`) remain permitted.
3. **Automatic Vulkan `maxBufferSize` lifting**: Whenever `Vulkan*` appears in `--expert-pools`, `--draft-expert-pools`, `--dense-placement`, or `--draft-dense-placement`, `GGML_VK_FORCE_MAX_BUFFER_SIZE` is lifted to the running maximum (`>= 4352 MiB` for Vulkan dense, or `max(3072 MiB, requested_MB + 256 MiB)` for Vulkan pools) before backend initialization so RX 590-class Maintenance4 limits do not falsely reject valid buffers.

## 4. Removed Legacy Flags

| Removed Flag | Replacement |
| :--- | :--- |
| `--moe-expert-pools` | `--expert-pools` |
| `--moe-draft-expert-pools` | `--draft-expert-pools` |
| `--moe-draft-dense-placement` | `--draft-dense-placement` |
| `--expert-model-files` | `--expert-files` |
| `--moe-ram-pool <MB>` | `--expert-pools RAM:<MB>` |
| `--moe-vram-pool <MB>` | `--expert-pools Vulkan0:<MB>` |
| `--moe-draft-ram-pool <MB>` | `--draft-expert-pools RAM:<MB>` |
| `--moe-draft-vram-pool <MB>` | `--draft-expert-pools Vulkan0:<MB>` |
| `--kv-placement` | `--dense-placement C1:<dev>,C2:<dev>,KV:<dev>` (defaults to `C1` when `KV:` is omitted) |

## 5. Examples

### DeepSeek main on P100 + RAM, `dspark` dense on P100 + native CPU experts
```bash
llama-server --expert-backend --fit off   -m D:/AI_LLM/.../DeepSeek-v3c-00001.gguf   --expert-files N:/AI_LLM/.../DeepSeek-v3c-00002.gguf   --dense-placement C1:CUDA0,C2:CUDA0   --expert-pools RAM:71680   --model-draft N:/AI_LLM/.../dspark-Q8_0.gguf   --draft-dense-placement C1:CUDA0,C2:CUDA0   --spec-type draft-dspark
```

### DeepSeek main on P100 + RAM, `dspark` dense on RX 590 + native CPU experts
```bash
llama-server --expert-backend --fit off   -m D:/AI_LLM/.../DeepSeek-v3c-00001.gguf   --expert-files N:/AI_LLM/.../DeepSeek-v3c-00002.gguf   --dense-placement C1:CUDA0,C2:CUDA0   --expert-pools RAM:71680   --model-draft N:/AI_LLM/.../dspark-Q8_0.gguf   --draft-dense-placement C1:Vulkan0,C2:Vulkan0   --spec-type draft-dspark
```

### DeepSeek main on P100 + RAM, `dspark` experts on RX 590 + RAM, dense in RAM
```bash
llama-server --expert-backend --fit off   -m D:/AI_LLM/.../DeepSeek-v3c-00001.gguf   --expert-files N:/AI_LLM/.../DeepSeek-v3c-00002.gguf   --dense-placement C1:CUDA0,C2:CUDA0   --expert-pools RAM:71680   --model-draft N:/AI_LLM/.../dspark-Q8_0.gguf   --draft-expert-pools Vulkan0:4096,RAM:4096   --spec-type draft-dspark
```
