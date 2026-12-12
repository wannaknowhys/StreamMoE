# StreamMoE 统一 CLI 参数规范（Route B 放置体系）

## 1. 设计原则

StreamMoE Route B 采用正交的 **`[作用域] × [资源维度]`** 命名体系：

- **主模型**参数无作用域前缀（`--dense-placement`、`--expert-pools`、`--expert-files`）。
- **草稿模型**参数统一带 `draft-` 前缀（`--draft-dense-placement`、`--draft-expert-pools`）。
- **统一心智模型**：主模型与草稿模型共用 `C1:<dev>,C2:<dev>[,KV:<dev>]`（未指定 `KV` 时默认跟随 `C1`）和 `<DEV>:<MB>[,...]` 多层专家池语法。
- **草稿 dense 与专家池解耦**：在 `--expert-backend` 下，`--draft-dense-placement` 可独立于 `--draft-expert-pools` 使用。
- **无历史包袱**：已彻底移除旧的 `--moe-*` 别名与 `--kv-placement`。

## 2. 规范参数总表

### 2.1 核心与放置参数

| 资源维度 | 主模型 | 草稿模型 | 格式 | 语义 |
| :--- | :--- | :--- | :--- | :--- |
| **Route B 总开关** | `--expert-backend` | *(共用)* | flag | 启用 StreamMoE Route B 后端（指定 `--expert-pools` 时自动启用） |
| **Dense + KV 放置** | `--dense-placement` | `--draft-dense-placement` | `C1:<dev>,C2:<dev>[,KV:<dev>]` | `C1` = 逐层 dense 权重；`C2`（别名 `GLOBAL`）= 输出与词嵌入 dense 权重；`KV` = 随 `n_ctx` 增长的 O(`n_ctx`) 长缓存（全注意力 KV、`swa_full`、DSV4 `csa`/`hca`/`lid`，省略时默认跟随 `C1`）；小尺寸固定 O(1) 状态（DeltaNet/SSM 递归状态、非全量 SWA KV、DSV4 `comp_state`）始终跟随 `C1`。`<dev>` = `RAM` \| `CPU` \| `Vulkan0` \| `CUDA0` \| ... 留空 = 全部在 CPU |
| **MoE 专家池** | `--expert-pools` | `--draft-expert-pools` | `<DEV>:<MB>[,...]` | 多层专家常驻池（如 `RAM:71680,Vulkan0:5120`）。`0` = 自动（主模型 RAM 为可用内存 75%；草稿 RAM 为全常驻不驱逐） |
| **多分片文件** | `--expert-files` | — | `path1;path2;...` | 分号分隔的额外 v2/v3-chunk 分片文件（软 RAID0） |

### 2.2 辅助与调试参数

| 参数 | 格式 | 语义 |
| :--- | :--- | :--- |
| `--prompt-log` | `PATH` | 追加记录每次 `/v1/chat/completions` 请求体 |
| `--export-dir` | `DIR` | 导出 prefill / embedding / top-4 logits（`STREAM_MOE_PREFILL_EXPORT`） |
| `--prefill-from` | `PATH` | prefill-only 模式：读取 `.bin`/`.txt`，灌入并导出 KV 后退出 |

**调试环境变量**：
- `STREAM_MOE_DUMP_IDS=<path>`：将每步路由命中的专家 ID 以二进制 `SMID` v1 格式（头部含 `magic="SMID"`、`version=1`、`n_layer`、`n_expert`）落盘，用于离线缓存策略回放模拟；未设置或为空时零开销关闭。

## 3. 校验与运行时行为

1. **主模型互斥**：启用 `--expert-backend` 后，拒绝标准 llama.cpp 主模型放置参数（`-ngl`、`--device`、`--main-gpu`、`--split-mode`、`--tensor-split`、`--cpu-moe`、`-ncmoe`、`-ot`、`--kv-offload`、`--op-offload`、`--no-host`、`--fit on`）。
2. **草稿模型规则（在 `--expert-backend` 下）**：
   - 指定 `--draft-dense-placement` 或 `--draft-expert-pools` 时，拒绝标准 llama.cpp 草稿放置参数（`-ngld`、`--device-draft`、`--spec-draft-override-tensor`、`-cmoed`、`-ncmoed`）。
   - **配合 `--draft-expert-pools`**：草稿 MoE 专家走 StreamMoE 池；草稿 dense + KV 按 `--draft-dense-placement` 放置（留空 = CPU/RAM）。
   - **独立使用 `--draft-dense-placement`（不传 `--draft-expert-pools`）**：草稿 dense + KV 按 `--draft-dense-placement` 放置，若草稿含 MoE 专家则通过 `llm_ffn_exps_cpu_override()` 原生常驻 CPU（零 Route B 回调开销）。
   - 两者均未指定时，仍兼容标准 llama.cpp 草稿参数（如 `-ngld 0`）。
3. **Vulkan `maxBufferSize` 自动抬升**：只要 `--expert-pools`、`--draft-expert-pools`、`--dense-placement` 或 `--draft-dense-placement` 中出现 `Vulkan*`，即在后端初始化前将 `GGML_VK_FORCE_MAX_BUFFER_SIZE` 抬升至历史最大值（Vulkan dense 至少 `4352 MiB`，Vulkan 池为 `max(3072 MiB, 请求 MB + 256 MiB)`），避免 RX 590 驱动的 ~2 GB Maintenance4 上限误拒合法 buffer。

## 4. 已移除的旧参数对照

| 已移除旧参数 | 替代参数 |
| :--- | :--- |
| `--moe-expert-pools` | `--expert-pools` |
| `--moe-draft-expert-pools` | `--draft-expert-pools` |
| `--moe-draft-dense-placement` | `--draft-dense-placement` |
| `--expert-model-files` | `--expert-files` |
| `--moe-ram-pool <MB>` | `--expert-pools RAM:<MB>` |
| `--moe-vram-pool <MB>` | `--expert-pools Vulkan0:<MB>` |
| `--moe-draft-ram-pool <MB>` | `--draft-expert-pools RAM:<MB>` |
| `--moe-draft-vram-pool <MB>` | `--draft-expert-pools Vulkan0:<MB>` |
| `--kv-placement` | 已移除（KV Cache 统一跟随 `--dense-placement` 中的 `C1`） |

## 5. 典型用法示例

### DeepSeek 主模型放 P100 + RAM，`dspark` dense 放 P100 + 原生 CPU 专家
```bash
llama-server --expert-backend --fit off   -m D:/AI_LLM/.../DeepSeek-v3c-00001.gguf   --expert-files N:/AI_LLM/.../DeepSeek-v3c-00002.gguf   --dense-placement C1:CUDA0,C2:CUDA0   --expert-pools RAM:71680   --model-draft N:/AI_LLM/.../dspark-Q8_0.gguf   --draft-dense-placement C1:CUDA0,C2:CUDA0   --spec-type draft-dspark
```

### DeepSeek 主模型放 P100 + RAM，`dspark` dense 放 RX 590 + 原生 CPU 专家
```bash
llama-server --expert-backend --fit off   -m D:/AI_LLM/.../DeepSeek-v3c-00001.gguf   --expert-files N:/AI_LLM/.../DeepSeek-v3c-00002.gguf   --dense-placement C1:CUDA0,C2:CUDA0   --expert-pools RAM:71680   --model-draft N:/AI_LLM/.../dspark-Q8_0.gguf   --draft-dense-placement C1:Vulkan0,C2:Vulkan0   --spec-type draft-dspark
```

### DeepSeek 主模型放 P100 + RAM，`dspark` 专家放 RX 590 + RAM，dense 留 RAM
```bash
llama-server --expert-backend --fit off   -m D:/AI_LLM/.../DeepSeek-v3c-00001.gguf   --expert-files N:/AI_LLM/.../DeepSeek-v3c-00002.gguf   --dense-placement C1:CUDA0,C2:CUDA0   --expert-pools RAM:71680   --model-draft N:/AI_LLM/.../dspark-Q8_0.gguf   --draft-expert-pools Vulkan0:4096,RAM:4096   --spec-type draft-dspark
```
