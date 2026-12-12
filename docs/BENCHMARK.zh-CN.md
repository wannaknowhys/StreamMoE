# 布局基准测试 - run_bench.js

[English](BENCHMARK.md) | [简体中文](BENCHMARK.zh-CN.md)

> 状态：**2026-09-09 落地**。测量 C1（逐层 dense）、C2（全局 dense）、专家池
> 常驻 VRAM 单独或组合时吞吐提升多少，并与纯粹原版 llama.cpp 对比。
>
> 相关：`docs/DENSE_PLACEMENT.md`（`--dense-placement`）、`docs/ROUTE_B_GPU_PHASE.md`
> （专家池 / `--expert-pools`）、`tools/run_export.js`（同一套 spec 模型）、
> `docs/TEST_FLOW.md`。

## 1. 指标

`llama-server` 自带 `timings`，runner 读两个数：

- **pp** = prompt processing（prefill，预填充），`timings.prompt_per_second`。
- **tg** = token generation（decode，生成），`timings.predicted_per_second`。

两类任务：

- **single**：第 1 次请求 = **冷启动**（含从磁盘冷载专家），随后 `warmup` 次丢弃，
  再 `repeat` 次取**中位数**。走 `/completion` + `cache_prompt=false`，所以每轮都
  全量重算 prefill。
- **jsonl**：多轮链式，走 `/v1/chat/completions` + `cache_prompt=true`。每轮一条
  JSONL 记录 + 一行屏幕输出，最后一条 summary 记录聚合结果。`prompt_tokens` 是
  该轮**增量**（前缀复用，见 `cache_n`），不是累计上下文长度。

route B 与纯粹原版用同一套方法学。

## 2. Runner

`tools/run_bench.js` 复用 `run_export.js` 的 model/engine/task 笛卡尔 + `${VAR}`
环境变量展开。

```bash
node tools/run_bench.js --models <spec[,...]> --engines <spec[,...]> --tasks <spec[,...]>
                        [--port N] [--health-timeout S] [--out FILE] [--dry-run]
```

- 环境变量：`SM_BENCH_PORT`（默认 8994）、`SM_BENCH_OUT`（默认
  `benchmark/results/bench_<ts>.jsonl`）。
- 每个 run 起一个 server 进程（placement 是进程级参数）。
- 失败（health 超时、提前退出、请求出错）记一条 `FAIL` 后**继续**——这正是矩阵
  容量感知的来源。
- 每个 run 记录 `server_log_tail`，便于查 offload / OOM。
- 结果逐条追加，部分跑批也能留存。

## 3. Spec 结构

四类相互解耦的独立 spec（位于 `tools/run_specs/` 目录下）：

| 类别   | 存放目录 | 键 |
| :----- | :------- | :--- |
| flavor | `tools/run_specs/flavors/` | `flavor`、`bin` &#124; `binPath`、`hasExport?` |
| model  | `tools/run_specs/models/`  | `model`、`modelPath`、`modelCtx?`、`draft?`、`pool?` |
| engine | `tools/run_specs/engines/` | `engine`、`extra?`（纯 placement 拓扑，彻底解耦二进制路径） |
| task   | `tools/run_specs/tasks/`   | `input`、`taskCtx?`，加下面的 single/jsonl/prefill 字段 |

### 上下文协商与参数去重机制
- **双端上下文协商**：`effectiveCtx = Math.min(model.modelCtx ?? 4096, task.taskCtx ?? 4096)`。在尊重模型训练上限的同时，彻底消除上下文溢出与 4-slot 撑爆警告。
- **参数原子去重**：`-c`、`--fit`、`--temp` 等核心参数在 runner 与 engine 之间自动排重，杜绝重复传参告警。
- **条件式导出保护**：`--export-dir` 仅在 `flavor.hasExport === true` 且任务为 prefill 导出时传递。普通生成/多轮评测绝不传 `--export-dir`，消除逐 token 显卡同步开销，恢复满血吞吐。

engine = placement 参数拓扑：
- route B：`extra = ["--expert-backend","--expert-pools","RAM:${pool}[,Vulkan0:N]","--dense-placement","C1:<dev>,C2:<dev>"]`
- 原版：`extra = ["--n-gpu-layers","<N>"]`

task 字段：
- single：`prompt` | `promptFile`、`promptRepeat?`、`nPredict?`、`warmup?`、
  `repeat?`、`ctx?`、`threads?`
- jsonl：`feed:{type:"jsonl", path, maxTurns}`、`nPredict?`、`ctx?`、`threads?`
- prefill：`feed:{type:"prefill", path?, tokens?}`、`nPredict?`、`ctx?`、`threads?`。
  `path` 是 JSON 消息数组，会扁平化成纯文本走 `/completion`（模型无关，tool_calls
  模板不会把它顶掉）；`tokens` 是无 path 时的合成 filler 兜底。`ctx` 不设时按 prompt
  自动放大，但受 `modelCtx` 封顶。

## 4. 布局矩阵（`tools/run_specs/engines/`）

所有 route-B engine spec 纯粹定义拓扑；`${pool}` 来自 model spec。执行二进制统一由 `--flavor <name>` 指定（如 `StreamMoE`、`StreamMoE_dump`）。

| Spec                   | `--dense-placement`     | `--expert-pools`           |
| :--------------------- | :---------------------- | :------------------------- |
| `place-cpu.json`       | `C1:RAM,C2:RAM`         | `RAM:${pool}`              |
| `place-c1.json`        | `C1:Vulkan0,C2:RAM`     | `RAM:${pool}`              |
| `place-c2.json`        | `C1:RAM,C2:Vulkan0`     | `RAM:${pool}`              |
| `place-exp2.json`      | `C1:RAM,C2:RAM`         | `RAM:${pool},Vulkan0:2048` |
| `place-exp5.json`      | `C1:RAM,C2:RAM`         | `RAM:${pool},Vulkan0:5120` |
| `place-c1-exp2.json`   | `C1:Vulkan0,C2:RAM`     | `RAM:${pool},Vulkan0:2048` |
| `place-c2-exp2.json`   | `C1:RAM,C2:Vulkan0`     | `RAM:${pool},Vulkan0:2048` |
| `place-c1c2.json`      | `C1:Vulkan0,C2:Vulkan0` | `RAM:${pool}`              |
| `place-c1c2-exp2.json` | `C1:Vulkan0,C2:Vulkan0` | `RAM:${pool},Vulkan0:2048` |
| `place-c1c2-exp1.json` | `C1:Vulkan0,C2:Vulkan0` | `RAM:${pool},Vulkan0:1024` |
| `place-c2-exp5.json`   | `C1:RAM,C2:Vulkan0`     | `RAM:${pool},Vulkan0:5120` |
| `place-c1c2-exp5.json` | `C1:Vulkan0,C2:Vulkan0` | `RAM:${pool},Vulkan0:5120` |

纯粹原版：`stock-cpu.json`（`-ngl 0`）、`stock-vulkan.json`（`-ngl 99`），都走
`binPath: ${SM_UPSTREAM_BIN}`。

任务：`bench.json`（约 1k token prompt）、`bench_long.json`（`promptRepeat` 约
4k），另有现成的 `en.json` / `cn.json` 多轮集，以及 prefill 任务
`prefill10000.json`（整份聊天快照，约 9-10k）和 `prefill3000.json`（同一快照切
约 3k，适配 olmoe 的 4096 ctx）。

## 5. 私有 env（本机路径不入库）

`private/` 已 gitignore。`private/env.bat` 设模型路径、`SM_UPSTREAM_BIN`（原版
Vulkan 构建）、`SM_PREFILL_10K`（`prefill10000` 用的 ~10.4k token 聊天快照）和
`SM_BENCH_OUT`；`private/bench.bat` 加载后调用 runner。提交的模板是
`scripts/sm_env.example.bat`。

## 6. 结果结构（`benchmark/results/*.jsonl`，已 gitignore）

- single：`{kind:"single", cold, warmup[], steady[], median:{prompt_n,prompt_tps,decode_tps}, server_log_tail}`
- jsonl：每轮一条 `{kind:"turn", turn, prompt_tokens, prompt_tps, decode_tps, gen_n, cache_n}`，
  末尾 `{kind:"summary", turns, total_prompt_tokens, total_gen_tokens,
avg_decode_tps, median_decode_tps, avg_prompt_tps, server_log_tail}`

## 7. 示例

```bat
rem olmoe 上原版 GPU vs CPU
private\bench.bat --models tools\run_specs\models\olmoe.json ^
  --engines tools\run_specs\engines\stock-cpu.json,tools\run_specs\engines\stock-vulkan.json ^
  --tasks tools\run_specs\tasks\bench.json

rem gemma 布局：全 CPU 基线 vs C1+C2+2G 专家进 VRAM
private\bench.bat --models tools\run_specs\models\gemma.json ^
  --engines tools\run_specs\engines\place-cpu.json,tools\run_specs\engines\place-c1c2-exp2.json ^
  --tasks tools\run_specs\tasks\bench_long.json
```

## 8. 注意事项与早期实测

- RX590 8GB（可用约 7GB）：gemma C1+C2 = 2.46GB 放得下；deepseek C1 = 9.9GB 放不
  下，所以 `C1:Vulkan0` 的格预期 `FAIL`（记下、跑批继续）。dense 格用 gemma，C2/专家
  格用 deepseek。
- dense 上 GPU 会重新打开 `op_offload`（Vulkan compute buffer 约 1.3GB），这笔和
  专家池抢同一块显存预算。
- 2026-09-09 冒烟（olmoe，8-token decode）：原版 CPU 52.5 tg vs 原版 Vulkan
  43.5 tg。用 `-lv 4` 确认了 `offloaded 17/17 layers to GPU`（Vulkan0 占 3961 MiB），
  显卡路径是真的；这么小的 decode 受启动开销主导。代表性数字请用 `bench.json` /
  `bench_long.json`。
- **`llama-server` `--cache-ram` 内存开销**：上游 `llama-server` 默认开启
  `--cache-ram 8192`（8 GiB 宿主机 RAM Prompt Cache，按需增长）。单会话 / 单题
  基准几乎不受影响；但在**内存受限的多会话 / 多话题**场景下，务必显式传入
  `--cache-ram 0`（或较小的 MiB 上限），避免缓存快照在 `--expert-pools` 之外
  额外吃到最高 8 GiB 内存。

## 9. 发现记录

### 2026-09-09 - olmoe (1B-7B)，en.json 10 轮，RX590 8GB

10 轮平均（tg = decode tok/s，pp = prefill tok/s）：

| engine          |            tg |            pp | 布局                               |
| :-------------- | ------------: | ------------: | :--------------------------------- |
| stock-cpu       |         42.38 |         102.3 | 原版，CPU                          |
| stock-vulkan    |         41.32 |         221.9 | 原版，全部层 Vulkan0               |
| place-cpu       |         40.00 |         171.5 | route B 基线（dense + 专家全 RAM） |
| place-c2        | 36.87 / 36.54 | 143.7 / 144.6 | C2 进 Vulkan0（跑了两次）          |
| place-c1        |         19.50 |         188.4 | C1 进 Vulkan0                      |
| place-c1c2      |         20.26 |         195.8 | C1+C2 进 Vulkan0                   |
| place-exp2      |         27.03 |         101.3 | 专家 2G VRAM                       |
| place-exp5      |         25.42 |         140.9 | 专家 5G VRAM                       |
| place-c2-exp2   |         28.00 |         101.0 | C2 + 2G 专家                       |
| place-c2-exp5   |         26.21 |         145.8 | C2 + 5G 专家                       |
| place-c1-exp2   |         16.69 |         111.4 | C1 + 2G 专家                       |
| place-c1c2-exp1 |         17.77 |         143.5 | C1+C2 + 1G 专家                    |
| place-c1c2-exp2 |         17.12 |         109.1 | C1+C2 + 2G 专家                    |
| place-c1c2-exp5 |         16.39 |         160.5 | C1+C2 + 5G 专家                    |

初步判断（**不是结论**）：

- **prefill 明显吃 GPU 红利**：原版 102 -> 222 pp，C1+C2 196 pp。
- **decode 在这个模型上不吃**：RX590 与 16 线程 CPU 持平甚至更慢（原版 41.3 vs
  42.4），而 C1 进 VRAM、专家池进 VRAM 都出现较大 decode 损耗（C1 40 -> ~20；专家
  40 -> 25-27；叠加 40 -> 16-17）。
- 疑似原因：1B-active 模型上 GPU decode 本来就不快，加上 route B VRAM 池路径的
  跨设备/同步/搬迁开销；dense C1 上 GPU 还会重新打开 `op_offload`。
- **下一步：换 gemma 重测**（dense 更重、专家更多、C1+C2 能进 VRAM）后再下结论。

### 2026-10-26 - decode 时间到底花在哪（TMR + Vulkan 提交微基准，RX590）

方法：`StreamMoE_dump_dbg`（`STREAM_MOE_TEMP`）+ `STREAM_MOE_TMR=1`、
`STREAM_MOE_TIER2_DEBUG=1`、`STREAM_MOE_TMP_PREWARM=1`；olmoe，`-p hi -n 24`，16 线程。
新增 TEMP 计时桶：`eval`（整个 delegate 调用）、`head`、`dense_tail`、
`fused_tail_head`（decode 桶）。

每 token 分解（ms，23 个 decode token，16 层）：

| 配置 | eval | head | fused tail+head | MoE 闭包（burst） | 其中 `tail_sync` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| place-cpu | 20.6 | 0.4 | 5.5（15 x 0.37） | 12.7（16 x 0.79） | - |
| place-c1（C1 上 GPU） | 75.7 | 2.7 | 49.3（15 x 3.29） | 21.2（16 x 1.33） | - |
| place-exp5（专家上 GPU） | 60.0 | 1.1 | 19.4（15 x 1.29） | 37.3（16 x 2.33） | 31.6（16 x 1.98） |
| place-c1c2-exp5 | 80.8 | 40.8（16 x 2.55） | -（Tier-2 融合 tail） | 40.1（16 x 2.50） | 31.6 |

提交微基准（`diagnostics/vk_launch_probe.cpp`，
`build.bat harness StreamMoE vk_launch_probe`，图 = N 个小 F32 add）：

| 单图节点数 | Vulkan0（ms） | CPU（ms） |
| ---: | ---: | ---: |
| 1 | 0.20 | 0.003 |
| 8 | 0.51 | 0.010 |
| 38 | 2.13 | 0.039 |
| 76 | 4.02 | 0.077 |
| 38 个 op 拆成 38 次单节点图 | 6.65 | 0.363 |
| 仅 async 入队（38 节点） | 0.42 | 0.28 |

结论：

- 该驱动下**一次 Vulkan 图提交 ≈ 0.17 ms 固定 + 每节点 ≈ 51 µs**；把 38 个 op 拆成
  38 次提交要 3.1 倍代价（6.65 vs 2.13 ms）。
- route-B 每层 2 张设备图（head ≈ 46 节点；MoE+tail ≈ 35-60 节点），按 ~51 µs/节点
  正好是 2.5-3.3 ms/图，与 TMR 完全对上。**瓶颈是逐节点 dispatch，不是软件结构。**
- 原版 vulkan 的 41 t/s 在这里同样是 dispatch-bound（入队 ~11 µs/节点），所以 RX590
  Vulkan 在这个模型上的上限大致就是 20-40 t/s，即使零断点。
- 结果：这个 GPU 上 1B-active 模型 decode 仍是 CPU 快（place-cpu 39 t/s）；GPU 放置
  的收益在 prefill（c1c2-exp5 pp 383.6 vs CPU 177.8），不在 decode。
- P100/CUDA 目标必须先用同一个探针测：若每节点 ~3 µs，当前 2 图/层只值 ~0.3 ms，
  流式结构没问题；若仍是几十 µs，则**按 (layer, stage) 做 CUDA graph 捕获/重放**才是
  结构性解。
