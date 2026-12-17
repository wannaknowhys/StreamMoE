# Flexible MoE Routing (`STREAM_MOE_FLEX_ROUTE`)

> 中文版见 [FLEX_ROUTE.zh-CN.md](FLEX_ROUTE.zh-CN.md)

## Overview

`STREAM_MOE_FLEX_ROUTE` is an experimental runtime override for MoE top-$k$ expert routing in StreamMoE. It supports static, per-layer, and dynamic per-token active expert counts $r \in [1, k_{\text{max}}]$ (including expanding beyond a model's training $k_{\text{train}}$ up to 16+) without modifying model weights or `third_party/llama.cpp`.

### Environment Variable Syntax

```text
STREAM_MOE_FLEX_ROUTE="mode=<spec>;norm=<mode>"
```

- **Modes (`mode=...`)**:
  - `static:<k>` — Fixed active experts $k$ across all layers (zero host roundtrip; static top-$k$ slicing + normalization).
  - `layer:<k0,k1,...>` — Per-layer fixed active expert count.
  - `dyn_rel:<ratio>:<k_min>:<k_max>` — Per-token dynamic selection keeping experts with $p_i \ge \text{ratio} \cdot p_0$, clamped to $[k_{\text{min}}, k_{\text{max}}]$.
  - `dyn_cum:<mass>:<k_min>:<k_max>` — Per-token cumulative probability threshold, clamped to $[k_{\text{min}}, k_{\text{max}}]$.
- **Weight Normalization (`norm=...`)**:
  - `eq4` — Divide selected weights by $\sum_{j=0}^{k_{\text{train}}-1} p_j$ (preserves original top-$k_{\text{train}}$ scale; boosts routed sum $> 1$ when $r > k_{\text{train}}$, decays naturally when $r < k_{\text{train}}$).
  - `clip` — Hybrid normalization: divide by $\sum_{j=0}^{\max(r, k_{\text{train}})-1} p_j$. Caps expanded sum at $1$ when $r > k_{\text{train}}$ while preserving `eq4` natural decay when $r \le k_{\text{train}}$. Note that when $k_{\text{max}} \le k_{\text{train}}$, `clip` and `eq4` are mathematically identical.
  - `sum1` — Plain renormalization over the $r$ selected experts ($\sum_{j=0}^{r-1} w_j = 1$).

### Implementation Highlights

- **Model-agnostic**: Reads $k_{\text{train}}$ dynamically from model hyperparameters (not hardcoded to 8); compatible with shared-expert architectures (DeepSeek / Gemma / Qwen).
- **Auto `kv_override` & `mmid.cu` safety**: Automatically overrides GGUF `expert_used_count` when $k_{\text{max}} > k_{\text{train}}$, rounding up to `ggml-cuda/mmid.cu`-specialized widths (`{2, 4, 6, 8, 10, 16, 32}`) to avoid upstream generic `<0>` prefill corruption.
- **Zero-roundtrip & P3A compaction**: Static mode runs without extra host roundtrips; dynamic mode compacts P3A active slots and coalesces async weight uploads.
- **Default-off zero overhead**: When `STREAM_MOE_FLEX_ROUTE` is unset, baseline execution is unaffected (`dsh5` 5-step total: `69.29s` vs `69.85s` pre-feature baseline, `-0.8%`).

## Evaluation Conclusions (`Qwen4-35B-A3B` on DDR4-3600 Offload)

Hardware & runtime: Ryzen 9 5950X, 128 GB DDR4-3600, RTX 5070 Ti 16 GB, `Qwen4-35B-A3B-UD-Q4_K_XL`, `--expert-pools CUDA0:11520,RAM:24576 --spec-type draft-mtp`, deterministic greedy (`temperature=0.0, top_k=1`).

### 1. Full 30-Problem Math Benchmark (`tasks-30.json`: 15 AMC23 + 15 AIME24, `max_tokens=4096`)

| Config | Score (AMC / AIME) | Flips vs `base8` | Total Tokens (vs `base8`) | Shorter on Both-Stop | Truncated (4096) | Wall Time (vs `base8`) | Effective Speed |
|---|---:|---|---:|---:|---:|---:|---:|
| **`base8`** | **27/30** (15/15, 12/15) | — | 44,708 | — | **3** | **810.5s** | **55.2 t/s** |
| `static16_eq4` (`static:16;norm=eq4`) | 26/30 (14/15, 12/15) | +0 / -1 (`AMC23-08`) | **44,086 (-1.4%)** | **18/27** | **3** | 972.7s (+20.0%) | 45.3 t/s (-17.9%) |
| `dyn_6_12_clip` (`dyn_rel:0.45:6:12;norm=clip`) | 24/30 (13/15, 11/15) | +1 (`AIME24II-02`) / -4 | 53,109 (+18.8%) | 11/24 | 5 | 1026.8s (+26.7%) | 51.7 t/s (-6.3%) |

### 2. 8-Way Exploratory Sweep (10 Hardest AMC23/AIME24 Problems, `max_tokens=2560`)

| Config | Spec | Score | Total Tokens | Truncated (2560) | Wall Time | Effective Speed |
|---|---|---:|---:|---:|---:|---:|
| `base8` | baseline (`k=8`) | 6/10 | 19,111 | 4 | 352.3s | 54.2 t/s |
| `static16_eq4` | `static:16;norm=eq4` | 6/10 | 17,866 (-6.5%) | 3 | 398.5s (+13.1%) | 44.8 t/s (-17.3%) |
| `static12_eq4` | `static:12;norm=eq4` | 5/10 | 18,226 (-4.6%) | 5 | 380.4s (+8.0%) | 47.9 t/s (-11.6%) |
| `dyn_8_16_eq4` | `dyn_rel:0.45:8:16;norm=eq4` | 5/10 | 18,722 (-2.0%) | 5 | 386.4s (+9.7%) | 48.5 t/s (-10.5%) |
| `dyn_8_16_clip` | `dyn_rel:0.45:8:16;norm=clip` | 6/10 | 18,685 (-2.2%) | 4 | 384.8s (+9.2%) | 48.6 t/s (-10.3%) |
| `dyn_6_12_clip` | `dyn_rel:0.45:6:12;norm=clip` | 7/10 | 19,139 (+0.1%) | 4 | 372.5s (+5.7%) | 51.4 t/s (-5.2%) |
| `dyn_4_8_eq4` | `dyn_rel:0.55:4:8;norm=eq4` (`=clip`) | 5/10 | 19,794 (+3.6%) | 5 | 348.7s (-1.0%) | 56.8 t/s (+4.8%) |
| `dyn_4_8_sum1` | `dyn_rel:0.55:4:8;norm=sum1` | 6/10 | 20,410 (+6.8%) | 5 | 369.1s (+4.8%) | 55.3 t/s (+2.0%) |

### Practical Takeaways

1. **Use native `k=8` (`base8`) as the default for `Qwen4-35B-A3B` on DDR4 offload**: It achieves both the highest accuracy (`27/30`) and the lowest end-to-end wall time (`810.5s`, `55.2 t/s`).
2. **`static16_eq4` shortens CoT on most problems, but loses on DDR4 offload wall time**: Across the 27 mutually completed problems, `static16_eq4` used fewer tokens on `18/27` (`-11.5%` excluding one `AMC23-02` outlier), consistent with full-VRAM community reports. However, it gave no net accuracy gain (`26/30` vs `27/30`) and doubling active experts hits DDR4-3600 offload bandwidth (`-17.9%` t/s), making total wall time `+20.0%` slower.
3. **Dynamic shrinking (`k < 8`) risks CoT inflation**: Allowing `k` to drop below `k_train=8` (`dyn_6_12_clip`, `dyn_4_8_*`) increases per-token speed slightly, but induces longer reasoning chains and extra 4096-token loops (`+18.8%` tokens on `dyn_6_12_clip`; `+20.5%` AMC tokens on `dyn_4_8_sum1`), erasing the bandwidth gain. When shrinking is used, `eq4`/`clip` causes less CoT bloat than `sum1`.
4. **Keep the implementation as an opt-in research/tuning feature**: The code remains clean, disabled by default with zero baseline overhead, and ready for future MoE models with flatter routing distributions or full-VRAM setups.
