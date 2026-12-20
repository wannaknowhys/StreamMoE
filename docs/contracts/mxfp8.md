# MXFP8 Tensor Type Contract

Custom vendored `GGML_TYPE_MXFP8` (`144`) support for lossless OCP MXFP8 (E4M3 + UE8M0) storage and CPU/PLE dequantization, primarily targeting DeepSeek-V4.1 Engram / PLE tables (`33 B / 32 elements`, halving storage from `366.22 GiB` in BF16 to `188.83 GiB` lossless).

## Format & Semantics

- **Type ID**: `GGML_TYPE_MXFP8 = 144` (`GGML_TYPE_COUNT = 145`), placed in the private high-ID range immediately after `GGML_TYPE_PTQ1_0 = 143` to avoid colliding with future upstream IDs.
- **Block Layout (`block_mxfp8`)**: `QK_MXFP8 = 32`, `sizeof(block_mxfp8) = 33` bytes (`uint8_t e` E8M0 scale followed by `uint8_t qs[32]` FP8 E4M3FN elements).
- **Dequantization (`to_float`)**: `dequantize_row_mxfp8` computes `ggml_f8_e4m3_to_fp32(qs[j]) * GGML_E8M0_TO_FP32(e)`, matching PyTorch `float8_e4m3fn * exp2(e - 127)` bit-for-bit.
- **Supported Ops**:
  - `to_float` / `from_float_ref` / `quantize_mxfp8` / `ggml_validate_row_data`
  - `GGML_OP_GET_ROWS` on CPU (and `ple_cache` via `type_traits->to_float`, serving any downstream GPU/CPU backend as `F32`)
  - `GGML_OP_CPY` / `GGML_OP_DUP` on CPU from `MXFP8` to `F32`, `F16`, and `BF16` (and `F32/F16/BF16` to `MXFP8` via `quantize_row_mxfp8`)
  - `GGML_OP_MUL_MAT` / `GGML_OP_MUL_MAT_ID` explicitly return `false` in `ggml_backend_cpu_supports_op` (`vec_dot = NULL`).
- **Converter**: `gguf-py` registers `GGMLQuantizationType.MXFP8 = 144` (`(32, 33)`). `convert_hf_to_gguf.py` adds `--engram-dtype {auto,mxfp8,bf16,f32}` (default `auto` -> `mxfp8` unless `--outtype f32`), and `DeepseekV41Model` packs Engram tables directly as `MXFP8` and skips routed experts when `--ple-only` is set.

## Covered Upstream Files

- `conversion/base.py`
- `conversion/deepseek41.py`
- `convert_hf_to_gguf.py`
- `ggml/include/ggml.h`
- `ggml/src/ggml-common.h`
- `ggml/src/ggml-cpu/ggml-cpu.c`
- `ggml/src/ggml-cpu/ggml-cpu.cpp`
- `ggml/src/ggml-cpu/ops.cpp`
- `ggml/src/ggml-cpu/quants.c`
- `ggml/src/ggml-cpu/quants.h`
- `ggml/src/ggml-quants.c`
- `ggml/src/ggml-quants.h`
- `ggml/src/ggml.c`
- `gguf-py/gguf/constants.py`
- `gguf-py/gguf/quants.py`
