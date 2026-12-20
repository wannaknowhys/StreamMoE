#pragma once

// Bridge between the upstream llama-server/llama-cli (vendored llama.cpp) and
// the StreamMoE route B expert pool. Called from common.cpp / speculative.cpp
// before llama_model_load_from_file when --expert-backend is passed.
// Multi-model (docs/MULTI_MODEL_POOL.md): the main model and the draft/MTP
// model each get their own pool instance + expert buft; overrides are
// per-model and never shared.
// See docs/UPSTREAM_TOOLS_MIGRATION.md §6.

#include "llama.h"

#include <vector>
#include <string>

namespace stream_moe {

// Allocate the bounded expert pool for ONE model, register the stream_moe
// backend, and hand the MoE expert tensor patterns to this pool's weight buft.
// Idempotent per model path (returns the existing overrides on repeat calls).
// `extra_files`: v2-chunk strip files beyond the main -m model (may be empty).
// `pool_full_when_zero`: when ram_pool_mb == 0, size the pool to the FULL
// expert byte size (full residency, no eviction) instead of 75% free RAM.
// Returns a per-pool tensor_buft_overrides array (terminated by {nullptr,nullptr})
// or nullptr on failure.
// `dense_placement`: "--dense-placement C1:<dev>,C2:<dev>" spec (may be empty).
// When set, route B also takes over ALL dense model tensors: `^blk\.` (C1) and
// `^(?!blk\.)` (C2) go to their placement device's buft, so every weight is
// exactly where the plan says (no reliance on llama's get_layer_buft_list).
LLAMA_API llama_model_tensor_buft_override* route_b_setup(
    const char* model_path,
    const std::vector<std::string>& extra_files,
    const std::vector<std::string>& pools,
    int threads, bool pool_full_when_zero,
    const char* dense_placement,
    bool warmup = true,
    const char* ple_cache = nullptr,
    bool preload = false,
    const std::vector<std::string>& ple_files = {});

// Fill a dense tensor from its GGUF source segments via the shared DIO engine
// (route B owns loading, all models). Called by the llama.cpp loader for every
// tensor routed to a route-B buft. The upload is backend-agnostic (device
// tensors are uploaded with ggml_backend_tensor_set). Expert tensors / unknown
// names are a no-op. Returns true if the tensor was filled.
LLAMA_API bool route_b_fill_dense(const char* tensor_name, struct ggml_tensor* t);

// Arm background .est-ordered expert warmup after dense model loading finishes
// so warmup never competes with route_b_fill_dense for SSD bandwidth. Idempotent.
LLAMA_API void route_b_arm_warmup(const void* key);

// Dense placement (docs/DENSE_PLACEMENT.md, Phase 1a/1b). `spec` is
// "C1:<dev>,C2:<dev>[,L<a>[-<b>]:<dev>...][,EMBD:<dev>][,HEAD:<dev>][,KV:<dev>]" (LAYER = C1, GLOBAL = C2, OUTPUT = HEAD;
// EMBD/HEAD override input token_embd and output head separately, falling back
// to C2/GLOBAL; RAM/CPU = host). Called from vendored common.cpp / llama-model.cpp.
//   validate : parse and check every named device exists; false on error.
//   uses_gpu : true if any named device is not RAM/CPU.
//   device   : device name for layer `il` (C1) or the output layer
//              (`il == n_layer_all`, HEAD -> C2 -> GLOBAL); "CPU" when unset.
//   embd     : device name for input layer (EMBD -> C2 -> GLOBAL); "CPU" when unset.
//   The returned pointer is stable until the next call on the same thread.
LLAMA_API bool         route_b_dense_placement_validate(const char* spec);
LLAMA_API bool         route_b_dense_placement_uses_gpu(const char* spec);
LLAMA_API const char * route_b_dense_device(const char* spec, int il, int n_layer_all);
LLAMA_API const char * route_b_embd_device(const char* spec);
LLAMA_API const char * route_b_kv_device(const char* spec, int il, int n_layer_all);

// Format per-request StreamMoE pool hit-rate / stall / round delta since last
// call into `buf`. Returns number of bytes written (0 when inactive/no traffic).
LLAMA_API size_t route_b_format_perf_delta(char* buf, size_t buf_sz);

// If STREAM_MOE_FLEX_ROUTE requires a top-k ceiling higher than the model's
// native expert_used_count, fill `out_override` with `<arch>.expert_used_count`
// and return true. Returns false when no override is needed.
LLAMA_API bool route_b_flex_kv_override(const char* model_path, llama_model_kv_override* out_override);

// Last fatal setup error from route_b_setup() (empty on success or dense no-op).
LLAMA_API const char * route_b_last_error();

} // namespace stream_moe
