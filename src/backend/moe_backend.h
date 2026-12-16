#pragma once

// Route B custom ggml backend (docs/LLAMA_MOE_NO_MMAP_RESEARCH.md §4, docs/Backend.md §1).
// Model-agnostic: any MoE whose expert weights are named `ffn_*_exps` / `ffn_*_shexp`
// (standard llama.cpp MoE tensor schema) can be routed here via tensor_buft_overrides.
// Dense tensors are never touched - they keep llama.cpp defaults.
//
// Skeleton status: device/buft registration + support queries are real;
// graph_compute currently rejects execution (GGML_STATUS_FAILED) until the
// per-expert mini-graph delegation lands (next milestone). Enable only behind
// an explicit opt-in flag - mainline behavior is unchanged when disabled.

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <vector>

namespace stream_moe {

// The weight buft that `tensor_buft_overrides` points MoE expert tensors to.
// alloc_buffer returns a lightweight accounting handle (size = declared bytes,
// dummy non-null base, no-op set/get/memset) - no physical allocation.
//
// Multi-model (docs/MULTI_MODEL_POOL.md): each model pool gets its OWN expert
// buft via stream_moe_create_expert_buft(), so the backend can tell pools apart
// by buft identity (main model buft vs draft model buft). No single shared
// expert buft anymore.
ggml_backend_buffer_type_t stream_moe_create_expert_buft();

// Dense weight buft for v2-chunk strip models: a real malloc-backed host buft
// with per-pool identity (like the expert buft) so llama.cpp's override skips
// its tensor_info read and route_b fills the tensor from dense.srcs segments.
ggml_backend_buffer_type_t stream_moe_create_dense_buft();

// Virtual weight buft for PLE / Engram row tables (per_layer_token_embd.weight).
// Allocates 0 real bytes; GGML_OP_GET_ROWS is served by the bound ple_cache.
class ple_cache;
ggml_backend_buffer_type_t stream_moe_create_ple_buft();
void stream_moe_backend_bind_ple_cache(ggml_backend_buffer_type_t buft, ple_cache* cache);
bool stream_moe_is_ple_buft(ggml_backend_buffer_type_t buft);
bool stream_moe_is_ple_node(const ggml_tensor* op);
enum ggml_status stream_moe_exec_ple_get_rows(ggml_tensor* op);
void stream_moe_prefetch_ple_nodes(const ggml_cgraph* cgraph);
void stream_moe_prefetch_ple_prompt_waves(const ggml_tensor* ple_tensor,
                                          const int32_t* ids,
                                          const size_t* wave_counts,
                                          size_t n_waves,
                                          bool only_if_idle);

// Default (compute) buffer type for this backend: plain host memory for the
// node outputs (cur/ids/dst) that other backends consume across splits.
ggml_backend_buffer_type_t stream_moe_compute_buft();

// Register the "stream_moe" backend/device with ggml's registry. Idempotent.
// Must be called before llama_model_load_from_file so the device lands in
// model.devices and the scheduler picks it up for MoE ops.
void stream_moe_register_backend();

// Buffer type accessor (valid after stream_moe_register_backend).
ggml_backend_buffer_type_t stream_moe_register_backend_helper_compute_buft();

// Bind one model's expert pool scheduler to its expert buft. graph_compute
// looks up the scheduler by the weight buft of the graph's MoE nodes.
void stream_moe_backend_bind_scheduler(ggml_backend_buffer_type_t buft, class expert_scheduler* sched);
void stream_moe_backend_set_threads(int threads);
void stream_moe_backend_bind_graph_context(ggml_backend_t backend, const struct ggml_cgraph* gf);
void stream_moe_backend_set_chain_key(ggml_backend_t backend, const void* key);

// ---- M2 device-exec resources (per device pool) --------------------------
// One exec context per device pool (pool index 1 = first device region /
// Vulkan0). route_b registers the backend + buffer types once its vram pool is
// allocated; the executor lazily ensures the arena (chain intermediates +
// per-expert contribution) and staging (cur/ids upload) buffers before a build.
struct device_exec_ctx_t {
    ggml_backend_dev_t         dev        = nullptr;
    ggml_backend_t             be         = nullptr;
    bool                       owns_be    = false;
    ggml_backend_buffer_type_t arena_buft = nullptr;  // device compute buft
    ggml_backend_buffer_type_t stage_buft = nullptr;  // host-visible staging buft
    ggml_backend_buffer_t      arena      = nullptr;
    size_t                     arena_cap  = 0;
    uint8_t*                   arena_map  = nullptr;
    ggml_backend_buffer_t      stage      = nullptr;
    size_t                     stage_cap  = 0;
    uint8_t*                   stage_map  = nullptr;

    // Closure-used small non-per-expert leaves (C4, e.g. gemma per-expert
    // scale) replicated once into this device (docs/STREAMMOE_GGUF_FORMAT.md
    // SS3.1). Keyed by the source ggml tensor pointer; `dev` is the device copy
    // the per-device graph binds instead of re-uploading each build.
    struct resident_leaf_t {
        const ggml_tensor*    t   = nullptr;
        ggml_backend_buffer_t buf = nullptr;
        void*                 dev = nullptr;
        size_t                bytes = 0;
    };
    std::vector<resident_leaf_t> resident_leaves;
};
// Register pool `pool`'s device exec target (device + buffer types; backend is
// attached later from llama_context or lazily initialized on demand).
void stream_moe_backend_bind_device_exec(uint32_t pool, ggml_backend_dev_t dev,
                                         ggml_backend_buffer_type_t arena_buft,
                                         ggml_backend_buffer_type_t stage_buft);
// Attach a llama_context-owned backend to any matching device_exec_ctx_t so
// dense head/tail and MoE closure share one backend instance/stream per GPU.
void stream_moe_backend_attach_device_backend(ggml_backend_t be);
// Exec context of device pool `pool`, or nullptr when unregistered.
device_exec_ctx_t* stream_moe_backend_device_exec(uint32_t pool);
// Lazily (re)allocate the arena / staging buffers to cover the requested bytes.
// Returns false on allocation failure. No-op sizes keep existing buffers.
bool stream_moe_backend_device_ensure(uint32_t pool, size_t arena_bytes, size_t stage_bytes);

// Replicate a small closure-used non-per-expert leaf (C4) into EVERY registered
// device pool, once (idempotent by tensor pointer). Called from the closure
// analysis (`moe_chain_verify_graph`) after it classifies external leaves.
void stream_moe_backend_replicate_leaf(const ggml_tensor* t);
// Device copy of a replicated leaf for pool `pool` (nullptr when not resident).
// `out_buf` (optional) receives the device buffer to bind on the tensor shell.
void* stream_moe_backend_resident_leaf(uint32_t pool, const ggml_tensor* t,
                                       ggml_backend_buffer_t* out_buf);

// Resolve the expert_scheduler bound to a Route-B model key (expert buft), or the sole bound scheduler.
class expert_scheduler;
expert_scheduler* stream_moe_backend_scheduler_for_key(const void* model_key);

// Cumulative execution counters for server-side per-request delta profiling.
void stream_moe_exec_perf_snapshot(uint64_t* layers, uint64_t* rounds,
                                   uint64_t* dev_rounds, uint64_t* cpu_rounds);

} // namespace stream_moe
