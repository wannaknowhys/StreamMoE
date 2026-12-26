#pragma once

#include "common/types.h"
#include "io/staging_reader.h"
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>

namespace stream_moe {

struct sub_tensor_info_t {
    std::string name;
    uint32_t    shard_idx = 0;       // Index of the GGUF shard file containing this tensor
    uint64_t    abs_file_offset = 0; // Absolute file offset within that shard
    uint64_t    byte_size = 0;       // Bytes of this expert's slice
    uint64_t    slot_offset = 0;     // Offset inside the compact expert slot
    int32_t     ggml_type = 0;       // Quantization type
    int64_t     ne[4] = {0};         // Shape dimensions
};

struct expert_info_t {
    int32_t                        layer_idx = -1;
    int32_t                        expert_idx = -1;
    uint64_t                       total_expert_bytes = 0;
    std::vector<sub_tensor_info_t> sub_tensors;
    expert_read_plan_t             read_plan;
};

// GGUF layout of the expert storage (drives whether DIO needs a staging buffer).
// ORIGINAL: expert slices are 32B-aligned -> stage + memcpy into the slot.
// V2/V3 (expert-blocks): per-expert compact 4K-aligned blocks -> DIO straight
// into the slot (zero staging, zero copy). Known at load time per model (the
// draft and main models may use different layouts).
enum class gguf_layout_t : uint8_t {
    ORIGINAL          = 0,
    V2_EXPERT_BLOCKS  = 2,
};

struct moe_model_topology_t {
    std::string              arch_name;
    gguf_layout_t            layout = gguf_layout_t::ORIGINAL;
    uint32_t                 n_layer = 0;        // scheduler layers (n_phys_layer, or 2*n_phys_layer when has_attn_v)
    uint32_t                 n_phys_layer = 0;   // physical block_count
    uint32_t                 n_expert = 0;       // max experts per layer (directory stride)
    uint32_t                 n_expert_used = 0;
    bool                     has_attn_v = false; // true when model has blk.*.attn_v_exps.weight
    float                    expert_weights_scale = 1.0f;
    bool                     incomplete = false; // v2 chunk (strip files): dense tensors strip-scattered, need takeover
    bool needs_staging() const { return layout != gguf_layout_t::V2_EXPERT_BLOCKS; }
    
    // Attention & Context metadata
    uint32_t                 max_context_length = 4096;
    uint32_t                 embedding_length   = 2048;
    uint32_t                 head_count         = 32;
    uint32_t                 head_count_kv      = 32;
    uint32_t                 head_dim           = 64;

    // Multi-Head Latent Attention (MLA) & DeepSeek-V4 compression metadata
    bool                     is_mla             = false;
    uint32_t                 kv_lora_rank       = 0;  // Latent KV dimension d_c (e.g. 512)
    uint32_t                 qk_rope_dim        = 0;  // Decoupled RoPE dimension d_R (e.g. 64)
    uint32_t                 q_lora_rank        = 0;  // Q LoRA rank (e.g. 1024)
    std::vector<uint32_t>    dsv4_compress_ratios;    // Layer-wise compression ratios

    std::vector<std::string> shard_paths; // All discovered GGUF shard paths
    
    // Homogeneous layout metadata (group 0 unless heterogeneous)
    size_t      expert_slot_size = 0;
    size_t      expert_dio_staging_size = 0;
    uint32_t    num_sub_tensors_per_expert = 0;

    // Per-expert layout groups (docs/MULTI_SUBPOOL.md). Experts are grouped by
    // equal per-expert byte size; each group gets its own sub-pool whose slot
    // size equals the group's expert size. Homogeneous models have one group.
    struct expert_group_t {
        uint32_t              idx = 0;
        std::vector<uint32_t> layers;         // layers covered by this group
        uint32_t              n_expert = 0;   // experts per layer in this group (may differ across groups)
        bool                  is_attn_v = false; // true for MoVA attn_v_exps group
        size_t                expert_size = 0;  // bytes per expert (uniform within group)
        uint64_t              total_bytes  = 0; // layers.size()*n_expert*expert_size

        // SoA column layout (struct-of-array, 2026-09, docs/MULTI_SUBPOOL.md §1a).
        // A sub-pool is no longer one AoS block per whole expert; it is one
        // COLUMN per expert tensor. A slot (a resident expert) spans one slice
        // in EVERY column at the same slot index; slice e of column c sits at
        // column_base[c] + e * column stride. A column groups all layers of the
        // group that share the same (tag, type, perExpert) layout.
        struct column_t {
            uint32_t    col_index = 0;   // index within the group's column list
            std::string name;            // full tensor name of a representative layer
            std::string tag;             // gate_up / gate / up / down
            int32_t     ggml_type = 0;
            int64_t     ne[4] = { 1, 1, 1, 1 };
            size_t      per_expert = 0;  // compact slice bytes = SoA stride
            bool        per_expert_4k() const { return per_expert % 4096 == 0; }  // direct-DIO capable
        };
        std::vector<column_t> columns;   // per-tensor SoA columns, ORDER-sorted
    };
    std::vector<expert_group_t> groups;

    // Layer mapping
    std::vector<uint32_t> moe_layers;
    // Per-sched-layer actual expert count (0 for dense layers; may be < n_expert on heterogeneous groups)
    std::vector<uint32_t> layer_n_expert;
    // Map from (layer_idx * n_expert + expert_idx) to expert_info_t
    std::vector<expert_info_t> experts;

    // Dense vs expert weight accounting, computed at parse time. Everything that
    // is NOT an expert tensor (`_exps` in name) stays on llama.cpp defaults
    // (mmap). For big MoE models the dense part is usually small - this drives
    // the "no-mmap" feasibility reasoning.
    std::vector<std::string> dense_tensor_names;
    uint64_t dense_total_bytes  = 0;
    uint64_t expert_total_bytes = 0;

    uint32_t n_expert_for_layer(uint32_t layer_idx) const {
        if (layer_idx < layer_n_expert.size() && layer_n_expert[layer_idx] > 0) {
            return layer_n_expert[layer_idx];
        }
        return n_expert;
    }

    uint32_t group_n_expert(uint32_t gidx) const {
        if (gidx < groups.size() && groups[gidx].n_expert > 0) {
            return groups[gidx].n_expert;
        }
        return n_expert;
    }

    int32_t sched_layer_for_tensor(const char * name) const {
        if (!name || std::strncmp(name, "blk.", 4) != 0) return -1;
        const int32_t phys = std::atoi(name + 4);
        if (phys < 0) return -1;
        if (has_attn_v && std::strstr(name, "attn_v_exps") != nullptr) {
            const uint32_t base = n_phys_layer > 0 ? n_phys_layer : (n_layer / 2u);
            return static_cast<int32_t>(base) + phys;
        }
        return phys;
    }

    const expert_info_t& get_expert(uint32_t layer_idx, uint32_t expert_idx) const {
        size_t idx = static_cast<size_t>(layer_idx) * n_expert + expert_idx;
        return experts[idx];
    }
};

class moe_loader {
public:
    // Parse GGUF header & metadata across single or multi-shard files
    // Dynamically extracts MoE topology, MLA latent attention params, and performs homogeneity validation
    static moe_model_topology_t parse_gguf_topology(const std::string& main_gguf_path);
    // Multi-file variant (v2 chunk): explicit file list (c1.gguf;c2.gguf;...)
    static moe_model_topology_t parse_gguf_topology(const std::vector<std::string>& paths);
};

} // namespace stream_moe