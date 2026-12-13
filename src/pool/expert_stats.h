#pragma once

#include "common/types.h"
#include <vector>
#include <string>
#include <cstdint>
#include <mutex>

namespace stream_moe {

constexpr uint32_t EST1_MAGIC   = 0x31545345; // "EST1" legacy single-section counts
constexpr uint32_t EST2_MAGIC   = 0x32545345; // "EST2" sectioned stats container
constexpr uint32_t EST_SEC_FREQ = 0x51455246; // "FREQ" u64[n_layer * n_expert]
constexpr uint32_t EST_SEC_MRK1 = 0x314B524D; // "MRK1" u16[(n_layer - 1) * n_expert * n_expert]
constexpr uint32_t DEFAULT_SYNC_TOKEN_THRESHOLD = 8192;

class expert_stats_tracker {
public:
    expert_stats_tracker() = default;
    ~expert_stats_tracker();

    // Prevent copying to maintain thread-safe file sync lifecycle
    expert_stats_tracker(const expert_stats_tracker&) = delete;
    expert_stats_tracker& operator=(const expert_stats_tracker&) = delete;

    // Resolve default persistence path: prefer model directory
    // (<model_dir>/<model_stem>.stream_moe.est), falling back to user cache dir
    // (%LOCALAPPDATA%/StreamMoE/stats/ on Windows, $XDG_CACHE_HOME or
    // $HOME/.cache/stream_moe/stats/ on POSIX) when the model dir is read-only.
    // Returns empty string if model_shard_path is empty.
    static std::string resolve_stats_path(const std::string& model_shard_path,
                                          uint32_t n_layer, uint32_t n_expert);

    // Load existing EST2/EST1 file, or initialize zeroed state if not found.
    bool init(const std::string& file_path, uint32_t n_layer, uint32_t n_expert,
              uint32_t sync_threshold = DEFAULT_SYNC_TOKEN_THRESHOLD);

    // Record a single expert access (legacy API, preserved for compatibility)
    void record_access(uint32_t layer_idx, uint32_t expert_idx);

    // Batch-update one layer execution from the telemetry ring:
    // updates global_counts_, adaptive_scores_, and per-layer fast EMA.
    void record_layer_batch(uint32_t layer_idx, uint32_t n_t,
                            const uint16_t* experts, const uint16_t* counts,
                            uint32_t n_active);

    // Update online cross-layer Markov co-occurrence table T[layer][e_prev][e_cur]
    // for decode steps (layer >= 1). Halves a source row when any cell hits 4096.
    void record_cross_layer(uint32_t layer_idx,
                            const uint16_t* prev_experts, uint32_t n_prev,
                            const uint16_t* cur_experts, uint32_t n_cur);

    // Apply multiplicative decay to all adaptive scores
    void apply_decay(double factor = 0.999);

    // Notify tokens generated (once per ubatch); triggers auto-save at sync_threshold
    void notify_tokens_generated(uint32_t num_tokens);

    // Force atomic flush to disk (EST2 sectioned format)
    bool flush();

    // Query metrics
    // Returns decaying recency-weighted access score normalized to [0, 1] (O(1))
    double   get_adaptive_frequency(uint32_t layer_idx, uint32_t expert_idx) const;
    // Returns fast per-layer EMA score in [0, 1]
    double   get_ema_score(uint32_t layer_idx, uint32_t expert_idx) const;
    // Blended EST1 + fast EMA probability proxy: 0.35 * ema + 0.65 * adaptive_freq
    double   get_combined_prob(uint32_t layer_idx, uint32_t expert_idx) const;
    // Decode-responsive Decayed-LFU score (hl=512 tokens, prefill sqrt-damped), comparable across layers
    double   get_lfu_score(uint32_t layer_idx, uint32_t expert_idx) const;
    void     snapshot_lfu_scores(std::vector<double>& out) const;
    // Score candidate expert in `next_layer` conditioned on `cur_experts` of `next_layer - 1`
    double   score_next_layer_markov(uint32_t next_layer,
                                     const uint16_t* cur_experts, uint32_t n_cur,
                                     uint32_t candidate_expert) const;
    uint64_t get_global_count(uint32_t layer_idx, uint32_t expert_idx) const;

    uint32_t n_layer() const { return n_layer_; }
    uint32_t n_expert() const { return n_expert_; }
    uint64_t total_historical_tokens() const { return total_tokens_; }
    const std::string& file_path() const { return file_path_; }

private:
    size_t index(uint32_t l, uint32_t e) const {
        return static_cast<size_t>(l) * n_expert_ + e;
    }
    size_t markov_index(uint32_t l, uint32_t e_prev, uint32_t e_cur) const {
        return (static_cast<size_t>(l - 1) * n_expert_ + e_prev) * n_expert_ + e_cur;
    }
    bool write_est2_locked();

    std::string           file_path_;
    uint32_t              n_layer_ = 0;
    uint32_t              n_expert_ = 0;
    uint32_t              sync_threshold_ = DEFAULT_SYNC_TOKEN_THRESHOLD;
    uint32_t              tokens_since_last_sync_ = 0;
    uint64_t              total_tokens_ = 0;
    bool                  dirty_ = false;

    mutable std::mutex    mutex_;
    std::vector<uint64_t> global_counts_;      // Persisted long-term counts [L * E]
    std::vector<double>   adaptive_scores_;    // Decaying scores [L * E]
    std::vector<double>   lfu_scores_;         // Long-horizon Decayed-LFU scores [L * E]
    double                max_adaptive_score_ = 0.0;
    std::vector<float>    ema_scores_;         // Per-layer fast EMA [L * E]
    std::vector<uint16_t> markov_counts_;      // Cross-layer T[l>=1][e_prev][e_cur]
};

} // namespace stream_moe
