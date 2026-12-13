#include "pool/expert_stats.h"
#include "common/logger.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace stream_moe {

namespace {

uint32_t fnv1a_32(const std::string& s, uint32_t seed = 2166136261u) {
    uint32_t h = seed;
    for (unsigned char c : s) {
        h ^= c;
        h *= 16777619u;
    }
    return h;
}

bool is_dir_writable(const std::filesystem::path& dir, const std::filesystem::path& target_file) {
    std::error_code ec;
    if (std::filesystem::exists(target_file, ec)) {
        std::fstream probe(target_file, std::ios::in | std::ios::out | std::ios::binary);
        return probe.is_open();
    }
    if (!std::filesystem::exists(dir, ec)) {
        return false;
    }
    const std::filesystem::path probe_path = dir / ".stream_moe_est_probe.tmp";
    {
        std::ofstream probe(probe_path, std::ios::binary | std::ios::trunc);
        if (!probe.is_open()) return false;
    }
    std::filesystem::remove(probe_path, ec);
    return true;
}

std::filesystem::path user_cache_stats_dir() {
#if defined(_WIN32)
    if (const char* local = std::getenv("LOCALAPPDATA"); local && *local) {
        return std::filesystem::path(local) / "StreamMoE" / "stats";
    }
    if (const char* profile = std::getenv("USERPROFILE"); profile && *profile) {
        return std::filesystem::path(profile) / ".stream_moe" / "stats";
    }
    return std::filesystem::path("stats");
#else
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) {
        return std::filesystem::path(xdg) / "stream_moe" / "stats";
    }
    if (const char* home = std::getenv("HOME"); home && *home) {
        return std::filesystem::path(home) / ".cache" / "stream_moe" / "stats";
    }
    return std::filesystem::path("stats");
#endif
}

} // namespace

std::string expert_stats_tracker::resolve_stats_path(const std::string& model_shard_path,
                                                     uint32_t n_layer, uint32_t n_expert) {
    if (model_shard_path.empty()) return {};

    std::filesystem::path shard(model_shard_path);
    std::string stem = shard.stem().string();
    if (stem.empty()) stem = "model";

    // 1. Prefer model directory: <model_dir>/<stem>.stream_moe.est
    if (shard.has_parent_path()) {
        const std::filesystem::path parent = shard.parent_path();
        const std::filesystem::path candidate = parent / (stem + ".stream_moe.est");
        if (is_dir_writable(parent, candidate)) {
            return candidate.string();
        }
    }

    // 2. Fallback to user cache dir with topology+path hash to avoid stem collisions
    uint32_t h = fnv1a_32(model_shard_path);
    h = fnv1a_32(std::to_string(n_layer) + "x" + std::to_string(n_expert), h);
    char hbuf[16];
    std::snprintf(hbuf, sizeof(hbuf), "%08x", h);

    const std::filesystem::path fallback_dir = user_cache_stats_dir();
    std::error_code ec;
    std::filesystem::create_directories(fallback_dir, ec);
    return (fallback_dir / (stem + "_" + hbuf + ".est")).string();
}

expert_stats_tracker::~expert_stats_tracker() {
    flush();
}

bool expert_stats_tracker::init(const std::string& file_path, uint32_t n_layer, uint32_t n_expert,
                                uint32_t sync_threshold) {
    std::lock_guard<std::mutex> lock(mutex_);
    file_path_      = file_path;
    n_layer_        = n_layer;
    n_expert_       = n_expert;
    sync_threshold_ = sync_threshold;
    tokens_since_last_sync_ = 0;
    dirty_          = false;

    const size_t total_elements = static_cast<size_t>(n_layer_) * n_expert_;
    if (total_elements == 0) {
        LOG_ERROR("expert_stats_tracker::init: n_layer or n_expert is 0");
        return false;
    }

    global_counts_.assign(total_elements, 0);
    adaptive_scores_.assign(total_elements, 0.0);
    lfu_scores_.assign(total_elements, 0.0);
    ema_scores_.assign(total_elements, 0.0f);
    max_adaptive_score_ = 0.0;

    const size_t markov_elements =
        (n_layer_ > 1) ? static_cast<size_t>(n_layer_ - 1) * n_expert_ * n_expert_ : 0;
    markov_counts_.assign(markov_elements, 0);

    bool loaded = false;
    bool loaded_markov = false;
    if (!file_path_.empty()) {
        std::error_code ec;
        if (std::filesystem::exists(file_path_, ec)) {
            std::ifstream in(file_path_, std::ios::binary);
            if (in.is_open()) {
                uint32_t magic = 0, file_n_layer = 0, file_n_expert = 0;
                in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
                in.read(reinterpret_cast<char*>(&file_n_layer), sizeof(file_n_layer));
                in.read(reinterpret_cast<char*>(&file_n_expert), sizeof(file_n_expert));

                if (file_n_layer == n_layer_ && file_n_expert == n_expert_) {
                    if (magic == EST1_MAGIC) {
                        const size_t need_bytes = total_elements * sizeof(uint64_t);
                        in.read(reinterpret_cast<char*>(global_counts_.data()),
                                static_cast<std::streamsize>(need_bytes));
                        if (in.good() || static_cast<size_t>(in.gcount()) == need_bytes) {
                            loaded = true;
                            LOG_INFO("Loaded legacy EST1 stats from " << file_path_
                                     << " (" << n_layer_ << "x" << n_expert_ << ")");
                        }
                    } else if (magic == EST2_MAGIC) {
                        uint32_t n_sections = 0;
                        in.read(reinterpret_cast<char*>(&n_sections), sizeof(n_sections));
                        for (uint32_t s = 0; s < n_sections && in.good(); ++s) {
                            uint32_t tag = 0, flags = 0;
                            uint64_t byte_len = 0;
                            in.read(reinterpret_cast<char*>(&tag), sizeof(tag));
                            in.read(reinterpret_cast<char*>(&flags), sizeof(flags));
                            in.read(reinterpret_cast<char*>(&byte_len), sizeof(byte_len));
                            if (!in.good()) break;

                            if (tag == EST_SEC_FREQ &&
                                byte_len == total_elements * sizeof(uint64_t)) {
                                in.read(reinterpret_cast<char*>(global_counts_.data()),
                                        static_cast<std::streamsize>(byte_len));
                                if (in.good() || static_cast<uint64_t>(in.gcount()) == byte_len) {
                                    loaded = true;
                                }
                            } else if (tag == EST_SEC_MRK1 && markov_elements > 0 &&
                                       byte_len == markov_elements * sizeof(uint16_t)) {
                                in.read(reinterpret_cast<char*>(markov_counts_.data()),
                                        static_cast<std::streamsize>(byte_len));
                                if (in.good() || static_cast<uint64_t>(in.gcount()) == byte_len) {
                                    loaded_markov = true;
                                }
                            } else {
                                // Unknown or mismatched section: skip forward safely.
                                in.seekg(static_cast<std::streamoff>(byte_len), std::ios::cur);
                            }
                        }
                        if (loaded) {
                            LOG_INFO("Loaded EST2 stats from " << file_path_
                                     << " (" << n_layer_ << "x" << n_expert_
                                     << ", markov=" << (loaded_markov ? "yes" : "no") << ")");
                        }
                    } else {
                        LOG_WARN("Unrecognized stats magic in " << file_path_ << "; reinitializing.");
                    }
                } else {
                    LOG_WARN("Existing stats mismatch topology (file: " << file_n_layer << "x"
                             << file_n_expert << ", model: " << n_layer_ << "x" << n_expert_
                             << "). Reinitializing stats.");
                }
            }
        }
    }

    // Seed adaptive scores from persisted global counts
    uint64_t max_count = 1;
    for (uint64_t cnt : global_counts_) {
        if (cnt > max_count) max_count = cnt;
    }
    for (size_t i = 0; i < total_elements; ++i) {
        const double sc = static_cast<double>(global_counts_[i]) / static_cast<double>(max_count);
        adaptive_scores_[i] = sc;
        lfu_scores_[i] = 8.0 * sc;
        if (sc > max_adaptive_score_) max_adaptive_score_ = sc;
    }

    if (!loaded && !file_path_.empty()) {
        LOG_INFO("Initialized new EST2 stats file at " << file_path_);
    }

    return true;
}

bool expert_stats_tracker::write_est2_locked() {
    if (file_path_.empty() || global_counts_.empty()) return true;

    std::filesystem::path target(file_path_);
    if (target.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(target.parent_path(), ec);
    }

    const std::filesystem::path tmp_path = file_path_ + ".tmp";
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        LOG_ERROR("Failed to open " << tmp_path.string() << " for writing EST2 stats");
        return false;
    }

    const uint32_t magic = EST2_MAGIC;
    const uint32_t n_sections = markov_counts_.empty() ? 1u : 2u;
    out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    out.write(reinterpret_cast<const char*>(&n_layer_), sizeof(n_layer_));
    out.write(reinterpret_cast<const char*>(&n_expert_), sizeof(n_expert_));
    out.write(reinterpret_cast<const char*>(&n_sections), sizeof(n_sections));

    // Section 1: FREQ
    {
        const uint32_t tag = EST_SEC_FREQ;
        const uint32_t flags = 0;
        const uint64_t byte_len = global_counts_.size() * sizeof(uint64_t);
        out.write(reinterpret_cast<const char*>(&tag), sizeof(tag));
        out.write(reinterpret_cast<const char*>(&flags), sizeof(flags));
        out.write(reinterpret_cast<const char*>(&byte_len), sizeof(byte_len));
        out.write(reinterpret_cast<const char*>(global_counts_.data()),
                  static_cast<std::streamsize>(byte_len));
    }

    // Section 2: MRK1 (cross-layer Markov transition counts)
    if (!markov_counts_.empty()) {
        const uint32_t tag = EST_SEC_MRK1;
        const uint32_t flags = 0;
        const uint64_t byte_len = markov_counts_.size() * sizeof(uint16_t);
        out.write(reinterpret_cast<const char*>(&tag), sizeof(tag));
        out.write(reinterpret_cast<const char*>(&flags), sizeof(flags));
        out.write(reinterpret_cast<const char*>(&byte_len), sizeof(byte_len));
        out.write(reinterpret_cast<const char*>(markov_counts_.data()),
                  static_cast<std::streamsize>(byte_len));
    }

    out.flush();
    const bool ok = out.good();
    out.close();
    if (!ok) {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        LOG_ERROR("Failed while writing EST2 stats to " << tmp_path.string());
        return false;
    }

    std::error_code ec;
    std::filesystem::rename(tmp_path, target, ec);
    if (ec) {
        // Windows fallback if rename fails over an existing file
        std::error_code ec2;
        std::filesystem::remove(target, ec2);
        ec.clear();
        std::filesystem::rename(tmp_path, target, ec);
        if (ec) {
            std::filesystem::remove(tmp_path, ec2);
            LOG_ERROR("Failed to atomically replace " << file_path_ << ": " << ec.message());
            return false;
        }
    }

    dirty_ = false;
    tokens_since_last_sync_ = 0;
    return true;
}

void expert_stats_tracker::record_access(uint32_t layer_idx, uint32_t expert_idx) {
    if (layer_idx >= n_layer_ || expert_idx >= n_expert_) return;

    std::lock_guard<std::mutex> lock(mutex_);
    const size_t idx = index(layer_idx, expert_idx);
    global_counts_[idx]++;
    adaptive_scores_[idx] += 1.0;
    lfu_scores_[idx] += 1.0;
    if (adaptive_scores_[idx] > max_adaptive_score_) {
        max_adaptive_score_ = adaptive_scores_[idx];
    }
    dirty_ = true;
}

void expert_stats_tracker::record_layer_batch(uint32_t layer_idx, uint32_t n_t,
                                              const uint16_t* experts, const uint16_t* counts,
                                              uint32_t n_active) {
    if (layer_idx >= n_layer_ || n_t == 0) return;

    std::lock_guard<std::mutex> lock(mutex_);
    // Decay this layer's fast EMA by lambda^n_t (lambda = 0.70 for decode responsiveness)
    const float ema_decay = (n_t == 1) ? 0.70f : std::pow(0.70f, static_cast<float>(std::min<uint32_t>(n_t, 32)));
    const float ema_alpha = 1.0f - ema_decay;
    const size_t base = static_cast<size_t>(layer_idx) * n_expert_;
    for (uint32_t e = 0; e < n_expert_; ++e) {
        ema_scores_[base + e] *= ema_decay;
    }

    const float inv_nt = 1.0f / static_cast<float>(n_t);
    // Attenuate prefill (n_t > 8) contributions by 1/sqrt(n_t) so long prompts transfer context
    // shifts into VRAM LFU without drowning short-horizon decode hotspots.
    const double lfu_mult = (n_t > 8u) ? (1.0 / std::sqrt(static_cast<double>(n_t))) : 1.0;
    for (uint32_t i = 0; i < n_active; ++i) {
        const uint32_t e = experts[i];
        if (e >= n_expert_) continue;
        const uint32_t c = counts[i];
        const size_t idx = base + e;
        global_counts_[idx] += c;
        adaptive_scores_[idx] += static_cast<double>(c);
        lfu_scores_[idx] += static_cast<double>(c) * lfu_mult;
        if (adaptive_scores_[idx] > max_adaptive_score_) {
            max_adaptive_score_ = adaptive_scores_[idx];
        }
        const float ratio = std::min(1.0f, static_cast<float>(c) * inv_nt);
        ema_scores_[idx] += ema_alpha * ratio;
    }
    dirty_ = true;
}

void expert_stats_tracker::record_cross_layer(uint32_t layer_idx,
                                              const uint16_t* prev_experts, uint32_t n_prev,
                                              const uint16_t* cur_experts, uint32_t n_cur) {
    if (layer_idx == 0 || layer_idx >= n_layer_ || markov_counts_.empty()) return;
    if (n_prev == 0 || n_cur == 0) return;

    std::lock_guard<std::mutex> lock(mutex_);
    for (uint32_t i = 0; i < n_prev; ++i) {
        const uint32_t ep = prev_experts[i];
        if (ep >= n_expert_) continue;
        const size_t row_base = markov_index(layer_idx, ep, 0);
        bool need_halve = false;
        for (uint32_t j = 0; j < n_cur; ++j) {
            const uint32_t ec = cur_experts[j];
            if (ec >= n_expert_) continue;
            uint16_t& cell = markov_counts_[row_base + ec];
            if (++cell >= 4096) need_halve = true;
        }
        if (need_halve) {
            for (uint32_t e = 0; e < n_expert_; ++e) {
                markov_counts_[row_base + e] >>= 1;
            }
        }
    }
    dirty_ = true;
}

void expert_stats_tracker::apply_decay(double factor) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (double& score : adaptive_scores_) {
        score *= factor;
    }
    max_adaptive_score_ *= factor;
}

void expert_stats_tracker::notify_tokens_generated(uint32_t num_tokens) {
    if (num_tokens == 0) return;
    std::lock_guard<std::mutex> lock(mutex_);
    tokens_since_last_sync_ += num_tokens;
    total_tokens_           += num_tokens;

    // Decay adaptive scores per generated token batch (hl ~ 64..693)
    const double decay_factor = std::pow(0.989228, static_cast<double>(num_tokens));
    for (double& score : adaptive_scores_) {
        score *= decay_factor;
    }
    max_adaptive_score_ *= decay_factor;
    // Decode-responsive Decayed-LFU (hl = 512 tokens) for stable VRAM working-set convergence
    const double lfu_decay = std::exp2(-static_cast<double>(num_tokens) / 512.0);
    for (double& score : lfu_scores_) {
        score *= lfu_decay;
    }

    if (tokens_since_last_sync_ >= sync_threshold_ && dirty_ && !file_path_.empty()) {
        if (write_est2_locked()) {
            LOG_INFO("Periodic EST2 stats synced to " << file_path_
                     << " (threshold " << sync_threshold_ << " tokens)");
        }
    }
}

bool expert_stats_tracker::flush() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!dirty_ || file_path_.empty() || global_counts_.empty()) {
        return true;
    }
    const bool ok = write_est2_locked();
    if (ok) {
        LOG_INFO("EST2 stats successfully flushed to " << file_path_);
    }
    return ok;
}

double expert_stats_tracker::get_adaptive_frequency(uint32_t layer_idx, uint32_t expert_idx) const {
    if (layer_idx >= n_layer_ || expert_idx >= n_expert_) return 0.0;
    std::lock_guard<std::mutex> lock(mutex_);
    if (max_adaptive_score_ <= 0.0) return 0.0;
    const double score = adaptive_scores_[index(layer_idx, expert_idx)];
    return (score > 0.0) ? (score / max_adaptive_score_) : 0.0;
}

double expert_stats_tracker::get_ema_score(uint32_t layer_idx, uint32_t expert_idx) const {
    if (layer_idx >= n_layer_ || expert_idx >= n_expert_) return 0.0;
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<double>(ema_scores_[index(layer_idx, expert_idx)]);
}

double expert_stats_tracker::get_combined_prob(uint32_t layer_idx, uint32_t expert_idx) const {
    if (layer_idx >= n_layer_ || expert_idx >= n_expert_) return 0.0;
    std::lock_guard<std::mutex> lock(mutex_);
    const size_t idx = index(layer_idx, expert_idx);
    const double af = (max_adaptive_score_ > 0.0) ? (adaptive_scores_[idx] / max_adaptive_score_) : 0.0;
    const double em = static_cast<double>(ema_scores_[idx]);
    return 0.35 * em + 0.65 * af;
}

double expert_stats_tracker::score_next_layer_markov(uint32_t next_layer,
                                                     const uint16_t* cur_experts, uint32_t n_cur,
                                                     uint32_t candidate_expert) const {
    if (next_layer >= n_layer_ || candidate_expert >= n_expert_) return 0.0;
    std::lock_guard<std::mutex> lock(mutex_);
    const size_t idx = index(next_layer, candidate_expert);
    const double af = (max_adaptive_score_ > 0.0) ? (adaptive_scores_[idx] / max_adaptive_score_) : 0.0;
    const double base_prob = 0.35 * static_cast<double>(ema_scores_[idx]) + 0.65 * af;
    if (next_layer == 0 || markov_counts_.empty() || !cur_experts || n_cur == 0) {
        return base_prob;
    }
    double mscore = 0.0;
    for (uint32_t i = 0; i < n_cur; ++i) {
        const uint32_t ep = cur_experts[i];
        if (ep < n_expert_) {
            mscore += static_cast<double>(markov_counts_[markov_index(next_layer, ep, candidate_expert)]);
        }
    }
    // Markov sum dominates when warmed up; base_prob smoothly breaks ties and covers cold start.
    return mscore + 0.01 * base_prob;
}

double expert_stats_tracker::get_lfu_score(uint32_t layer_idx, uint32_t expert_idx) const {
    if (layer_idx >= n_layer_ || expert_idx >= n_expert_) return 0.0;
    std::lock_guard<std::mutex> lock(mutex_);
    return lfu_scores_[index(layer_idx, expert_idx)];
}

void expert_stats_tracker::snapshot_lfu_scores(std::vector<double>& out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    out = lfu_scores_;
}

uint64_t expert_stats_tracker::get_global_count(uint32_t layer_idx, uint32_t expert_idx) const {
    if (layer_idx >= n_layer_ || expert_idx >= n_expert_) return 0;
    std::lock_guard<std::mutex> lock(mutex_);
    return global_counts_[index(layer_idx, expert_idx)];
}

} // namespace stream_moe
