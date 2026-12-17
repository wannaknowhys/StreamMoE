#pragma once

// Machine-level hardware capability profile (CPU/GPU compute throughput & H2D DMA).
// Persisted under ~/.stream_moe/hw_profile.json (model-agnostic, shared across models).

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>

namespace stream_moe {

struct hw_dev_profile_t {
    // Two-regime roofline EMA metrics:
    //  - bw_ns_per_mb:         small-batch / bandwidth-bound ns per MB of expert weights
    //  - compute_ns_per_tok_mb: large-batch / compute-bound ns per (token_hit * expert_MB)
    //  - dma_h2d_ns_per_mb:    RAM -> device H2D transfer ns per MB
    double   bw_ns_per_mb          = 0.0;
    double   compute_ns_per_tok_mb = 0.0;
    double   dma_h2d_ns_per_mb     = 0.0;
    double   base_overhead_ns      = 0.0;
    uint64_t samples_bw            = 0;
    uint64_t samples_compute       = 0;
    uint64_t samples_dma           = 0;
    uint64_t samples_base          = 0;
};

class hw_profile_store {
public:
    static hw_profile_store& instance() {
        static hw_profile_store s;
        return s;
    }

    std::string profile_path() const {
        if (const char* env_p = std::getenv("STREAM_MOE_HW_PROFILE")) {
            if (env_p[0] != '\0') return std::string(env_p);
        }
        std::string home;
#ifdef _WIN32
        if (const char* up = std::getenv("USERPROFILE")) {
            home = up;
        } else {
            const char* hd = std::getenv("HOMEDRIVE");
            const char* hp = std::getenv("HOMEPATH");
            if (hd && hp) home = std::string(hd) + std::string(hp);
        }
#else
        if (const char* h = std::getenv("HOME")) home = h;
#endif
        if (home.empty()) return "hw_profile.json";
        std::filesystem::path dir = std::filesystem::path(home) / ".stream_moe";
        return (dir / "hw_profile.json").string();
    }

    void load_once() {
        if (!alive_flag().load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(mtx_);
        if (loaded_) return;
        loaded_ = true;
        path_ = profile_path();
        load_unlocked();
    }

    void flush() {
        if (!alive_flag().load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(mtx_);
        if (!dirty_) return;
        if (path_.empty()) path_ = profile_path();
        save_unlocked();
        dirty_ = false;
    }

    // Record a compute execution sample for a backend ("CPU", "CUDA0", "Vulkan0", ...).
    // If upper_bound_only is true (e.g., async GPU finished before CPU sync), only nudge
    // the profile faster when current estimate exceeds observed wall time.
    void record_compute(const std::string& dev, double time_ns,
                        double expert_mb, uint32_t n_experts, double total_tok_hits,
                        bool upper_bound_only = false) {
        if (dev.empty() || time_ns <= 1000.0 || expert_mb <= 0.01 || n_experts == 0) return;
        const double total_weight_mb = expert_mb * static_cast<double>(n_experts);
        const double avg_tok = (total_tok_hits > 0.0)
            ? (total_tok_hits / static_cast<double>(n_experts))
            : 1.0;
        const bool is_compute_regime = (total_tok_hits >= 16.0 && avg_tok > 4.0);

        std::lock_guard<std::mutex> lk(mtx_);
        if (!loaded_) { loaded_ = true; path_ = profile_path(); load_unlocked(); }
        auto& p = devs_[dev];

        constexpr double alpha_fast = 0.20;
        constexpr double alpha_steady = 0.10;

        // Track fixed per-layer launch/sync base overhead on tiny small-batch samples.
        if (!upper_bound_only && !is_compute_regime && n_experts <= 2) {
            const double est_bw_ns = ((p.samples_bw > 0) ? p.bw_ns_per_mb : default_bw_ns(dev)) * total_weight_mb;
            const double obs_base = std::max(0.0, std::min(time_ns * 0.75, time_ns - est_bw_ns * 0.5));
            if (p.samples_base == 0) {
                p.base_overhead_ns = obs_base;
            } else {
                const double ab = (obs_base < p.base_overhead_ns) ? 0.25 : 0.08;
                p.base_overhead_ns = p.base_overhead_ns * (1.0 - ab) + obs_base * ab;
            }
            p.samples_base++;
        }

        const double eff_base = (p.samples_base > 0) ? std::min(p.base_overhead_ns, time_ns * 0.5) : 0.0;
        const double net_time_ns = std::max(1000.0, time_ns - eff_base);

        if (is_compute_regime) {
            const double obs = net_time_ns / (total_tok_hits * expert_mb);
            if (obs <= 0.1 || obs > 1e8) return;
            if (upper_bound_only) {
                const double cur = (p.samples_compute > 0) ? p.compute_ns_per_tok_mb : default_compute_ns(dev);
                if (cur > obs * 0.90) {
                    const double target = obs * 0.75;
                    p.compute_ns_per_tok_mb = (p.samples_compute == 0) ? target : (cur * 0.85 + target * 0.15);
                    p.samples_compute++;
                    mark_dirty_unlocked();
                }
            } else {
                const double a = (p.samples_compute < 16) ? alpha_fast : alpha_steady;
                p.compute_ns_per_tok_mb = (p.samples_compute == 0)
                    ? obs : (p.compute_ns_per_tok_mb * (1.0 - a) + obs * a);
                p.samples_compute++;
                mark_dirty_unlocked();
            }
        } else {
            const double obs = net_time_ns / total_weight_mb;
            if (obs <= 10.0 || obs > 1e9) return;
            if (upper_bound_only) {
                const double cur = (p.samples_bw > 0) ? p.bw_ns_per_mb : default_bw_ns(dev);
                if (cur > obs * 0.90) {
                    const double target = obs * 0.75;
                    p.bw_ns_per_mb = (p.samples_bw == 0) ? target : (cur * 0.85 + target * 0.15);
                    p.samples_bw++;
                    mark_dirty_unlocked();
                }
            } else {
                const double a = (p.samples_bw < 16) ? alpha_fast : alpha_steady;
                p.bw_ns_per_mb = (p.samples_bw == 0)
                    ? obs : (p.bw_ns_per_mb * (1.0 - a) + obs * a);
                p.samples_bw++;
                mark_dirty_unlocked();
            }
        }
    }

    void record_dma_h2d(const std::string& dev, double time_ns, double bytes_mb) {
        if (dev.empty() || time_ns <= 1000.0 || bytes_mb <= 0.01) return;
        const double obs = time_ns / bytes_mb;
        if (obs <= 50.0 || obs > 1e9) return;

        std::lock_guard<std::mutex> lk(mtx_);
        if (!loaded_) { loaded_ = true; path_ = profile_path(); load_unlocked(); }
        auto& p = devs_[dev];
        const double a = (p.samples_dma < 16) ? 0.20 : 0.10;
        p.dma_h2d_ns_per_mb = (p.samples_dma == 0)
            ? obs : (p.dma_h2d_ns_per_mb * (1.0 - a) + obs * a);
        p.samples_dma++;
        mark_dirty_unlocked();
    }

    double predict_expert_ns(const std::string& dev, double expert_mb, double tok_hits) const {
        std::lock_guard<std::mutex> lk(mtx_);
        return predict_expert_ns_unlocked(dev, expert_mb, tok_hits);
    }

    double predict_dma_ns(const std::string& dev, double expert_mb) const {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = devs_.find(dev);
        const double rate = (it != devs_.end() && it->second.samples_dma > 0)
            ? it->second.dma_h2d_ns_per_mb : 120'000.0; // default ~8.3 GB/s PCIe 3.0
        return std::max(50'000.0, rate * std::max(0.1, expert_mb));
    }

    // Optimal fraction of layer work that should run on `dev` (vs CPU) so
    // base_dev + r * N * c_dev == base_cpu + (1 - r) * N * c_cpu.
    // Returns 0.0 when `dev`'s launch/sync base overhead alone exceeds CPU's
    // total layer time, and applies a 0.80 margin when `dev` is slower than CPU
    // per expert so jitter does not turn the slower device into a straggler.
    double optimal_dev_work_share(const std::string& dev, double expert_mb,
                                  double avg_tok_per_exp, uint32_t n_active_exp = 1) const {
        std::lock_guard<std::mutex> lk(mtx_);
        const double c_dev = predict_expert_work_ns_unlocked(dev, expert_mb, avg_tok_per_exp);
        const double c_cpu = predict_expert_work_ns_unlocked("CPU", expert_mb, avg_tok_per_exp);
        if (c_dev <= 0.0 || c_cpu <= 0.0) return 0.50;
        const double base_dev = base_overhead_ns_unlocked(dev);
        const double base_cpu = base_overhead_ns_unlocked("CPU");
        const double n = static_cast<double>(std::max<uint32_t>(1u, n_active_exp));
        const double num = (base_cpu - base_dev) + n * c_cpu;
        const double den = n * (c_dev + c_cpu);
        if (num <= 0.0 || den <= 0.0) return 0.0;
        double share = num / den;
        if (c_dev > c_cpu) share *= 0.80;
        if (share < 0.02) return 0.0;
        return std::min(0.88, share);
    }

    // Returns true when `dev` executes a single expert faster than CPU at this
    // token density (ignoring fixed per-layer base overhead).
    bool is_dev_faster_than_cpu(const std::string& dev, double expert_mb, double avg_tok_per_exp) const {
        std::lock_guard<std::mutex> lk(mtx_);
        const double c_dev = predict_expert_work_ns_unlocked(dev, expert_mb, avg_tok_per_exp);
        const double c_cpu = predict_expert_work_ns_unlocked("CPU", expert_mb, avg_tok_per_exp);
        return c_dev < c_cpu;
    }

    // Returns true when async H2D DMA + GPU compute for `k_miss` decode RAM misses
    // beats CPU in-place compute + mixed-execution split overhead (~0.35 ms).
    bool should_use_decode_scratch_dma(const std::string& dev, double expert_mb,
                                       uint32_t k_miss, double avg_tok_per_miss,
                                       double mixed_overhead_ns = 350'000.0) const {
        if (dev.empty() || k_miss == 0 || expert_mb <= 0.0) return false;
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = devs_.find(dev);
        const double dma_rate = (it != devs_.end() && it->second.samples_dma > 0)
            ? it->second.dma_h2d_ns_per_mb : 120'000.0;
        const double t_dma = std::max(50'000.0, dma_rate * std::max(0.1, expert_mb * static_cast<double>(k_miss)));
        const double t_gpu = static_cast<double>(k_miss) * predict_expert_work_ns_unlocked(dev, expert_mb, avg_tok_per_miss);
        const double t_cpu = static_cast<double>(k_miss) * predict_expert_work_ns_unlocked("CPU", expert_mb, avg_tok_per_miss);
        return (t_dma + t_gpu) < (t_cpu + mixed_overhead_ns);
    }

    // Init-time gate for reserving VRAM tail scratch slots: keeps slots available
    // while the machine profile is still uncalibrated, and skips reservation (returning
    // all slots to the resident cache) once calibrated samples show k_miss=1 H2D DMA
    // cannot beat CPU in-place compute on this device/CPU pair.
    bool should_reserve_decode_scratch_slots(const std::string& dev, double expert_mb,
                                             double mixed_overhead_ns = 350'000.0) const {
        if (dev.empty() || expert_mb <= 0.0) return true;
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = devs_.find(dev);
        if (it == devs_.end() || it->second.samples_dma == 0 || it->second.samples_bw == 0) {
            return true;
        }
        const double t_dma = std::max(50'000.0, it->second.dma_h2d_ns_per_mb * std::max(0.1, expert_mb));
        const double t_gpu_dec = predict_expert_work_ns_unlocked(dev, expert_mb, 1.0);
        const double t_cpu_dec = predict_expert_work_ns_unlocked("CPU", expert_mb, 1.0);
        if ((t_dma + t_gpu_dec) < (t_cpu_dec + mixed_overhead_ns)) return true;
        // Phase 3: also reserve tail scratch slots when Prefill overload offload (heavy expert ~64 tok) beats CPU.
        const double t_gpu_pre = predict_expert_work_ns_unlocked(dev, expert_mb, 64.0);
        const double t_cpu_pre = predict_expert_work_ns_unlocked("CPU", expert_mb, 64.0);
        return (t_dma + t_gpu_pre) < t_cpu_pre;
    }

    // Returns true when this device still needs initial exact calibration samples (< 16)
    // for the given regime (bandwidth vs compute).
    bool needs_calibration(const std::string& dev, bool is_compute_regime) const {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = devs_.find(dev);
        if (it == devs_.end()) return true;
        return is_compute_regime ? (it->second.samples_compute < 16) : (it->second.samples_bw < 16);
    }

private:
    static std::atomic<bool>& alive_flag() {
        static std::atomic<bool> alive{false};
        return alive;
    }

    hw_profile_store() {
        alive_flag().store(true, std::memory_order_release);
    }

    ~hw_profile_store() {
        // Flush before clearing alive_flag so profiles are persisted even if
        // atexit destroys hw_profile_store before g_pools / expert_scheduler.
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (dirty_) {
                if (path_.empty()) path_ = profile_path();
                save_unlocked();
                dirty_ = false;
            }
        }
        alive_flag().store(false, std::memory_order_release);
    }

    static bool is_cpu_name(const std::string& dev) {
        return dev == "CPU" || dev == "RAM" || dev.rfind("CPU", 0) == 0;
    }

    static double default_bw_ns(const std::string& dev) {
        // CPU DDR4 ~35 GB/s -> 28,500 ns/MB; GPU HBM/GDDR ~350 GB/s -> 2,850 ns/MB
        return is_cpu_name(dev) ? 28'500.0 : 2'850.0;
    }

    static double default_compute_ns(const std::string& dev) {
        // Conservative roofline defaults before first live samples arrive
        return is_cpu_name(dev) ? 4'500.0 : 600.0;
    }

    double base_overhead_ns_unlocked(const std::string& dev) const {
        auto it = devs_.find(dev);
        if (it != devs_.end() && it->second.samples_base > 0) {
            return it->second.base_overhead_ns;
        }
        return 0.0;
    }

    double predict_expert_work_ns_unlocked(const std::string& dev, double expert_mb, double tok_hits) const {
        const double mb = std::max(0.1, expert_mb);
        const double tk = std::max(1.0, tok_hits);
        double bw = default_bw_ns(dev);
        double cp = default_compute_ns(dev);
        auto it = devs_.find(dev);
        if (it != devs_.end()) {
            if (it->second.samples_bw > 0) bw = it->second.bw_ns_per_mb;
            if (it->second.samples_compute > 0) cp = it->second.compute_ns_per_tok_mb;
        }
        return std::max(bw * mb, cp * mb * tk);
    }

    double predict_expert_ns_unlocked(const std::string& dev, double expert_mb, double tok_hits) const {
        const double tk = std::max(1.0, tok_hits);
        const double base = base_overhead_ns_unlocked(dev);
        // Amortize fixed per-layer launch/sync overhead across active token hits.
        return (base / tk) + predict_expert_work_ns_unlocked(dev, expert_mb, tk);
    }

    void mark_dirty_unlocked() {
        dirty_ = true;
        updates_since_flush_++;
        if (updates_since_flush_ >= 128) {
            updates_since_flush_ = 0;
            if (path_.empty()) path_ = profile_path();
            save_unlocked();
            dirty_ = false;
        }
    }

    void load_unlocked() {
        std::ifstream ifs(path_);
        if (!ifs.is_open()) return;
        std::string line;
        std::string cur_dev;
        while (std::getline(ifs, line)) {
            // Simple line-based parser for our own formatted JSON:
            //   "DEV_NAME": {
            //     "bw_ns_per_mb": 1234.5,
            //     ...
            //   }
            auto q1 = line.find('"');
            if (q1 == std::string::npos) continue;
            auto q2 = line.find('"', q1 + 1);
            if (q2 == std::string::npos) continue;
            std::string key = line.substr(q1 + 1, q2 - q1 - 1);
            if (line.find('{', q2) != std::string::npos) {
                if (key != "devices") cur_dev = key;
                continue;
            }
            if (cur_dev.empty()) continue;
            auto colon = line.find(':', q2);
            if (colon == std::string::npos) continue;
            std::string val_str = line.substr(colon + 1);
            double val = std::strtod(val_str.c_str(), nullptr);
            auto& p = devs_[cur_dev];
            if (key == "bw_ns_per_mb") p.bw_ns_per_mb = val;
            else if (key == "compute_ns_per_tok_mb") p.compute_ns_per_tok_mb = val;
            else if (key == "dma_h2d_ns_per_mb") p.dma_h2d_ns_per_mb = val;
            else if (key == "samples_bw") p.samples_bw = static_cast<uint64_t>(std::max(0.0, val));
            else if (key == "samples_compute") p.samples_compute = static_cast<uint64_t>(std::max(0.0, val));
            else if (key == "samples_dma") p.samples_dma = static_cast<uint64_t>(std::max(0.0, val));
            else if (key == "base_overhead_ns") p.base_overhead_ns = val;
            else if (key == "samples_base") p.samples_base = static_cast<uint64_t>(std::max(0.0, val));
        }
    }

    void save_unlocked() const {
        try {
            std::filesystem::path p(path_);
            if (p.has_parent_path()) {
                std::error_code ec;
                std::filesystem::create_directories(p.parent_path(), ec);
            }
            std::string tmp_path = path_ + ".tmp";
            std::ofstream ofs(tmp_path, std::ios::trunc);
            if (!ofs.is_open()) return;
            ofs << "{\n  \"version\": 1,\n  \"devices\": {\n";
            size_t idx = 0;
            for (const auto& kv : devs_) {
                const auto& d = kv.second;
                ofs << "    \"" << kv.first << "\": {\n";
                ofs << "      \"bw_ns_per_mb\": " << d.bw_ns_per_mb << ",\n";
                ofs << "      \"compute_ns_per_tok_mb\": " << d.compute_ns_per_tok_mb << ",\n";
                ofs << "      \"dma_h2d_ns_per_mb\": " << d.dma_h2d_ns_per_mb << ",\n";
                ofs << "      \"samples_bw\": " << d.samples_bw << ",\n";
                ofs << "      \"samples_compute\": " << d.samples_compute << ",\n";
                ofs << "      \"base_overhead_ns\": " << d.base_overhead_ns << ",\n";
                ofs << "      \"samples_dma\": " << d.samples_dma << ",\n";
                ofs << "      \"samples_base\": " << d.samples_base << "\n";
                ofs << "    }" << (++idx < devs_.size() ? "," : "") << "\n";
            }
            ofs << "  }\n}\n";
            ofs.close();
            std::error_code ec;
            std::filesystem::rename(tmp_path, path_, ec);
            if (ec) {
                std::filesystem::remove(path_, ec);
                std::filesystem::rename(tmp_path, path_, ec);
            }
        } catch (...) {
            // Best-effort persistence; never fail inference on I/O error
        }
    }

    mutable std::mutex mtx_;
    bool loaded_ = false;
    bool dirty_ = false;
    uint32_t updates_since_flush_ = 0;
    std::string path_;
    std::unordered_map<std::string, hw_dev_profile_t> devs_;
};

} // namespace stream_moe
