// Offline scheduler simulator wrapping real expert_scheduler (scheduler.cpp)
// Replays SMID v1 routing traces (e.g. temp/qwen4_dsh_ids12130540.bin) across
// eviction, replica-protection, direct-drop, and promotion-throttling policies.
#include "backend/scheduler.h"
#include "backend/hw_profile.h"
#include "io/async_dio.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using namespace stream_moe;

namespace {

static const int k_layer_group[41] = {
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    1,1,1,1,1,1,1,1,
    2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,
    3
};
static const uint32_t k_vram_8192[4] = { 1505, 838, 1505, 256 };

struct smid_rec_t {
    uint32_t batch_seq;
    uint32_t n_t;
    uint16_t layer;
    uint16_t n_active;
    uint16_t mk_nt;
    uint16_t mk_k;
    uint32_t data_off;
};

struct smid_trace_t {
    uint32_t n_layer = 0;
    uint32_t n_expert = 0;
    std::vector<smid_rec_t> recs;
    std::vector<uint16_t> u16_pool;
};

static bool load_smid(const char* path, smid_trace_t& tr) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    char magic[4];
    uint32_t ver = 0, nl = 0, ne = 0;
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "SMID", 4) != 0) {
        std::fclose(f);
        return false;
    }
    if (std::fread(&ver, 4, 1, f) != 1 ||
        std::fread(&nl,  4, 1, f) != 1 ||
        std::fread(&ne,  4, 1, f) != 1) {
        std::fclose(f);
        return false;
    }
    tr.n_layer = nl;
    tr.n_expert = ne;
    tr.recs.reserve(210000);
    tr.u16_pool.reserve(16u * 1024u * 1024u);

    for (;;) {
        uint32_t bseq = 0, nt = 0;
        uint16_t lay = 0, nact = 0, mk_nt = 0, mk_k = 0;
        if (std::fread(&bseq, 4, 1, f) != 1) break;
        if (std::fread(&nt,   4, 1, f) != 1) break;
        if (std::fread(&lay,  2, 1, f) != 1) break;
        if (std::fread(&nact, 2, 1, f) != 1) break;
        if (std::fread(&mk_nt,2, 1, f) != 1) break;
        if (std::fread(&mk_k, 2, 1, f) != 1) break;

        const size_t need = static_cast<size_t>(nact) * 2u + static_cast<size_t>(mk_nt) * mk_k;
        const size_t off = tr.u16_pool.size();
        tr.u16_pool.resize(off + need);
        if (need > 0 && std::fread(tr.u16_pool.data() + off, sizeof(uint16_t), need, f) != need) {
            tr.u16_pool.resize(off);
            break;
        }
        tr.recs.push_back({ bseq, nt, lay, nact, mk_nt, mk_k, static_cast<uint32_t>(off) });
    }
    std::fclose(f);
    return !tr.recs.empty();
}

static const char* DUMMY_FILE = "temp/sim_sched_dummy.bin";
static constexpr size_t SIM_EXPERT_BYTES = 4096;

static bool ensure_dummy_file(uint32_t n_experts) {
    std::filesystem::path p(DUMMY_FILE);
    if (p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    const size_t need_bytes = static_cast<size_t>(n_experts + 2) * SIM_EXPERT_BYTES;
    std::error_code ec;
    if (std::filesystem::exists(p, ec) && std::filesystem::file_size(p, ec) >= need_bytes) {
        return true;
    }
    std::ofstream out(DUMMY_FILE, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) return false;
    std::vector<uint8_t> zeros(need_bytes, 0x5A);
    out.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(zeros.size()));
    return out.good();
}

static moe_model_topology_t build_sim_topo(uint32_t n_layer, uint32_t n_expert) {
    moe_model_topology_t topo;
    topo.n_layer = n_layer;
    topo.n_expert = n_expert;
    topo.n_expert_used = 8;
    topo.embedding_length = 2048;
    topo.expert_slot_size = SIM_EXPERT_BYTES;
    topo.experts.resize(static_cast<size_t>(n_layer) * n_expert);

    for (uint32_t g = 0; g < 4; ++g) {
        moe_model_topology_t::expert_group_t grp;
        grp.idx = g;
        grp.expert_size = SIM_EXPERT_BYTES;
        for (uint32_t l = 0; l < n_layer; ++l) {
            if (static_cast<uint32_t>(k_layer_group[l]) == g) grp.layers.push_back(l);
        }
        grp.total_bytes = static_cast<uint64_t>(grp.layers.size()) * n_expert * grp.expert_size;
        moe_model_topology_t::expert_group_t::column_t col;
        col.col_index = 0;
        col.name = "blk.0.ffn_gate_exps.weight";
        col.tag = "gate";
        col.ggml_type = 0;
        col.ne[0] = 32; col.ne[1] = 32; col.ne[2] = 1; col.ne[3] = 1;
        col.per_expert = SIM_EXPERT_BYTES;
        grp.columns.push_back(col);
        topo.groups.push_back(grp);
    }

    for (uint32_t l = 0; l < n_layer; ++l) {
        for (uint32_t e = 0; e < n_expert; ++e) {
            auto& info = topo.experts[static_cast<size_t>(l) * n_expert + e];
            info.layer_idx = static_cast<int32_t>(l);
            info.expert_idx = static_cast<int32_t>(e);
            sub_tensor_info_t st;
            st.name = "ffn_gate_exps.weight";
            st.shard_idx = 0;
            st.abs_file_offset = static_cast<uint64_t>(e + 1) * SIM_EXPERT_BYTES;
            st.byte_size = SIM_EXPERT_BYTES;
            st.slot_offset = 0;
            info.sub_tensors.push_back(st);
            info.total_expert_bytes = SIM_EXPERT_BYTES;
            sub_tensor_req_t req;
            req.shard_idx = 0;
            req.file_offset = st.abs_file_offset;
            req.byte_size = st.byte_size;
            req.column = 0;
            req.col_off = 0;
            info.read_plan = build_expert_read_plan(&req, 1);
        }
    }
    topo.expert_dio_staging_size = topo.experts[0].read_plan.total_staging_size;
    return topo;
}

static expert_scheduler::pool_dma_token_t sim_dma_read(void*, size_t, void*, size_t) { return nullptr; }
static expert_scheduler::pool_dma_token_t sim_dma_write(void*, size_t, const void*, size_t) { return nullptr; }
static bool sim_dma_wait(expert_scheduler::pool_dma_token_t) { return true; }
static bool sim_dma_poll(expert_scheduler::pool_dma_token_t) { return true; }

struct sim_stats_t {
    uint64_t pf_reqs = 0, pf_vram = 0, pf_ram = 0, pf_ssd = 0;
    uint64_t dc_reqs = 0, dc_vram = 0, dc_ram = 0, dc_ssd = 0;
    uint64_t r2v = 0, v2r = 0, ccpy = 0, nine_z = 0, drops = 0, ev_stalls = 0, pin_stalls = 0;
    double elapsed_s = 0.0;
};

static sim_stats_t run_one(const smid_trace_t& tr,
                           const moe_model_topology_t& topo,
                           uint32_t ram_slots_total,
                           const sched_policy_cfg_t& cfg) {
    sim_stats_t st;
    auto dio = async_dio_engine::create(128);
    if (!dio) return st;
    dio_file_t* f = dio->open_file(DUMMY_FILE);
    if (!f) return st;
    std::vector<dio_file_t*> files = { f };

    std::vector<vram_region_t> vregions;
    for (uint32_t g = 0; g < 4; ++g) {
        vram_region_t vr;
        vr.pool = 1;
        vr.group = g;
        vr.base = reinterpret_cast<uint8_t*>(0x10000);
        vr.host_mapped = false;
        vr.n_slots = k_vram_8192[g];
        vr.buf = reinterpret_cast<void*>(0x10000);
        vr.dev_name = "CUDA0";
        vregions.push_back(vr);
    }

    const size_t ram_bytes = static_cast<size_t>(ram_slots_total) * SIM_EXPERT_BYTES;
    expert_scheduler sched;
    sched.set_policy_cfg(cfg);
    if (!sched.init(topo, *dio, files, ram_bytes, vregions)) {
        dio->close_file(f);
        return st;
    }
    sched.register_pool_device_name(1, "CUDA0");
    sched.set_pool_dma_read(1, sim_dma_read);
    sched.set_pool_dma_write(1, sim_dma_write);
    sched.set_pool_dma_wait(1, sim_dma_wait);
    sched.set_pool_dma_poll(1, sim_dma_poll);
    sched.start();

    const auto t0 = std::chrono::steady_clock::now();
    expert_handle_t handles[256];
    batch_await_t await;
    uint64_t expected_ev = 0;

    for (size_t ri = 0; ri < tr.recs.size(); ++ri) {
        const auto& r = tr.recs[ri];
        const uint16_t* exp = tr.u16_pool.data() + r.data_off;
        const uint16_t* cnt = exp + r.n_active;
        const uint16_t* mk = (r.mk_nt > 0 && r.mk_k > 0) ? (cnt + r.n_active) : nullptr;

        uint64_t needed[BITMAP_WORDS] = { 0 };
        for (uint16_t i = 0; i < r.n_active; ++i) {
            if (exp[i] < tr.n_expert) expert_scheduler::bit_set(needed, exp[i]);
        }

        uint32_t hits = 0, misses = 0;
        const int32_t got = sched.pin_layer(r.layer, needed, await, handles, 256, &hits, &misses);
        if (got < 0) break;

        uint32_t v_hits = 0;
        for (uint32_t i = 0; i < hits; ++i) {
            if (handles[i].pool == 1) ++v_hits;
        }
        const uint32_t r_hits = hits - v_hits;
        if (r.n_t > 16) {
            st.pf_reqs += static_cast<uint64_t>(hits + misses);
            st.pf_vram += v_hits;
            st.pf_ram  += r_hits;
            st.pf_ssd  += misses;
        } else {
            st.dc_reqs += static_cast<uint64_t>(hits + misses);
            st.dc_vram += v_hits;
            st.dc_ram  += r_hits;
            st.dc_ssd  += misses;
        }

        sched.publish_layer_ids(r.layer, r.batch_seq, r.n_t, 0, exp, cnt, r.n_active,
                                mk, r.mk_nt, static_cast<uint8_t>(r.mk_k));
        ++expected_ev;
        while (sched.telemetry_events() < expected_ev) {
            global_expert_scheduler::instance().notify_work();
            std::this_thread::yield();
        }
        for (int32_t i = 0; i < got; ++i) sched.unpin(handles[i]);
    }

    st.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    st.r2v = sched.moves_r2v();
    st.v2r = sched.moves_v2r();
    st.ccpy = sched.vram_clean_copies();
    st.nine_z = sched.nine_zero_cost_evicts();
    st.drops = sched.vram_direct_drops();
    st.ev_stalls = sched.alloc_evict_stalls();
    st.pin_stalls = sched.pin_stalls();

    sched.stop();
    dio->close_file(f);
    return st;
}

} // namespace

int main(int argc, char** argv) {
    const char* trace_path = "temp/qwen4_dsh_ids12130540.bin";
    bool quick_mode = false;
    int pool_filter = -1; // -1=all, 0=big, 1=mid, 2=tight
    for (int ai = 1; ai < argc; ++ai) {
        if (std::strcmp(argv[ai], "--quick") == 0) quick_mode = true;
        else if (std::strcmp(argv[ai], "--pool") == 0 && ai + 1 < argc) {
            ++ai;
            if (std::strcmp(argv[ai], "big") == 0) pool_filter = 0;
            else if (std::strcmp(argv[ai], "mid") == 0) pool_filter = 1;
            else if (std::strcmp(argv[ai], "tight") == 0) pool_filter = 2;
        }
        else trace_path = argv[ai];
    }
    smid_trace_t tr;
    if (!load_smid(trace_path, tr)) {
        std::fprintf(stderr, "Failed to load %s\n", trace_path);
        return 1;
    }
    if (!ensure_dummy_file(tr.n_expert)) {
        std::fprintf(stderr, "Failed to create dummy file\n");
        return 1;
    }
    // Seed P100-like hw_profile so is_dev_faster_than_cpu("CUDA0", ...) is true
    hw_profile_store::instance().record_compute("CUDA0", 1'000'000.0, 10, 10.0, 1.8, false);
    hw_profile_store::instance().record_compute("CPU",   5'000'000.0, 10, 10.0, 1.8, false);

    moe_model_topology_t topo = build_sim_topo(tr.n_layer, tr.n_expert);
    std::printf("Loaded %s: nl=%u ne=%u recs=%zu\n", trace_path, tr.n_layer, tr.n_expert, tr.recs.size());

    auto legacy_base = []() {
        sched_policy_cfg_t c;
        c.vram_replica_mult    = 1.0 / 1.08;
        c.vram_use_dmod        = false;
        c.ram_replica_mult     = 1e-9;
        c.ram_replica_inv_lfu  = true;
        c.vram_drop_lfu_thresh = -1.0;
        c.promo_admit_margin   = 1.08;
        c.promo_max_if         = 4u;
        c.promo_min_lfu        = 0.0;
        c.bbr_promo_cc         = false;
        c.adaptive_pressure    = false;
        c.vram_clean_cushion   = 0u;
        c.dynamic_move_inflight = false;
        return c;
    };

    struct case_t { const char* name; sched_policy_cfg_t cfg; };
    std::vector<case_t> cases;

    // 1. Legacy baseline
    { auto c = legacy_base(); cases.push_back({"baseline", c}); }
    // 2. Both-sides replica penalty (1e-9) + d_mod
    { auto c = legacy_base(); c.vram_replica_mult = 1e-9; c.vram_use_dmod = true; cases.push_back({"both_rep1e-9_dmod", c}); }
    // 3. Both-sides replica penalty + d_mod + lower promo (margin=1.5, max_if=2)
    { auto c = legacy_base(); c.vram_replica_mult = 1e-9; c.vram_use_dmod = true; c.promo_admit_margin = 1.5; c.promo_max_if = 2; cases.push_back({"both_rep1e-9_m1.5_if2", c}); }
    // 4. Both-sides replica penalty + d_mod + margin=2.0, max_if=1
    { auto c = legacy_base(); c.vram_replica_mult = 1e-9; c.vram_use_dmod = true; c.promo_admit_margin = 2.0; c.promo_max_if = 1; cases.push_back({"both_rep1e-9_m2.0_if1", c}); }
    // 5. Freq-reversible replica protection (both sides 0.15x, non-inv) + d_mod
    { auto c = legacy_base(); c.vram_replica_mult = 0.15; c.vram_use_dmod = true; c.ram_replica_mult = 0.15; c.ram_replica_inv_lfu = false; c.promo_admit_margin = 1.5; c.promo_max_if = 2; cases.push_back({"freq_prot_0.15_m1.5_if2", c}); }
    // 6. Freq-reversible replica protection (0.05x, non-inv) + d_mod + margin=1.5
    { auto c = legacy_base(); c.vram_replica_mult = 0.05; c.vram_use_dmod = true; c.ram_replica_mult = 0.05; c.ram_replica_inv_lfu = false; c.promo_admit_margin = 1.5; c.promo_max_if = 2; cases.push_back({"freq_prot_0.05_m1.5_if2", c}); }
    // 7. Freq-dominant (barely cares about replica: 0.75x / 0.50x)
    { auto c = legacy_base(); c.vram_replica_mult = 0.75; c.vram_use_dmod = false; c.ram_replica_mult = 0.50; c.ram_replica_inv_lfu = false; c.promo_admit_margin = 1.5; c.promo_max_if = 2; cases.push_back({"freq_dom_0.75_m1.5_if2", c}); }
    // 8. Freq-dominant + d_mod + margin=2.0
    { auto c = legacy_base(); c.vram_replica_mult = 0.75; c.vram_use_dmod = true; c.ram_replica_mult = 0.50; c.ram_replica_inv_lfu = false; c.promo_admit_margin = 2.0; c.promo_max_if = 2; cases.push_back({"freq_dom_dmod_m2.0_if2", c}); }
    // 9. Direct drop path (drop_lfu=0.5) + current eviction + margin=1.5
    { auto c = legacy_base(); c.vram_drop_lfu_thresh = 0.5; c.promo_admit_margin = 1.5; c.promo_max_if = 2; cases.push_back({"direct_drop_0.5_m1.5", c}); }
    // 10. Direct drop (0.5) + freq_prot_0.15 + dmod + margin=1.5 (new production default)
    { sched_policy_cfg_t c; c.bbr_promo_cc = false; c.adaptive_pressure = false; c.vram_clean_cushion = 0u; cases.push_back({"drop0.5_prot0.15_m1.5", c}); }
    // 11. Zero reactive promo (max_if=0)
    { auto c = legacy_base(); c.promo_max_if = 0; cases.push_back({"no_reactive_promo", c}); }
    // 12. Conservative promo (margin=2.5, max_if=1, min_lfu=2.0) + both_rep1e-9
    { auto c = legacy_base(); c.vram_replica_mult = 1e-9; c.vram_use_dmod = true; c.promo_admit_margin = 2.5; c.promo_max_if = 1; c.promo_min_lfu = 2.0; cases.push_back({"cons_m2.5_if1_lfu2", c}); }
    // 13. Adaptive capacity-pressure gating without clean-copy cushion
    { sched_policy_cfg_t c; c.bbr_promo_cc = false; c.adaptive_pressure = true; c.vram_clean_cushion = 0u; cases.push_back({"adaptive_nocush", c}); }
    // 14. New production default: adaptive pressure + clean-copy cushion (12) + dynamic inflight
    { sched_policy_cfg_t c; c.bbr_promo_cc = false; cases.push_back({"adaptive_cushion12", c}); }

    const uint32_t pools[3] = { 12288u, 5120u, 3072u }; // 24G (wide), 10G (mid), 6G (tight)
    const char* pnames[3] = { "BIG_24G", "MID_10G", "TIGHT_6G" };

    for (int pi = 0; pi < 3; ++pi) {
        if (pool_filter >= 0 && pi != pool_filter) continue;
        std::printf("\n=== POOL: CUDA0:8192 (4104 slots) + %s (%u RAM slots) ===\n", pnames[pi], pools[pi]);
        std::printf("%-24s | PF_VRAM%% PF_RAM%% PF_SSD%% | DC_VRAM%% DC_RAM%% DC_SSD%% |   R2V    V2R   CCPY  9COST  DROP STALL |   s\n", "Policy");
        for (const auto& cs : cases) {
            if (quick_mode && std::strcmp(cs.name, "baseline") != 0 &&
                std::strcmp(cs.name, "freq_prot_0.15_m1.5_if2") != 0 &&
                std::strcmp(cs.name, "drop0.5_prot0.15_m1.5") != 0 &&
                std::strcmp(cs.name, "adaptive_nocush") != 0 &&
                std::strcmp(cs.name, "adaptive_cushion12") != 0) {
                continue;
            }
            const auto st = run_one(tr, topo, pools[pi], cs.cfg);
            const double pf_tot = st.pf_reqs ? static_cast<double>(st.pf_reqs) : 1.0;
            const double dc_tot = st.dc_reqs ? static_cast<double>(st.dc_reqs) : 1.0;
            std::printf("%-24s | %6.2f%% %6.2f%% %6.2f%% | %6.2f%% %6.2f%% %6.2f%% | %6llu %6llu %6llu %5llu %5llu %5llu | %.2f\n",
                cs.name,
                100.0 * st.pf_vram / pf_tot, 100.0 * st.pf_ram / pf_tot, 100.0 * st.pf_ssd / pf_tot,
                100.0 * st.dc_vram / dc_tot, 100.0 * st.dc_ram / dc_tot, 100.0 * st.dc_ssd / dc_tot,
                static_cast<unsigned long long>(st.r2v),
                static_cast<unsigned long long>(st.v2r),
                static_cast<unsigned long long>(st.ccpy),
                static_cast<unsigned long long>(st.nine_z),
                static_cast<unsigned long long>(st.drops),
                static_cast<unsigned long long>(st.ev_stalls),
                st.elapsed_s);
            std::fflush(stdout);
        }
    }
    return 0;
}
