#include "backend/scheduler.h"
#include "common/logger.h"
#include "common/tsc.h"
#include "common/types.h"

#include <cstring>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

// Per-expert / per-event diagnostics (move, load, alloc, evict, pin ticks) are
// temporary debug output: compiled only under STREAM_MOE_TENSOR_DUMP (the
// StreamMoE_dump_dbg tag). Without the macro the argument expression is not
// even evaluated (no ostringstream cost). ring-full (:691) intentionally stays
// a plain LOG_DEBUG - it is a real retry traceback worth having in any build.
#ifdef STREAM_MOE_TENSOR_DUMP
#define SCHED_DIAG(msg) LOG_DEBUG(msg)
#else
#define SCHED_DIAG(msg) do { } while (0)
#endif

namespace stream_moe {

expert_scheduler::~expert_scheduler() {
#ifdef STREAM_MOE_TENSOR_DUMP
    // Quiesce before the exit audit: a prefetch DIO load or a cross-pool move
    // may still be in flight. Sleep FIRST (still registered - the worker thread
    // keeps draining this pool's completions + moves, settling them to READY +
    // refcount 0), THEN stop() joins the worker. A sleep after stop() would be
    // useless: stop() unregisters first and no one settles the in-flight IO,
    // leaving slots in IO_INFLIGHT / EVICTING -> spurious audit hits.
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
#endif
    stop();
    if (ids_dump_fp_) {
        std::fflush(ids_dump_fp_);
        std::fclose(ids_dump_fp_);
        ids_dump_fp_ = nullptr;
    }
#ifdef STREAM_MOE_TENSOR_DUMP
    // Exit-time slot leak audit: after stop() the scheduler thread is gone and
    // llama contexts (which hold the exec pins) are already destroyed, so every
    // slot refcount should be 0. Any residual pin or abnormal leftover state is
    // a bug (double-pin, missed unpin, aborted move) worth reporting on stdout.
    debug_dump_exit_slots();
#endif
    if (pool_base_) {
        async_dio_engine::free_aligned(pool_base_);
        pool_base_ = nullptr;
    }
    if (load_pool_) {
        async_dio_engine::free_aligned(load_pool_);
        load_pool_ = nullptr;
    }
    if (move_bounce_) {
        async_dio_engine::free_aligned(move_bounce_);
        move_bounce_ = nullptr;
        move_bounce_size_ = 0;
    }
}

bool expert_scheduler::init(const moe_model_topology_t& topo, async_dio_engine& dio,
                            const std::vector<dio_file_t*>& files, size_t pool_bytes,
                            const std::vector<vram_region_t>& vregions) {
    topo_ = &topo;
    dio_  = &dio;
    files_ = files;

    // Batch bitmap capacity check (2026-09): requests encode a layer's expert
    // set as a fixed-size bitmap. Fail fast here (load-time) instead of at a
    // random compute step when an expert index overflows the bitmap.
    if (topo.n_expert > MAX_EXPERTS_PER_LAYER) {
        LOG_ERROR("expert_scheduler: model has " << topo.n_expert
                  << " experts/layer, batch bitmap supports " << MAX_EXPERTS_PER_LAYER
                  << " - increase MAX_EXPERTS_PER_LAYER in slot.h");
        return false;
    }

    // Carve per-expert-group sub-pools. Hard floor per group: enough slots to
    // hold one full layer's expert set (per_layer x expert_size). A single
    // decode may pin any subset of one layer, and eviction cannot reclaim slots
    // pinned by the very layer being computed - a group smaller than one full
    // layer deadlocks (NO_VICTIM requeue storm) once a layer's active set
    // exceeds the group. The floor is per group, not per pool: it is met by
    // the RAM sub-pool OR by any device region of the group (a group with no
    // RAM slots at all has no LLC - its device experts are dropped, never
    // demoted, when evicted; see alloc_or_evict). Spare budget (pool - sum of
    // RAM floors) is split by byte fraction so multi-layer groups keep
    // eviction head-room. If no side can meet a group's floor, fail fast at
    // init instead of deadlocking at runtime.
    uint64_t total_bytes = 0;
    for (const auto& g : topo.groups) total_bytes += g.total_bytes;
    if (total_bytes == 0) {
        LOG_ERROR("expert_scheduler: no expert groups in topology");
        return false;
    }

    // Realized device slots per group (mirror the region-append skip rules
    // below: null base, out-of-range group, or zero slots count as absent).
    // Reserve decode tail scratch slots only when a RAM pool exists (pool_bytes > 0)
    // and only on the primary (first valid) device region for each (pool, group).
    for (const auto& reg : vregions) {
        if (reg.base == nullptr || reg.group >= topo.groups.size() || reg.n_slots == 0) continue;
        if (!reg.dev_name.empty()) {
            register_pool_device_name(reg.pool, reg.dev_name);
        }
    }
    std::vector<uint32_t> reg_scratch(vregions.size(), 0);
    if (pool_bytes > 0) {
        hw_profile_store::instance().load_once();
        std::vector<uint64_t> seen_primary;
        seen_primary.reserve(vregions.size());
        for (size_t i = 0; i < vregions.size(); ++i) {
            const auto& reg = vregions[i];
            if (reg.base == nullptr || reg.group >= topo.groups.size() || reg.n_slots == 0) continue;
            const uint64_t pg_key = (static_cast<uint64_t>(reg.pool) << 32) | static_cast<uint64_t>(reg.group);
            if (std::find(seen_primary.begin(), seen_primary.end(), pg_key) != seen_primary.end()) continue;
            seen_primary.push_back(pg_key);
            const uint32_t g_per_layer = topo.group_n_expert(reg.group);
            const uint32_t g_total_experts = static_cast<uint32_t>(topo.groups[reg.group].layers.size()) * g_per_layer;
            if (reg.n_slots >= g_total_experts) continue; // group already fits 100% resident in VRAM
            const double exp_mb = static_cast<double>(topo.groups[reg.group].expert_size) / (1024.0 * 1024.0);
            if (!reg.dev_name.empty() &&
                !hw_profile_store::instance().should_reserve_decode_scratch_slots(reg.dev_name, exp_mb)) {
                continue;
            }
            uint32_t sc = compute_scratch_slots(reg.n_slots, topo.groups[reg.group].expert_size);
            if (sc >= reg.n_slots) sc = 0;
            reg_scratch[i] = sc;
        }
    }

    std::vector<uint32_t> dev_slots(topo.groups.size(), 0);
    std::vector<uint32_t> need_ram_slots(topo.groups.size(), 0);
    std::vector<size_t> ram_floor(topo.groups.size(), 0);
    size_t sum_ram_floor = 0;
    auto compute_floors = [&]() {
        dev_slots.assign(topo.groups.size(), 0);
        for (size_t i = 0; i < vregions.size(); ++i) {
            const auto& reg = vregions[i];
            if (reg.base == nullptr || reg.group >= topo.groups.size() || reg.n_slots == 0) continue;
            dev_slots[reg.group] += (reg.n_slots - reg_scratch[i]);
        }
        sum_ram_floor = 0;
        for (size_t i = 0; i < topo.groups.size(); ++i) {
            // Total-pool 1-layer floor: sum of slots across ALL pools (device +
            // RAM) for group i must hold at least one full expert layer.
            const uint32_t g_per_layer = topo.group_n_expert(static_cast<uint32_t>(i));
            need_ram_slots[i] = (dev_slots[i] >= g_per_layer) ? 0 : (g_per_layer - dev_slots[i]);
            ram_floor[i] = static_cast<size_t>(need_ram_slots[i]) * topo.groups[i].expert_size;
            sum_ram_floor += ram_floor[i];
        }
    };
    compute_floors();
    if (sum_ram_floor > pool_bytes) {
        std::fill(reg_scratch.begin(), reg_scratch.end(), 0u);
        compute_floors();
    }
    if (sum_ram_floor > pool_bytes) {
        LOG_ERROR("expert_scheduler: pool " << (pool_bytes / (1024 * 1024)) << " MB too small: needs at least "
                  << (sum_ram_floor / (1024 * 1024)) << " MB in RAM so total (device + RAM) slots hold one full expert layer per group (up to "
                  << topo.n_expert << " experts/layer). Increase --expert-pools.");
        return false;
    }
    const size_t spare = pool_bytes - sum_ram_floor;

    num_slots_ = 0;
    const size_t n_groups = topo.groups.size();
    // Fill SoA column geometry for a region given its topo group columns and
    // slot count: column-major layout - col c occupies n_slots*stride_c bytes.
    auto fill_cols = [&](subpool_t& sp, uint32_t group, uint32_t ns) {
        sp.cols.clear();
        const auto& gcols = topo.groups[group].columns;
        size_t off = 0;
        for (size_t c = 0; c < gcols.size(); ++c) {
            column_t col;
            col.index = static_cast<uint32_t>(c);
            col.tag = gcols[c].tag;
            col.stride = gcols[c].per_expert;
            col.off = off;
            sp.cols.push_back(col);
            off += static_cast<size_t>(ns) * col.stride;
        }
    };
    for (size_t i = 0; i < n_groups; ++i) {
        const auto& g = topo.groups[i];
        // RAM floor (only what device pools do not cover) + byte-fraction
        // share of the spare (double to avoid 64-bit overflow)
        size_t budget = ram_floor[i] + static_cast<size_t>(
            static_cast<double>(spare) * (static_cast<double>(g.total_bytes) / static_cast<double>(total_bytes)));
        uint32_t ns = static_cast<uint32_t>(budget / g.expert_size);
        const uint32_t g_experts_total = static_cast<uint32_t>(g.layers.size()) * topo.group_n_expert(static_cast<uint32_t>(i));
        // Meet the group's remaining 1-layer need; may be 0 or single-digit
        // when device pools already cover (or nearly cover) one full layer.
        if (ns < need_ram_slots[i]) ns = need_ram_slots[i];
        if (ns > g_experts_total) ns = g_experts_total; // never more than the group's real experts
        subpool_t sp;
        sp.pool = 0;
        sp.group = static_cast<uint32_t>(i);
        sp.slot_begin = num_slots_;
        sp.n_slots = ns;
        sp.active_slots = ns;
        sp.expert_size = g.expert_size;   // = sum of column strides
        fill_cols(sp, static_cast<uint32_t>(i), ns);
        subpools_.push_back(std::move(sp));
        num_slots_ += ns;
    }

    // Device (VRAM) regions: appended slot runs on top of the RAM sub-pools.
    // A region must carry a usable base; a null base is skipped with a
    // warning (the pool still runs on CPU RAM alone). The base is a host
    // pointer when the region is host-mapped, or a device address (CUDA) /
    // the fake base (Vulkan) when it is not (DMA only - see host_mapped).
    uint32_t max_pool = 0;
    for (size_t i = 0; i < vregions.size(); ++i) {
        const auto& reg = vregions[i];
        if (reg.base == nullptr || reg.group >= n_groups || reg.n_slots == 0) {
            LOG_WARN("expert_scheduler: skipping vram region pool=" << reg.pool
                     << " group=" << reg.group << " (base=" << (void*)reg.base
                     << " n_slots=" << reg.n_slots << ")");
            continue;
        }
        const size_t es = topo.groups[reg.group].expert_size;
        const uint32_t sc = reg_scratch[i];
        subpool_t sp;
        sp.pool = reg.pool;
        sp.group = reg.group;
        sp.slot_begin = num_slots_;
        sp.n_slots = reg.n_slots - sc;
        sp.active_slots = sp.n_slots;
        sp.n_scratch = sc;
        sp.expert_size = es;
        sp.base = reg.base;
        sp.host_mapped = reg.host_mapped;
        sp.dev_buf = reg.buf;
        sp.scratch_busy = (sc > 0) ? std::make_unique<std::atomic<bool>>(false) : nullptr;
        fill_cols(sp, reg.group, sp.n_slots + sp.n_scratch);
        subpools_.push_back(std::move(sp));
        num_slots_ += (reg.n_slots - sc);
        if (reg.pool > max_pool) max_pool = reg.pool;
    }
    n_pools_ = max_pool + 1;

    // RAM commit = the sum of the CPU-RAM regions only (device regions live in
    // their own host-mapped buffers, not in the RAM pool allocation).
    size_t total_commit = 0;
    for (const auto& sp : subpools_) {
        if (sp.pool == 0) total_commit += static_cast<size_t>(sp.n_slots) * sp.expert_size;
    }
    pool_bytes_ = total_commit;

    // A pool with no RAM slots at all (pure device config) commits nothing:
    // alloc_aligned(0) returns nullptr by design, so skip the allocation
    // instead of failing init. RAM sub-pool bases stay nullptr; they are
    // never dereferenced (their slot ranges are empty).
    if (total_commit > 0) {
        pool_base_ = static_cast<uint8_t*>(async_dio_engine::alloc_aligned(pool_bytes_));
        if (!pool_base_) {
            LOG_ERROR("expert_scheduler: pool alloc failed for " << (pool_bytes_ / (1024 * 1024)) << " MB");
            return false;
        }
    } else {
        pool_base_ = nullptr;
    }
    uint8_t* b = pool_base_;
    for (auto& sp : subpools_) {
        if (sp.pool != 0) continue;   // device bases come from the caller's buffers
        sp.base = b;
        b += static_cast<size_t>(sp.n_slots) * sp.expert_size;
    }

    slots_ = std::make_unique<slot_meta[]>(num_slots_);
    dir_owned_ = std::make_unique<expert_directory>(topo.n_layer, topo.n_expert, n_pools_, num_slots_);
    dir_ = dir_owned_.get();

    // Initial hit rate prior = pool bytes / total expert bytes (recency-vs-freq
    // blend prior before real traffic; alpha = clamp(1 - hit_rate_ema, 0.1, 0.9)).
    hit_rate_ema_ = total_bytes > 0 ? (static_cast<double>(pool_bytes_) / static_cast<double>(total_bytes)) : 0.5;
    if (hit_rate_ema_ > 0.95) hit_rate_ema_ = 0.95;
    alpha_.store(1.0 - hit_rate_ema_, std::memory_order_relaxed);

    // Async-load ringbuffer pool (one per model). staging size = max per-expert
    // read-plan staging over all groups (non-4K columns need a staging window;
    // 4K-direct columns stage nothing). Element stride is 4K-aligned.
    load_staging_size_ = 0;
    for (const auto& g : topo.groups) {
        size_t gmax = 0;
        for (uint32_t l : g.layers) {
            for (uint32_t e = 0; e < topo.n_expert; ++e) {
                size_t sz = topo.get_expert(l, e).read_plan.total_staging_size;
                if (sz > gmax) gmax = sz;
            }
        }
        if (gmax > load_staging_size_) load_staging_size_ = gmax;
    }
    // Concurrency = one layer's worst-case expert touch set (n_expert) scaled by
    // device sub-pool count.
    const uint32_t dev_factor    = 1; // CPU-only today; GPU sub-pools multiply later
    const uint32_t layout_factor = load_staging_size_ ? 1u : 2u;
    max_in_flight_ = std::max<uint32_t>(16u, topo.n_expert * dev_factor * layout_factor);
    const size_t header_sz = align_ceil(sizeof(async_load_t), DIO_SECTOR_SIZE);
    load_stride_ = header_sz + align_ceil(load_staging_size_, DIO_SECTOR_SIZE);
    load_pool_ = static_cast<uint8_t*>(async_dio_engine::alloc_aligned(load_stride_ * max_in_flight_));
    if (!load_pool_) {
        LOG_ERROR("expert_scheduler: async load pool alloc failed");
        return false;
    }
    load_free_.resize(max_in_flight_);
    for (uint32_t i = 0; i < max_in_flight_; ++i) load_free_[i] = i;
    load_in_use_.assign(max_in_flight_, 0);
    telemetry_.init(4096, topo.n_expert);
    drain_exp_buf_.assign(topo.n_expert, 0);
    drain_cnt_buf_.assign(topo.n_expert, 0);
    prev_layer_exp_buf_.assign(topo.n_expert, 0);
    prefetched_slot_.assign(num_slots_, 0);
    prefetch_max_budget_ = std::max<uint32_t>(1u, topo.n_expert_used ? topo.n_expert_used : 4u);
    prefetch_budget_.store(std::max<uint32_t>(1u, prefetch_max_budget_ / 2u), std::memory_order_relaxed);
    prefetch_win_hits_ = 0;
    prefetch_win_wasted_ = 0;
    ssd_pf_max_cap_ = std::min<uint32_t>(48u, std::max<uint32_t>(8u, max_in_flight_ / 2u));
    ssd_pf_cap_.store(std::min<uint32_t>(8u, ssd_pf_max_cap_), std::memory_order_relaxed);
    ssd_pf_horizon_.store(1u, std::memory_order_relaxed);
    moves_in_flight_.store(0, std::memory_order_relaxed);
    if (const char* no_pf = std::getenv("STREAM_MOE_NO_PREFETCH"); no_pf && *no_pf == '1') {
        prefetch_enabled_.store(false, std::memory_order_relaxed);
    }
    prof_interval_ns_ = 0;
    prof_start_tsc_ = 0;
    prof_last_tsc_ = 0;
    prof_last_lookups_ = 0;
    prof_last_hits_ = 0;
    prof_last_misses_ = 0;
    prof_last_pf_iss_ = 0;
    if (const char* prof_env = std::getenv("STREAM_MOE_SCHED_PROFILE"); prof_env && prof_env[0] != '\0') {
        char* endp = nullptr;
        const long long ms = std::strtoll(prof_env, &endp, 10);
        if (endp != prof_env && ms > 0) {
            const uint64_t eff_ms = (ms == 1) ? 1000ULL : static_cast<uint64_t>(std::max<long long>(100, ms));
            prof_interval_ns_ = eff_ms * 1'000'000ULL;
        }
    }
    prev_layer_valid_ = false;
    has_token_batch_seq_ = false;
    const std::string stats_path = expert_stats_tracker::resolve_stats_path(
        topo.shard_paths.empty() ? std::string() : topo.shard_paths[0],
        topo.n_layer, topo.n_expert);
    stats_.init(stats_path, topo.n_layer, topo.n_expert, 8192);

    // Preallocate single-expert host bounce buffer for cross-device moves
    // (e.g. CUDA0 -> Vulkan0) when more than one pool exists.
    if (n_pools_ > 1) {
        size_t max_es = 0;
        for (const auto& g : topo.groups) {
            if (g.expert_size > max_es) max_es = g.expert_size;
        }
        if (max_es > 0) {
            move_bounce_size_ = align_ceil(max_es, DIO_SECTOR_SIZE);
            move_bounce_ = static_cast<uint8_t*>(async_dio_engine::alloc_aligned(move_bounce_size_));
            if (!move_bounce_) {
                LOG_ERROR("expert_scheduler: cross-device bounce buffer alloc failed");
                return false;
            }
        }
    }

    // Build ordered N-tier cache hierarchy per group: device pools in
    // user-declared order (1..n_pools_-1), followed by RAM (pool 0) when it
    // has slots. Last tier in each group is that group's LLC.
    group_tiers_.assign(n_groups, {});
    for (size_t gi = 0; gi < n_groups; ++gi) {
        for (uint32_t p = 1; p < n_pools_; ++p) {
            for (const auto& sp : subpools_) {
                if (sp.pool == p && sp.group == gi && sp.n_slots > 0) {
                    group_tiers_[gi].push_back(p);
                    break;
                }
            }
        }
        const subpool_t* rsp = ram_subpool(static_cast<uint32_t>(gi));
        if (rsp && rsp->n_slots > 0) {
            group_tiers_[gi].push_back(0);
        }
    }

    LOG_INFO("Expert pool: " << num_slots_ << " slots across " << n_groups
             << " expert groups (RAM " << (pool_bytes_ / (1024 * 1024))
             << " MB committed; " << (subpools_.size() - n_groups) << " device region(s))");
    for (const auto& sp : subpools_) {
        LOG_INFO("  subpool: pool=" << sp.pool << " group=" << sp.group
                 << " slots [" << sp.slot_begin << ", " << (sp.slot_begin + sp.n_slots)
                 << ")" << (sp.n_scratch > 0 ? (" +" + std::to_string(sp.n_scratch) + " scratch") : "")
                 << " x " << (sp.expert_size / 1024) << "KB @ " << (void*) sp.base);
    }
    for (size_t gi = 0; gi < n_groups; ++gi) {
        std::string tdesc;
        for (size_t ti = 0; ti < group_tiers_[gi].size(); ++ti) {
            if (ti) tdesc += " -> ";
            tdesc += "pool " + std::to_string(group_tiers_[gi][ti]);
        }
        LOG_INFO("  group " << gi << " tiers: [" << tdesc << "] (LLC="
                 << (group_tiers_[gi].empty() ? "none" : ("pool " + std::to_string(group_tiers_[gi].back()))) << ")");
    }
    if (const char* dump_path = std::getenv("STREAM_MOE_DUMP_IDS"); dump_path && dump_path[0] != '\0') {
        ids_dump_fp_ = std::fopen(dump_path, "wb");
        if (ids_dump_fp_) {
            struct {
                char     magic[4];
                uint32_t version;
                uint32_t n_layer;
                uint32_t n_expert;
            } fh = { {'S', 'M', 'I', 'D'}, 1u, topo.n_layer, topo.n_expert };
            std::fwrite(&fh, sizeof(fh), 1, ids_dump_fp_);
            std::fflush(ids_dump_fp_);
            LOG_INFO("Expert routing IDs trace dumping enabled -> " << dump_path
                     << " (n_layer=" << topo.n_layer << ", n_expert=" << topo.n_expert << ")");
        } else {
            LOG_ERROR("Failed to open STREAM_MOE_DUMP_IDS path: " << dump_path);
        }
    }
    return true;
}

uint32_t expert_scheduler::next_tier_pool(uint32_t group, uint32_t pool) const {
    if (group >= group_tiers_.size()) return UINT32_MAX;
    const auto& tiers = group_tiers_[group];
    for (size_t i = 0; i + 1 < tiers.size(); ++i) {
        if (tiers[i] == pool) return tiers[i + 1];
    }
    return UINT32_MAX;
}

uint32_t expert_scheduler::group_of(uint32_t layer) const {
    if (!topo_ || layer >= topo_->n_layer) return static_cast<uint32_t>(-1);
    for (size_t i = 0; i < topo_->groups.size(); ++i) {
        for (uint32_t l : topo_->groups[i].layers) {
            if (l == layer) return static_cast<uint32_t>(i);
        }
    }
    return static_cast<uint32_t>(-1);
}

const expert_scheduler::subpool_t* expert_scheduler::ram_subpool(uint32_t group) const {
    for (const auto& sp : subpools_) {
        if (sp.pool == 0 && sp.group == group) return &sp;
    }
    return nullptr;
}

// ---- async move pipeline (M4) ---------------------------------------------

bool expert_scheduler::submit_move(uint32_t layer, uint32_t expert,
                                   uint32_t src_pool, uint32_t src_slot,
                                   uint32_t dst_pool, uint32_t dst_slot,
                                   bool keep_src, bool high_priority) {
    const subpool_t* ssp = subpool_of_slot(static_cast<int32_t>(src_slot));
    const subpool_t* dsp = subpool_of_slot(static_cast<int32_t>(dst_slot));
    if (!ssp || !dsp) return false;
    // both pools must belong to the same group (same column set / strides)
    if (ssp->group != dsp->group || ssp->cols.size() != dsp->cols.size()) return false;

    // NINE replica retention: pin src_slot so it cannot be evicted mid-copy
    // while remaining READY for concurrent read-only compute pins.
    if (keep_src && slots_[src_slot].try_pin() < 0) return false;

    move_task_t t;
    t.layer = layer; t.expert = expert;
    t.src_pool = src_pool; t.src_slot = src_slot;
    t.dst_pool = dst_pool; t.dst_slot = dst_slot;
    t.keep_src = keep_src;
    t.owner = this;
    t.req_tsc = tsc_now();
    for (size_t c = 0; c < ssp->cols.size(); ++c) {
        const column_t& sc = ssp->cols[c];
        const column_t& dc = dsp->cols[c];
        if (sc.stride != dc.stride) { if (keep_src) slots_[src_slot].unpin(); return false; }
        move_task_t::copy_t cp;
        cp.src = col_slice_ptr(*ssp, sc, static_cast<int32_t>(src_slot));
        cp.dst = col_slice_ptr(*dsp, dc, static_cast<int32_t>(dst_slot));
        cp.bytes = sc.stride;
        if (!cp.src || !cp.dst) { if (keep_src) slots_[src_slot].unpin(); return false; }
        // v2r: DMA the device source instead of reading the slow rebar host map.
        if (ssp->pool != 0 && ssp->dev_buf) {
            cp.dev_buf = ssp->dev_buf;
            cp.dev_off = static_cast<size_t>(cp.src - ssp->base);
        }
        // r2v: DMA into the device destination instead of memcpying to a
        // device address on the host (which would crash). The offset is the
        // same pointer arithmetic on device addresses (numerically correct).
        if (dsp->pool != 0 && dsp->dev_buf) {
            cp.dst_dev_buf = dsp->dev_buf;
            cp.dst_dev_off = static_cast<size_t>(cp.dst - dsp->base);
        }
        t.cols.push_back(cp);
    }
#ifdef STREAM_MOE_TENSOR_DUMP
    if (std::getenv("STREAM_MOE_TMP_CHAIN_DEBUG"))
        std::fprintf(stderr, "[move] L%u E%u pool %u->%u bytes=%zu\n", layer, expert, src_pool, dst_pool,
                     (size_t) ssp->cols.size() * (ssp->cols.empty() ? 0 : ssp->cols[0].stride));
#endif
    if (src_pool == 0 && dst_pool != 0) n_moves_r2v_.fetch_add(1, std::memory_order_relaxed);
    else if (src_pool != 0 && dst_pool == 0) {
        n_moves_v2r_.fetch_add(1, std::memory_order_relaxed);
        d2h_moves_in_flight_.fetch_add(1, std::memory_order_relaxed);
    }
    moves_in_flight_.fetch_add(1, std::memory_order_relaxed);
    t.high_priority = high_priority;
    t.regime = last_regime_.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(move_mtx_);
        if (high_priority) {
            move_submit_hi_.push_back(std::move(t));
        } else {
            move_submit_.push_back(std::move(t));
        }
    }
    move_cv_.notify_one();
    return true;
}

void expert_scheduler::move_worker_main() {
    struct pending_tok_t {
        pool_dma_wait_fn wait = nullptr;
        pool_dma_poll_fn poll = nullptr;
        pool_dma_token_t tok  = nullptr;
    };
    struct inflight_move_t {
        move_task_t task;
        std::vector<pending_tok_t> toks;
        bool failed = false;
    };

    // Up to 4 experts concurrently in flight (~48 MB <= 64 MB pinned bounce ring),
    // overlapping expert N+1 host memcpy into bounce ring with expert N PCIe DMA.
    std::vector<inflight_move_t> inflight;
    inflight.reserve(16);

    auto finish_task = [&](move_task_t&& t, bool failed) {
        if (failed) {
            LOG_ERROR("expert_scheduler: move L" << t.layer << " E" << t.expert
                      << " pool " << t.src_pool << "->" << t.dst_pool
                      << " completed with DMA errors (content may be stale)");
        }
        t.failed = failed;
        t.done_tsc = tsc_now();
        {
            std::lock_guard<std::mutex> lk(move_mtx_);
            move_done_.push_back(std::move(t));
        }
        global_expert_scheduler::instance().notify_work();
    };

    auto poll_inflight = [&]() -> bool {
        bool any = false;
        size_t i = 0;
        while (i < inflight.size()) {
            auto& im = inflight[i];
            bool all_ready = true;
            for (const auto& pt : im.toks) {
                if (pt.poll && !pt.poll(pt.tok)) {
                    all_ready = false;
                    break;
                }
            }
            if (all_ready) {
                for (const auto& pt : im.toks) {
                    if (pt.wait && !pt.wait(pt.tok)) im.failed = true;
                }
                finish_task(std::move(im.task), im.failed);
                inflight.erase(inflight.begin() + static_cast<ptrdiff_t>(i));
                any = true;
            } else {
                ++i;
            }
        }
        return any;
    };

    auto wait_oldest_inflight = [&]() {
        if (inflight.empty()) return;
        inflight_move_t im = std::move(inflight.front());
        inflight.erase(inflight.begin());
        for (const auto& pt : im.toks) {
            if (pt.wait && !pt.wait(pt.tok)) im.failed = true;
        }
        finish_task(std::move(im.task), im.failed);
    };

    for (;;) {
        poll_inflight();

        const size_t max_async_inflight = static_cast<size_t>(
            compute_move_pipeline_cap(last_regime_.load(std::memory_order_relaxed)));
        const size_t d2h_inflight_cap = std::max<size_t>(1u, max_async_inflight / 3u);
        size_t inflight_d2h = 0;
        for (const auto& im : inflight) {
            if (im.task.src_pool != 0 && im.task.dst_pool == 0) ++inflight_d2h;
        }

        move_task_t t;
        bool has_task = false;
        bool should_stop = false;
        {
            std::unique_lock<std::mutex> lk(move_mtx_);
            if (inflight.empty()) {
                move_cv_.wait(lk, [&] {
                    return move_stop_.load(std::memory_order_relaxed) ||
                           !move_submit_hi_.empty() || !move_submit_.empty();
                });
            }
            if (inflight.size() < max_async_inflight) {
                if (!move_submit_hi_.empty()) {
                    t = std::move(move_submit_hi_.front());
                    move_submit_hi_.pop_front();
                    has_task = true;
                } else if (!move_submit_.empty()) {
                    // Enforce D2H quota on low-priority queue so background clean-copy
                    // D2H never head-of-line blocks H2D promotions.
                    for (auto it = move_submit_.begin(); it != move_submit_.end(); ++it) {
                        const bool is_d2h = (it->src_pool != 0 && it->dst_pool == 0);
                        if (is_d2h && inflight_d2h >= d2h_inflight_cap) continue;
                        t = std::move(*it);
                        move_submit_.erase(it);
                        has_task = true;
                        break;
                    }
                }
            }
            if (!has_task && move_stop_.load(std::memory_order_relaxed) &&
                move_submit_hi_.empty() && move_submit_.empty()) {
                should_stop = true;
            }
        }

        if (!has_task) {
            if (!inflight.empty()) {
                wait_oldest_inflight();
                continue;
            }
            if (should_stop) break;
            continue;
        }

        t.exec_start_tsc = tsc_now();
        const pool_dma_read_fn dma_read =
            (t.src_pool > 0 && t.src_pool <= MAX_DEVICE_POOLS) ? pool_dma_read_[t.src_pool - 1] : nullptr;
        const pool_dma_write_fn dma_write =
            (t.dst_pool > 0 && t.dst_pool <= MAX_DEVICE_POOLS) ? pool_dma_write_[t.dst_pool - 1] : nullptr;
        const pool_dma_wait_fn dma_wait_src =
            (t.src_pool > 0 && t.src_pool <= MAX_DEVICE_POOLS) ? pool_dma_wait_[t.src_pool - 1] : nullptr;
        const pool_dma_wait_fn dma_wait_dst =
            (t.dst_pool > 0 && t.dst_pool <= MAX_DEVICE_POOLS) ? pool_dma_wait_[t.dst_pool - 1] : nullptr;
        const pool_dma_poll_fn dma_poll_src =
            (t.src_pool > 0 && t.src_pool <= MAX_DEVICE_POOLS) ? pool_dma_poll_[t.src_pool - 1] : nullptr;
        const pool_dma_poll_fn dma_poll_dst =
            (t.dst_pool > 0 && t.dst_pool <= MAX_DEVICE_POOLS) ? pool_dma_poll_[t.dst_pool - 1] : nullptr;

        bool move_failed = false;
        if (t.src_pool != 0 && t.dst_pool != 0 && dma_read && dma_write) {
            // Cross-device two-hop move uses shared move_bounce_; run synchronously.
            size_t total_col_bytes = 0;
            for (const auto& cp : t.cols) total_col_bytes += cp.bytes;
            if (!move_bounce_ || total_col_bytes > move_bounce_size_) {
                LOG_ERROR("expert_scheduler: cross-device move L" << t.layer << " E" << t.expert
                          << " exceeds bounce buffer (" << total_col_bytes << " vs " << move_bounce_size_ << ")");
                move_failed = true;
            } else {
                std::vector<size_t> col_boff(t.cols.size(), 0);
                size_t boff = 0;
                for (size_t ci = 0; ci < t.cols.size(); ++ci) {
                    col_boff[ci] = boff;
                    boff += t.cols[ci].bytes;
                }
                std::vector<pending_tok_t> p1;
                for (size_t ci = 0; ci < t.cols.size(); ++ci) {
                    const auto& cp = t.cols[ci];
                    pool_dma_token_t tok = dma_read(cp.dev_buf, cp.dev_off, move_bounce_ + col_boff[ci], cp.bytes);
                    if (tok) p1.push_back({dma_wait_src, dma_poll_src, tok});
                }
                for (const auto& pt : p1) {
                    if (pt.wait && !pt.wait(pt.tok)) move_failed = true;
                }
                if (!move_failed) {
                    std::vector<pending_tok_t> p2;
                    for (size_t ci = 0; ci < t.cols.size(); ++ci) {
                        const auto& cp = t.cols[ci];
                        pool_dma_token_t tok = dma_write(cp.dst_dev_buf, cp.dst_dev_off, move_bounce_ + col_boff[ci], cp.bytes);
                        if (tok) p2.push_back({dma_wait_dst, dma_poll_dst, tok});
                    }
                    for (const auto& pt : p2) {
                        if (pt.wait && !pt.wait(pt.tok)) move_failed = true;
                    }
                }
            }
            finish_task(std::move(t), move_failed);
            continue;
        }

        // Single-hop move (RAM <-> VRAM or RAM <-> RAM): enqueue async DMA for all columns.
        std::vector<pending_tok_t> toks;
        bool can_async_poll = true;
        for (const auto& cp : t.cols) {
            if (cp.dev_buf && dma_read) {
                pool_dma_token_t tok = dma_read(cp.dev_buf, cp.dev_off, cp.dst, cp.bytes);
                if (tok) {
                    toks.push_back({dma_wait_src, dma_poll_src, tok});
                    if (!dma_poll_src) can_async_poll = false;
                }
            } else if (cp.dst_dev_buf && dma_write) {
                pool_dma_token_t tok = dma_write(cp.dst_dev_buf, cp.dst_dev_off, cp.src, cp.bytes);
                if (tok) {
                    toks.push_back({dma_wait_dst, dma_poll_dst, tok});
                    if (!dma_poll_dst) can_async_poll = false;
                }
            } else if (cp.dev_buf || cp.dst_dev_buf) {
                LOG_ERROR("expert_scheduler: move L" << t.layer << " E" << t.expert
                          << " has a device column with no DMA callback (pool "
                          << t.src_pool << "->" << t.dst_pool << ") - column skipped");
                move_failed = true;
            } else {
                std::memcpy(cp.dst, cp.src, cp.bytes);
            }
        }

        if (toks.empty()) {
            finish_task(std::move(t), move_failed);
        } else if (can_async_poll) {
            inflight.push_back({std::move(t), std::move(toks), move_failed});
        } else {
            for (const auto& pt : toks) {
                if (pt.wait && !pt.wait(pt.tok)) move_failed = true;
            }
            finish_task(std::move(t), move_failed);
        }
    }
    while (!inflight.empty()) {
        wait_oldest_inflight();
    }
}

void expert_scheduler::drain_moves() {
    // Control-plane tail for finished moves (global scheduler thread).
    for (;;) {
        move_task_t t;
        {
            std::lock_guard<std::mutex> lk(move_mtx_);
            if (move_done_.empty()) return;
            t = std::move(move_done_.front());
            move_done_.pop_front();
        }
        moves_in_flight_.fetch_sub(1, std::memory_order_relaxed);
        if (t.src_pool != 0 && t.dst_pool == 0) {
            d2h_moves_in_flight_.fetch_sub(1, std::memory_order_relaxed);
        }
        if (t.failed) {
            // A column could not be copied (no DMA path / DMA error): the dst
            // slot holds stale or missing content, so it must NOT become
            // READY. Fail it like a failed DIO load (dir ABSENT so a later
            // retry can reload from disk) and fail the active request if this
            // move was its B item.
            slots_[t.dst_slot].mark_failed();
            if (t.dst_slot < prefetched_slot_.size()) prefetched_slot_[t.dst_slot] = 0;
            dir_->transition(t.layer, t.expert, t.dst_pool, EXPERT_ABSENT, SLOT_UNASSIGNED);
            LOG_ERROR("expert_scheduler: move L" << t.layer << " E" << t.expert
                      << " pool " << t.src_pool << " -> " << t.dst_pool << " failed");
            if (active_present_ && t.layer == active_layer_ &&
                bit_test(active_still_need_, t.expert)) {
                active_fail("async move failed");
            }
        } else {
            const uint64_t t_start = (t.exec_start_tsc > 0) ? t.exec_start_tsc : t.req_tsc;
            if ((t.src_pool > 0 || t.dst_pool > 0) && t.done_tsc > t_start) {
                const double m_ns = static_cast<double>(tsc_delta_ns(t.done_tsc - t_start));
                const double prev_dma = dma_lat_ema_ns_.load(std::memory_order_relaxed);
                dma_lat_ema_ns_.store(prev_dma == 0.0 ? m_ns : (prev_dma * 0.85 + m_ns * 0.15),
                                      std::memory_order_relaxed);
                if (t.dst_pool != 0) {
                    const uint32_t mg = group_of(t.layer);
                    const double exp_mb = (mg != static_cast<uint32_t>(-1)) ? group_expert_mb(mg) : 12.0;
                    hw_profile_store::instance().record_dma_h2d(pool_device_name(t.dst_pool), m_ns, exp_mb);
                }
            }
            if (policy_cfg_.bbr_promo_cc && t.dst_pool != 0 && t.req_tsc > 0 && t.done_tsc > t.req_tsc) {
                const uint8_t r = (t.regime != 0u) ? 1u : 0u;
                auto& st = bbr_state_[r];
                const double rtt_ns = static_cast<double>(tsc_delta_ns(t.done_tsc - t.req_tsc));
                st.rtt_ema_ns = (st.rtt_ema_ns == 0.0) ? rtt_ns : (st.rtt_ema_ns * 0.85 + rtt_ns * 0.15);
                if (st.rtt_base_ns == 0.0 || rtt_ns < st.rtt_base_ns) {
                    st.rtt_base_ns = (st.rtt_base_ns == 0.0) ? rtt_ns : (st.rtt_base_ns * 0.8 + rtt_ns * 0.2);
                } else if (moves_in_flight_.load(std::memory_order_relaxed) <= 1) {
                    st.rtt_base_ns = st.rtt_base_ns * 0.95 + rtt_ns * 0.05;
                } else {
                    st.rtt_base_ns = std::min(st.rtt_ema_ns, st.rtt_base_ns * 1.001);
                }
                if (++st.knee_samples >= 16u && st.rtt_base_ns > 0.0) {
                    st.knee_samples = 0;
                    const double ratio = st.rtt_ema_ns / st.rtt_base_ns;
                    const uint64_t cur_stalls = n_pin_stalls_.load(std::memory_order_relaxed);
                    const bool had_stall = (cur_stalls > st.last_pin_stalls);
                    st.last_pin_stalls = cur_stalls;
                    if (r == 0u) {
                        // Decode regime: low-latency protection
                        if (ratio > 1.80 || (ratio > 1.50 && had_stall)) {
                            if (st.max_if > 1u) --st.max_if;
                            st.admit_margin = std::min(4.0, st.admit_margin * 1.25);
                            st.window_alpha = std::max(0.25, st.window_alpha - 0.05);
                        } else if (ratio < 1.30) {
                            if (st.max_if < policy_cfg_.promo_max_if) ++st.max_if;
                            st.admit_margin = std::max(policy_cfg_.promo_admit_margin, st.admit_margin * 0.92);
                            st.window_alpha = std::min(0.50, st.window_alpha + 0.03);
                        }
                    } else {
                        // Prefill regime: BDP-scaled concurrency + real-stall-driven backoff.
                        // Mild queuing fully hidden inside T_layer_prior does not choke H2D.
                        const uint32_t prefill_if_ceil = compute_move_pipeline_cap(1u);
                        if ((ratio > 1.50 && had_stall) || ratio > 2.50) {
                            if (st.max_if > 4u) --st.max_if;
                            st.admit_margin = std::min(2.5, st.admit_margin * 1.15);
                            st.window_alpha = std::max(0.35, st.window_alpha - 0.06);
                        } else if (ratio < 1.35 || (!had_stall && ratio < 1.80)) {
                            if (st.max_if < prefill_if_ceil) ++st.max_if;
                            st.admit_margin = std::max(1.05, st.admit_margin * 0.92);
                            st.window_alpha = std::min(0.80, st.window_alpha + 0.04);
                        }
                    }
                }
            }
            // dst slot: IO_INFLIGHT (reserved at submit) -> READY; dir entry lands.
            slots_[t.dst_slot].mark_ready();
            dir_->transition(t.layer, t.expert, t.dst_pool, EXPERT_READY, t.dst_slot);
            // If this move's target was an active B item (r2v placement for a request
            // in flight), account it exactly like a DIO settle; otherwise no-op.
            active_settle(t.layer, t.expert, t.dst_slot);
        }
        // NINE replica retention: if keep_src is set (RAM->VRAM promotion /
        // prefetch), only release our in-flight pin so the source replica stays
        // READY in its lower tier; otherwise release the evicted source slot.
        if (t.keep_src) {
            slots_[t.src_slot].unpin();
        } else {
            slots_[t.src_slot].release_to_empty();
        }
        SCHED_DIAG("expert_scheduler: moved L" << t.layer << " E" << t.expert
                  << " pool " << t.src_pool << " slot " << t.src_slot
                  << " -> pool " << t.dst_pool << " slot " << t.dst_slot);
    }
}

void expert_scheduler::start() {
    if (running_.exchange(true)) return;
    // launch the move worker once (idle until submit_move is called)
    if (!move_thread_.joinable()) {
        move_stop_.store(false, std::memory_order_relaxed);
        move_thread_ = std::thread(&expert_scheduler::move_worker_main, this);
    }
    hw_profile_store::instance().load_once();
    global_expert_scheduler::instance().register_scheduler(this);
}

void expert_scheduler::stop() {
    if (!running_.exchange(false)) return;
    signal_warmup_finished();
    global_expert_scheduler::instance().unregister_scheduler(this);
    // drain any in-flight moves before stopping the worker
    {
        std::unique_lock<std::mutex> lk(move_mtx_);
        while (!move_done_.empty()) {
            move_task_t t = std::move(move_done_.front());
            move_done_.pop_front();
            lk.unlock();
            moves_in_flight_.fetch_sub(1, std::memory_order_relaxed);
            if (t.src_pool != 0 && t.dst_pool == 0) {
                d2h_moves_in_flight_.fetch_sub(1, std::memory_order_relaxed);
            }
            if (!t.failed) {
                slots_[t.dst_slot].mark_ready();
                dir_->transition(t.layer, t.expert, t.dst_pool, EXPERT_READY, t.dst_slot);
            } else {
                slots_[t.dst_slot].mark_failed();
                dir_->transition(t.layer, t.expert, t.dst_pool, EXPERT_ABSENT, SLOT_UNASSIGNED);
            }
            if (t.keep_src) {
                slots_[t.src_slot].unpin();
            } else {
                slots_[t.src_slot].release_to_empty();
            }
            lk.lock();
        }
    }
    move_stop_.store(true, std::memory_order_relaxed);
    move_cv_.notify_all();
    if (move_thread_.joinable()) {
        move_thread_.join();
        move_thread_ = std::thread();   // reset so start() can relaunch
    }
    drain_telemetry();
    maybe_log_profile(true);
    std::fprintf(stderr,
                 "[stream_moe] scheduler summary: lookups=%llu hits=%llu demand_ssd_misses=%llu prefetch_issued=%llu vram_direct_drops=%llu warmup_ram=%u warmup_vram=%u\n",
                 static_cast<unsigned long long>(n_lookups_.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(n_hits_.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(n_misses_.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(n_prefetch_issued_.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(n_vram_direct_drops_.load(std::memory_order_relaxed)),
                 warmup_loaded_, warmup_vram_promoted_);
    stats_.flush();
    hw_profile_store::instance().flush();
}

void expert_scheduler::clear_directory(uint32_t layer, uint32_t expert) {
    uint32_t pool = 0;
    uint32_t s = dir_->scan(layer, expert, &pool);
    if (s != SLOT_UNASSIGNED) {
        dir_->clear(layer, expert, pool);
    }
}

int32_t expert_scheduler::alloc_free_slot_only(uint32_t layer, uint32_t expert, uint32_t pool) {
    const uint32_t gidx = group_of(layer);
    if (gidx == static_cast<uint32_t>(-1)) return -1;
    for (const auto& s : subpools_) {
        if (s.pool != pool || s.group != gidx || s.active_slots == 0) continue;
        const uint32_t lo = s.slot_begin, hi = s.slot_begin + s.active_slots;
        for (uint32_t i = lo; i < hi; ++i) {
            if (slot_word_state(slots_[i].load()) == SLOT_EMPTY) {
                dir_->transition(layer, expert, pool, EXPERT_LOADING, static_cast<uint32_t>(i));
                slots_[i].begin_reload();
                return static_cast<int32_t>(i);
            }
        }
    }
    return -1;
}

bool expert_scheduler::pool_has_free_slot(uint32_t gidx, uint32_t pool) const {
    for (const auto& sp : subpools_) {
        if (sp.group == gidx && sp.pool == pool) {
            for (uint32_t s = sp.slot_begin; s < sp.slot_begin + sp.active_slots; ++s) {
                if (slot_word_state(slots_[s].load()) == SLOT_EMPTY) return true;
            }
        }
    }
    return false;
}

uint32_t expert_scheduler::pool_slot_count(uint32_t gidx, uint32_t pool) const {
    uint32_t total = 0;
    for (const auto& sp : subpools_) {
        if (sp.group == gidx && sp.pool == pool) total += sp.active_slots;
    }
    return total;
}

double expert_scheduler::group_expert_mb(uint32_t gidx) const {
    for (const auto& sp : subpools_) {
        if (sp.group == gidx && sp.expert_size > 0) {
            return static_cast<double>(sp.expert_size) / (1024.0 * 1024.0);
        }
    }
    return 12.0;
}

void expert_scheduler::register_pool_device_name(uint32_t pool, const std::string& dev_name) {
    if (dev_name.empty()) return;
    std::lock_guard<std::mutex> lk(pool_names_mtx_);
    auto it = pool_dev_names_.find(pool);
    if (it == pool_dev_names_.end() || it->second != dev_name) {
        pool_dev_names_[pool] = dev_name;
    }
}

std::string expert_scheduler::pool_device_name(uint32_t pool) const {
    if (pool == 0) return "CPU";
    std::lock_guard<std::mutex> lk(pool_names_mtx_);
    auto it = pool_dev_names_.find(pool);
    if (it != pool_dev_names_.end() && !it->second.empty()) return it->second;
    return "DEV" + std::to_string(pool);
}

bool expert_scheduler::should_probe_device_compute(uint32_t pool, bool is_compute_regime) {
    if (pool == 0) return false;
    const uint64_t seq = hw_probe_counter_.fetch_add(1, std::memory_order_relaxed);
    const bool cal = hw_profile_store::instance().needs_calibration(pool_device_name(pool), is_compute_regime);
    // Probe 1-in-16 layers during initial calibration (<16 samples), then 1-in-128 for drift tracking.
    const uint64_t stride = cal ? 16ull : 128ull;
    return (seq % stride) == 0ull;
}

void expert_scheduler::record_compute_sample(uint32_t pool, double time_ns,
                                             uint32_t n_experts, double total_tok_hits,
                                             uint32_t layer, bool upper_bound_only) {
    if (time_ns <= 1000.0 || n_experts == 0) return;
    const uint32_t gidx = group_of(layer);
    const double exp_mb = (gidx != static_cast<uint32_t>(-1)) ? group_expert_mb(gidx) : 12.0;
    hw_profile_store::instance().record_compute(
        pool_device_name(pool), time_ns, exp_mb, n_experts, total_tok_hits, upper_bound_only);
}

bool expert_scheduler::should_use_decode_scratch_dma(uint32_t pool, uint32_t layer,
                                                     uint32_t k_miss, double avg_tok_per_miss) const {
    if (k_miss == 0 || pool == 0) return false;
    const uint32_t gidx = group_of(layer);
    const double exp_mb = (gidx != static_cast<uint32_t>(-1)) ? group_expert_mb(gidx) : 12.0;
    const std::string dev = pool_device_name(pool);
    return hw_profile_store::instance().should_use_decode_scratch_dma(dev, exp_mb, k_miss, avg_tok_per_miss);
}

double expert_scheduler::optimal_dev_work_share(uint32_t pool, uint32_t layer,
                                                double avg_tok_per_exp, uint32_t n_active_exp) const {
    if (!topo_ || pool == 0 || n_active_exp == 0) return 0.0;
    const uint32_t gidx = group_of(layer);
    if (gidx == static_cast<uint32_t>(-1)) return 0.0;
    const std::string dev = pool_device_name(pool);
    if (dev.empty()) return 0.0;
    const double exp_mb = group_expert_mb(gidx);
    return hw_profile_store::instance().optimal_dev_work_share(dev, exp_mb, avg_tok_per_exp, n_active_exp);
}

bool expert_scheduler::predict_prefill_scratch_costs_ns(uint32_t pool, uint32_t layer, double tok_hits,
                                                        double& out_dma_ns, double& out_dev_ns, double& out_cpu_ns) const {
    if (!topo_ || pool == 0 || tok_hits <= 0.0) return false;
    const uint32_t gidx = group_of(layer);
    if (gidx == static_cast<uint32_t>(-1)) return false;
    const std::string dev = pool_device_name(pool);
    if (dev.empty()) return false;
    const double exp_mb = group_expert_mb(gidx);
    out_dma_ns = hw_profile_store::instance().predict_dma_ns(dev, exp_mb);
    out_dev_ns = hw_profile_store::instance().predict_expert_ns(dev, exp_mb, tok_hits);
    out_cpu_ns = hw_profile_store::instance().predict_expert_ns("CPU", exp_mb, tok_hits);
    return true;
}

bool expert_scheduler::should_offload_prefill_scratch_expert(uint32_t pool, uint32_t layer,
                                                             double tok_hits) const {
    double t_dma = 0.0, t_dev = 0.0, t_cpu = 0.0;
    if (!predict_prefill_scratch_costs_ns(pool, layer, tok_hits, t_dma, t_dev, t_cpu)) return false;
    return (t_dev < t_cpu) && ((t_dma + t_dev) < t_cpu);
}

bool expert_scheduler::has_replica_in_lower_tier(uint32_t gidx, uint32_t pool,
                                                 uint32_t layer, uint32_t expert) const {
    const uint32_t lower_tier_hint = next_tier_pool(gidx, pool);
    for (uint32_t lp = lower_tier_hint; lp != UINT32_MAX; lp = next_tier_pool(gidx, lp)) {
        const expert_state lst = dir_->state(layer, expert, lp);
        if (lst == EXPERT_READY || lst == EXPERT_LOADING || lst == EXPERT_MOVING_IN) return true;
    }
    return false;
}

bool expert_scheduler::has_replica_in_higher_tier(uint32_t gidx, uint32_t pool,
                                                  uint32_t layer, uint32_t expert) const {
    if (gidx >= group_tiers_.size()) return false;
    for (uint32_t hp : group_tiers_[gidx]) {
        if (hp == pool) break;
        if (dir_->state(layer, expert, hp) == EXPERT_READY) return true;
    }
    return false;
}

double expert_scheduler::eval_slot_evict_value(uint32_t layer, uint32_t expert, uint32_t pool,
                                               uint32_t gidx, uint64_t cur_tok, uint32_t b_eff,
                                               double dist_denom, uint32_t d_mod,
                                               double /*cap_pressure*/, double eff_ram_rep_mult,
                                               double sole_cost) const {
    const bool is_non_llc = (next_tier_pool(gidx, pool) != UINT32_MAX);
    const uint64_t last = dir_->last_used(layer, expert);
    if (is_non_llc) {
        const size_t idx = static_cast<size_t>(layer) * topo_->n_expert + expert;
        const double lfu = (idx < lfu_snap_.size()) ? lfu_snap_[idx] : 0.0;
        const uint64_t recency = (cur_tok > last) ? (cur_tok - last) : 0;
        double base = lfu + 1e-6 / (1.0 + static_cast<double>(recency));
        if (policy_cfg_.vram_use_dmod && d_mod > 1u) {
            const double d_den = std::pow(static_cast<double>(d_mod), policy_cfg_.vram_dmod_pow);
            base /= std::max(1.0, d_den);
        }
        const double rep_mult = has_replica_in_lower_tier(gidx, pool, layer, expert)
            ? (1.08 * policy_cfg_.vram_replica_mult) : 1.08;
        return base * rep_mult;
    }
    if (has_replica_in_higher_tier(gidx, pool, layer, expert)) {
        const size_t idx = static_cast<size_t>(layer) * topo_->n_expert + expert;
        const double lfu = (idx < lfu_snap_.size()) ? lfu_snap_[idx] : 0.0;
        if (policy_cfg_.ram_replica_inv_lfu) {
            return eff_ram_rep_mult / (1.0 + lfu);
        }
        const double p_stat = stats_.get_combined_prob(layer, expert);
        const double p_hit = (p_stat > 0.0)
            ? ((b_eff == 1u) ? p_stat : (1.0 - std::pow(1.0 - std::min(p_stat, 0.999), static_cast<double>(b_eff))))
            : ((b_eff >= 16u) ? 0.5 : (1.0 / (1.0 + static_cast<double>((cur_tok > last) ? (cur_tok - last) : 0))));
        return std::max(1e-9, (p_hit * sole_cost * eff_ram_rep_mult) / dist_denom);
    }
    const double p_stat = stats_.get_combined_prob(layer, expert);
    double p_hit = 0.0;
    if (p_stat > 0.0) {
        p_hit = (b_eff == 1u)
            ? p_stat
            : (1.0 - std::pow(1.0 - std::min(p_stat, 0.999), static_cast<double>(b_eff)));
    } else if (b_eff >= 16u) {
        p_hit = 0.5;
    } else {
        const uint64_t recency = (cur_tok > last) ? (cur_tok - last) : 0;
        p_hit = 1.0 / (1.0 + static_cast<double>(recency));
    }
    // Sharper cyclic-horizon protection (d_mod^0.85) for sole LLC copies plus a
    // smooth p_stat tie-breaker so large-batch prefill (where p_hit saturates to 1.0)
    // evicts the coldest expert in the furthest layer rather than low-index hot ones.
    const double sole_dist_denom = std::pow(static_cast<double>(std::max<uint32_t>(1u, d_mod)), 0.85);
    const double freq_tie = 1.0 + 0.5 * std::min(p_stat, 1.0);
    return std::max(1e-6, (p_hit * sole_cost * freq_tie) / sole_dist_denom);
}

bool expert_scheduler::should_demote_vram_sole(uint32_t layer, uint32_t expert, uint32_t b_eff,
                                               double cap_pressure, double sole_cost,
                                               double* out_cand_val) const {
    const uint32_t b = std::max<uint32_t>(1u, b_eff);
    const uint64_t cur = token_.load(std::memory_order_relaxed);
    const uint64_t last = dir_->last_used(layer, expert);
    const double p_stat = stats_.get_combined_prob(layer, expert);
    double p_hit = 0.0;
    if (p_stat > 0.0) {
        p_hit = (b == 1u)
            ? p_stat
            : (1.0 - std::pow(1.0 - std::min(p_stat, 0.999), static_cast<double>(b)));
    } else if (b >= 16u) {
        p_hit = 0.5;
    } else {
        const uint64_t recency = (cur > last) ? (cur - last) : 0;
        p_hit = 1.0 / (1.0 + static_cast<double>(recency));
    }
    if (out_cand_val) {
        *out_cand_val = std::max(1e-6, p_hit * sole_cost);
    }
    // Apply the same LFU direct-drop threshold as alloc_or_evict when telemetry is active.
    double eff_drop_thresh = policy_cfg_.vram_drop_lfu_thresh;
    if (policy_cfg_.adaptive_pressure && eff_drop_thresh >= 0.0) {
        eff_drop_thresh = (cap_pressure >= 0.20) ? (eff_drop_thresh * cap_pressure) : -1.0;
    }
    if (eff_drop_thresh >= 0.0 &&
        (stats_.total_historical_tokens() > 0 || n_telemetry_events_.load(std::memory_order_relaxed) > 0)) {
        const size_t vidx = static_cast<size_t>(layer) * topo_->n_expert + expert;
        const double v_lfu = (vidx < lfu_snap_.size()) ? lfu_snap_[vidx] : 0.0;
        if (v_lfu <= eff_drop_thresh) {
            return false;
        }
    }
    // When capacity pressure is low (RAM has headroom / full group fits in VRAM+RAM),
    // demoting a VRAM sole copy to RAM incurs zero eviction harm and avoids repeated
    // SSD reloads across future batches, so do not discount SSD penalty by prefetch eta.
    if (policy_cfg_.adaptive_pressure && cap_pressure < 0.20) {
        return true;
    }
    // Expected net SSD miss penalty (accounting for async prefetch hiding eta(b))
    // vs synchronous blocking D2H cost (normalized by t_dma via sole_cost = t_ssd / t_dma).
    const double eta = (b <= 4u)
        ? 0.0
        : std::min(0.5, std::max(0.0, (std::log2(static_cast<double>(b)) - 2.0) / 9.0 * 0.5));
    return (p_hit * (1.0 - eta) * sole_cost) > 1.0;
}

int32_t expert_scheduler::alloc_or_evict(uint32_t layer, uint32_t expert, uint32_t pool,
                                         uint32_t protect_layer, double min_cand_val,
                                         double admit_margin, uint32_t b_eff_override) {
    uint32_t gidx = group_of(layer);
    if (gidx == static_cast<uint32_t>(-1)) return -1;
    std::vector<const subpool_t*> pool_sps;
    for (const auto& s : subpools_) {
        if (s.pool == pool && s.group == gidx && s.active_slots > 0) pool_sps.push_back(&s);
    }
    if (pool_sps.empty()) return -1;

    auto in_pool_sps = [&](uint32_t slot) -> bool {
        for (const auto* s : pool_sps) {
            if (slot >= s->slot_begin && slot < s->slot_begin + s->active_slots) return true;
        }
        return false;
    };

    // 1. free slot (across all chunks of this group's sub-pool)
    for (const auto* s : pool_sps) {
        const uint32_t lo = s->slot_begin, hi = s->slot_begin + s->active_slots;
        for (uint32_t i = lo; i < hi; ++i) {
            if (slot_word_state(slots_[i].load()) == SLOT_EMPTY) {
                // Ordering invariant (§3.4): publish LOADING (intent + slot) BEFORE
                // the physical slot goes IO_INFLIGHT, so a compute scan can never see
                // "slot busy but dir ABSENT" (which would double-submit the expert).
                dir_->transition(layer, expert, pool, EXPERT_LOADING, static_cast<uint32_t>(i));
                slots_[i].begin_reload();
                return static_cast<int32_t>(i);
            }
        }
    }
    SCHED_DIAG("sched: alloc L" << layer << " E" << expert << " pool " << pool
              << " no free slot - must evict");

    // 2. Evict victim, keyed on (L,E) with ring layer preference (M3 design §6,
    //    2026-09 fix). We need a free slot for (layer, expert) in this pool.
    //    Choose a resident expert to evict. Enumerate candidate layers as a RING
    //    over this group's own layers, starting at `layer` and stepping downward
    //    (layer, layer-1, ..., group's lowest, group's highest, ..., layer+1):
    //      - `layer` first: its own resident-but-not-active experts (refcount 0)
    //        are the lowest-harm victims (stale copies from earlier tokens that
    //        this layer's active set no longer references).
    //      - the fixed downward window (delta 1..layer) of the pre-fix code left
    //        layer 0 with NO candidates at all - once the pool filled, any new
    //        layer-0 expert miss could never evict -> NO_VICTIM requeue storm
    //        (single-core spin) + exec deadlock. The ring closes that hole by
    //        making every layer reachable.
    //    Within one layer we scan every expert for a READY slot in THIS pool and
    //    pick the lowest hybrid score. The ring covers group.g_layers only - a
    //    victim must live in this group's sub-pool (its slot range [lo, hi)),
    //    otherwise the reload would use a different group's column geometry.
    //    score = alpha * 1/(1+recency) + (1-alpha) * freq (smaller evicts first)
    //    recency = max(0, cur_token - last_used_token).
    int32_t victim = -1;
    uint32_t v_layer = 0, v_expert = 0;
    const uint64_t cur = token_.load(std::memory_order_relaxed);
    const std::vector<uint32_t>& g_layers = topo_->groups[gidx].layers;
    const uint32_t n_g_layers = static_cast<uint32_t>(g_layers.size());
    uint32_t pos = 0;
    for (; pos < n_g_layers; ++pos) if (g_layers[pos] == layer) break;
    if (pos == n_g_layers) {
        LOG_ERROR("expert_scheduler: layer " << layer << " not in group " << gidx << " layer list");
        return -1;
    }
    // §3.8 Marginal-loss + modular-distance eviction with NINE replica awareness:
    //   val(e) = p(e) * miss_cost(e) / (1 + 0.05 * d_mod(cur_layer -> L_u))
    // Multiplicative miss_cost avoids pinning cold unreplicated experts over
    // hot replicated ones:
    //   - Non-LLC pool: 1.0 if a lower tier already holds a copy (zero-cost
    //     overwrite), else 4.0 (sole upper copy; risks disk miss or demote).
    //   - LLC pool (RAM): 0.5 if an upper tier (VRAM) already holds a copy
    //     (prefer dropping redundant RAM replicas under RAM pressure), else 4.0.
    // Freshly-loaded (last == 0) slots remain protected on pass 0 unless the
    // pool has no other evictable victims (pass 1).
    const double cap_pressure = policy_cfg_.adaptive_pressure ? group_capacity_pressure(gidx) : 0.0;
    const double eff_ram_rep_mult = policy_cfg_.adaptive_pressure
        ? (policy_cfg_.ram_replica_mult + (0.04 - policy_cfg_.ram_replica_mult) * cap_pressure)
        : policy_cfg_.ram_replica_mult;
    stats_.snapshot_lfu_scores(lfu_snap_);
    double victim_val = std::numeric_limits<double>::infinity();
    const uint32_t b_eff = (b_eff_override > 0u) ? b_eff_override : std::max<uint32_t>(1u, last_pf_nt_);
    const double sole_cost = sole_miss_cost();
    const int max_pass = (min_cand_val >= 0.0) ? 1 : 2;
    for (int pass = 0; pass < max_pass && victim < 0; ++pass) {
        const bool allow_fresh = (pass == 1);
        double best_val = std::numeric_limits<double>::infinity();
        for (uint32_t u_pos = 0; u_pos < n_g_layers; ++u_pos) {
            const uint32_t L_u = g_layers[u_pos];
            if (!allow_fresh && protect_layer != UINT32_MAX && L_u == protect_layer) continue;
            uint32_t d_mod = (u_pos + n_g_layers - pos) % n_g_layers;
            if (d_mod == 0) d_mod = n_g_layers;
            const double dist_denom = std::pow(static_cast<double>(d_mod), 0.50);
            for (uint32_t e = 0; e < topo_->n_expert; ++e) {
                const uint32_t s = dir_->find(L_u, e, pool);   // READY in this pool only
                if (s == SLOT_UNASSIGNED || !in_pool_sps(s)) continue;
                const uint64_t w = slots_[s].load();
                if (slot_word_state(w) != SLOT_READY || slot_word_refcount(w) != 0) continue;
                const uint64_t last = dir_->last_used(L_u, e);
                if (!allow_fresh && last == 0 && (s < prefetched_slot_.size() && prefetched_slot_[s])) continue;
                const double val = eval_slot_evict_value(L_u, e, pool, gidx, cur, b_eff,
                                                         dist_denom, d_mod, cap_pressure,
                                                         eff_ram_rep_mult, sole_cost);
                if (val < best_val) {
                    best_val = val;
                    victim = static_cast<int32_t>(s);
                    v_layer = L_u;
                    v_expert = e;
                    victim_val = val;
                }
            }
        }
    }
    if (victim >= 0 && min_cand_val >= 0.0 && min_cand_val <= victim_val * admit_margin) {
        return -1; // value-density admission guardrail
    }
    if (victim < 0) {
        SCHED_DIAG("sched: alloc L" << layer << " E" << expert << " pool " << pool
                  << " NO evictable victim (all pinned/fresh)");
        return -1; // all slots pinned/in-flight
    }
#ifdef STREAM_MOE_TENSOR_DUMP
    if (std::getenv("STREAM_MOE_TMP_CHAIN_DEBUG"))
        std::fprintf(stderr, "[evict] need L%u E%u pool%u victim L%u E%u\n", layer, expert, pool, v_layer, v_expert);
#endif
    SCHED_DIAG("sched: evict L" << v_layer << " E" << v_expert << " (slot " << victim
              << ") to make room for L" << layer << " E" << expert << " in pool " << pool);

    // 3. evict: READY -> EVICTING, block new pins, drain refcount.
    if (!slots_[victim].begin_evict()) return -1;
    if (static_cast<size_t>(victim) < prefetched_slot_.size() && prefetched_slot_[victim]) {
        prefetched_slot_[victim] = 0;
        n_prefetch_wasted_.fetch_add(1, std::memory_order_relaxed);
        ++prefetch_win_wasted_;
        update_prefetch_guardrail();
    }
    dir_->clear(v_layer, v_expert, pool);
    while (slot_word_refcount(slots_[victim].load()) != 0) {
        std::this_thread::yield();
    }

    // 4. Demote victims asynchronously along the group's N-tier hierarchy
    //    (e.g. CUDA0 -> Vulkan0 -> RAM). The last tier (LLC) drops directly to
    //    disk. Under tight 1-layer total capacity, skip demote when doing so
    //    would leave fewer slack slots than active_n_left_ needs.
    const uint32_t lower_pool = next_tier_pool(gidx, pool);
    if (lower_pool != UINT32_MAX) {
        // NINE zero-cost overwrite: if any lower tier already holds a copy of
        // (v_layer, v_expert), drop the upper replica directly without paying
        // PCIe demote bandwidth or stalling for a move roundtrip.
        if (has_replica_in_lower_tier(gidx, pool, v_layer, v_expert)) {
            n_nine_zero_cost_evicts_.fetch_add(1, std::memory_order_relaxed);
            SCHED_DIAG("expert_scheduler: NINE zero-cost overwrite L" << v_layer << " E" << v_expert
                      << " in pool " << pool << " (lower replica exists)");
            slots_[victim].begin_reload();
            dir_->transition(layer, expert, pool, EXPERT_LOADING, static_cast<uint32_t>(victim));
            return victim;
        }
        bool allow_demote = true;
        double eff_drop_thresh = policy_cfg_.vram_drop_lfu_thresh;
        if (policy_cfg_.adaptive_pressure && eff_drop_thresh >= 0.0) {
            eff_drop_thresh = (cap_pressure >= 0.20) ? (eff_drop_thresh * cap_pressure) : -1.0;
        }
        if (eff_drop_thresh >= 0.0 &&
            (stats_.total_historical_tokens() > 0 || n_telemetry_events_.load(std::memory_order_relaxed) > 0)) {
            const size_t vidx = static_cast<size_t>(v_layer) * topo_->n_expert + v_expert;
            const double v_lfu = (vidx < lfu_snap_.size()) ? lfu_snap_[vidx] : 0.0;
            if (v_lfu <= eff_drop_thresh) {
                allow_demote = false;
                n_vram_direct_drops_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (allow_demote && active_present_ && group_of(active_layer_) == gidx && active_n_left_ > 0) {
            uint32_t slack = 0;
            for (const auto& s : subpools_) {
                if (s.group != gidx || s.active_slots == 0) continue;
                for (uint32_t idx = s.slot_begin; idx < s.slot_begin + s.active_slots; ++idx) {
                    if (static_cast<int32_t>(idx) == victim) continue;
                    const uint64_t w = slots_[idx].load();
                    const uint32_t st = slot_word_state(w);
                    if (st == SLOT_EMPTY || (st == SLOT_READY && slot_word_refcount(w) == 0)) {
                        ++slack;
                    }
                }
            }
            if (slack <= active_n_left_) {
                allow_demote = false;
            }
        }
        if (allow_demote) {
            uint32_t v_pos = 0;
            for (; v_pos < n_g_layers; ++v_pos) if (g_layers[v_pos] == v_layer) break;
            uint32_t v_d_mod = (v_pos < n_g_layers) ? ((v_pos + n_g_layers - pos) % n_g_layers) : n_g_layers;
            if (v_d_mod == 0) v_d_mod = n_g_layers;
            const double v_dist_denom = std::pow(static_cast<double>(v_d_mod), 0.50);
            const double demote_val = eval_slot_evict_value(v_layer, v_expert, lower_pool, gidx,
                                                            cur, b_eff, v_dist_denom, v_d_mod,
                                                            cap_pressure, eff_ram_rep_mult, sole_cost);
            const int32_t dst = alloc_or_evict(v_layer, v_expert, lower_pool,
                                               layer, demote_val, 1.0, b_eff);
            if (dst >= 0) {
                if (submit_move(v_layer, v_expert, pool, static_cast<uint32_t>(victim),
                                lower_pool, static_cast<uint32_t>(dst))) {
                    dir_->transition(v_layer, v_expert, lower_pool, EXPERT_MOVING_IN,
                                     static_cast<uint32_t>(dst));
                    SCHED_DIAG("expert_scheduler: async demote L" << v_layer << " E" << v_expert
                              << " pool " << pool << " slot " << victim
                              << " -> pool " << lower_pool << " slot " << dst);
                    n_alloc_evict_stalls_.fetch_add(1, std::memory_order_relaxed);
                    return -1;   // src slot stays EVICTING until drain_moves frees it
                }
                dir_->transition(v_layer, v_expert, lower_pool, EXPERT_ABSENT, SLOT_UNASSIGNED);
                slots_[dst].release_to_empty();
            }
        }
    }

    slots_[victim].begin_reload();
    // Ordering invariant (§3.4): the victim slot is now being (re)loaded for the
    // NEW (layer, expert). Publish LOADING before/with begin_reload (begin_reload
    // above already ran for the free-slot path; here publish intent now).
    dir_->transition(layer, expert, pool, EXPERT_LOADING, static_cast<uint32_t>(victim));
    return victim;
}

const expert_scheduler::subpool_t* expert_scheduler::subpool_of_slot(int32_t slot) const {
    if (slot < 0 || slot >= static_cast<int32_t>(num_slots_)) return nullptr;
    for (const auto& sp : subpools_) {
        if (slot >= static_cast<int32_t>(sp.slot_begin) && slot < static_cast<int32_t>(sp.slot_begin + sp.n_slots)) {
            return &sp;
        }
    }
    return nullptr;
}

async_load_t* expert_scheduler::start_async_load(int32_t slot, uint32_t layer, uint32_t expert,
                                                 bool is_prefetch, bool is_warmup) {
    if (load_free_.empty()) return nullptr;   // pool full: keep draining completions
    const uint32_t idx = load_free_.back();
    load_free_.pop_back();
    load_in_use_[idx] = 1;
    async_load_t* t = load_task(idx);
    t->layer = layer;
    t->expert = expert;
    t->slot = static_cast<uint32_t>(slot);
    const subpool_t* osp = subpool_of_slot(slot);
    t->pool = osp ? osp->pool : 0;   // directory entry lands on the owning pool
    t->sched = this;   // shared-dio completions are dispatched by owner
    const expert_info_t& info = topo_->get_expert(layer, expert);
    t->plan = info.read_plan;
    t->failed = false;
    t->direct = false;   // per-slice direct now; staging when any slice is not direct
    t->is_prefetch = is_prefetch;
    t->is_warmup   = is_warmup;
    t->read_bytes = 0;
    for (uint32_t s = 0; s < t->plan.num_tensors; ++s) {
        t->read_bytes += static_cast<uint32_t>(t->plan.slices[s].file_read_len);
    }
    const size_t header_sz = align_ceil(sizeof(async_load_t), DIO_SECTOR_SIZE);
    t->staging = load_pool_ + static_cast<size_t>(idx) * load_stride_ + header_sz;
    t->pending = 0;
    t->staging_mask = 0;   // reused task: clear per-slice staging bits from the prior load
    t->req_tsc = tsc_now();   // [TMR] request time: submission begins
    uint32_t n_prepared = 0;
    for (uint32_t s = 0; s < t->plan.num_tensors; ++s) {
        const auto& sl = t->plan.slices[s];
        aio_req_t& r = t->reqs[s];
        r = aio_req_t{};
        r.file = files_[sl.shard_idx];
        r.file_offset = sl.file_read_start;
        // Direct DIO into the column slot needs a 4K-aligned DESTINATION, not
        // just an aligned source/length. The plan's `direct` only checks the
        // file side; the slot address (column base + slot index * stride) can
        // drift out of alignment when a preceding column's per-expert stride is
        // not 4K and the region slot count moves the column start (e.g. a
        // device region with 69 slots puts the down column at mod 4096 = 2048).
        // Fall back to the staging path when the target is misaligned (every
        // slice keeps its staging bytes reserved either way).
        // Direct DIO into the column slot needs a host-writable destination.
        // A non-host-mapped slot (CUDA / Vulkan DMA-only) has a device
        // address as its slot base: DIO cannot write there, so every slice
        // goes to staging and drain hands the bytes to the DMA writer
        // (begin_htod).
        bool use_direct = sl.direct;
        if (osp && !osp->host_mapped) use_direct = false;
        if (use_direct) {
            const uint8_t* dst = slot_col_mem(slot, sl.column);
            if (!dst) { t->failed = true; break; }
            if (!is_aligned(dst + sl.copy_dst_offset)) use_direct = false;
        }
        if (use_direct) {
            const uint8_t* dst = slot_col_mem(slot, sl.column);
            r.aligned_buf = const_cast<uint8_t*>(dst) + sl.copy_dst_offset;
            t->direct = true;
        } else {
            r.aligned_buf = t->staging + sl.staging_offset;
            t->staging_mask |= static_cast<uint8_t>(1u << s);
        }
        r.aligned_len = sl.file_read_len;
        r.user_data = t;
        ++n_prepared;
    }
    if (!t->failed && n_prepared > 0) {
        const int32_t submitted = dio_->submit_batch(t->reqs, n_prepared);
        if (submitted > 0) {
            t->pending = static_cast<uint32_t>(submitted);
        }
        if (submitted < static_cast<int32_t>(n_prepared)) {
            t->failed = true;
        }
    }
    if (t->pending == 0) {
        load_free_.push_back(idx);
        load_in_use_[idx] = 0;
        return nullptr;
    }
    dio_in_flight_.fetch_add(1, std::memory_order_relaxed);
    if (is_prefetch) ++dio_prefetch_in_flight_;
    return t;
}

// ---- M5 active-request helpers (scheduler thread only) ----

void expert_scheduler::active_register(const slot_request_t& req) {
    active_present_ = true;
    last_infer_tsc_ = tsc_now();
    active_layer_ = req.layer;
    for (uint32_t w = 0; w < BITMAP_WORDS; ++w) active_still_need_[w] = req.needed[w];
    active_n_left_ = req.n_load_target;
    active_pinned_slots_.clear();
    active_batch_ready_ = req.batch_ready;
    active_failed_      = req.failed;
    active_stall_armed_ = false;
    SCHED_DIAG("sched: active registered L" << active_layer_ << " n_left=" << active_n_left_);
    // Triage every B item NOW (same scheduler turn; §7.4 race 1): a bit that
    // settled to READY between exec's scan and our registration has NO pending
    // drain event anymore - pin it here or it is lost forever.
    const uint32_t n_experts = topo_->n_expert_for_layer(active_layer_);
    for (uint32_t e = 0; e < n_experts; ++e) {
        if (!bit_test(active_still_need_, e)) continue;
        uint32_t pool = 0;
        const uint32_t s = dir_->scan(active_layer_, e, &pool);
        if (s == SLOT_UNASSIGNED) continue;            // ABSENT / no READY copy yet
        if (slot_word_state(slots_[s].load()) != SLOT_READY) continue;  // in flight
        // READY now: pin for exec, account, clear the bit.
        const int64_t g = slots_[s].try_pin();
        if (g >= 0) {
            bit_clear(active_still_need_, e);
            active_pinned_slots_.push_back(s);
            if (active_n_left_ == 0) { active_fail("triage n_left underflow"); return; }
            --active_n_left_;
            active_stall_armed_ = false;
            if (active_batch_ready_) {
                active_batch_ready_->fetch_add(1, std::memory_order_acq_rel);
                slot_wake_all(active_batch_ready_);
            }
        }
    }
    SCHED_DIAG("sched: active triaged L" << active_layer_ << " still=" << active_n_left_);
    if (active_n_left_ == 0) active_finish();   // every B item was already READY
}

void expert_scheduler::active_settle(uint32_t layer, uint32_t expert, uint32_t slot) {
    // A B load just became READY (drain). Pin for exec, account, clear the bit.
    if (!active_present_ || layer != active_layer_ || !bit_test(active_still_need_, expert)) return;
    const int64_t g = slots_[slot].try_pin();
    if (g < 0) { active_fail("settle pin failed"); return; }
    const uint64_t t = token_.fetch_add(1, std::memory_order_relaxed) + 1;
    dir_->touch_last_used(layer, expert, t);
    bit_clear(active_still_need_, expert);
    active_pinned_slots_.push_back(slot);
    if (active_n_left_ == 0) { active_fail("settle n_left underflow"); return; }
    --active_n_left_;
    active_stall_armed_ = false;
    if (active_batch_ready_) {
        active_batch_ready_->fetch_add(1, std::memory_order_acq_rel);
        slot_wake_all(active_batch_ready_);
    }
    if (active_n_left_ == 0) active_finish();
}

void expert_scheduler::active_fail(const char* why) {
    LOG_ERROR("expert_scheduler: active L" << active_layer_ << " failed (" << why
              << ") - releasing " << active_pinned_slots_.size() << " pinned B slot(s)");
    for (const uint32_t s : active_pinned_slots_) {
        if (s < num_slots_) slots_[s].unpin();
    }
    if (active_failed_) {
        active_failed_->store(true, std::memory_order_release);
        slot_wake_all(active_failed_);          // wakes exec's failed check
        if (active_batch_ready_) slot_wake_all(active_batch_ready_);  // wakes exec's wait sleep
    }
    active_clear_state();
}

void expert_scheduler::active_finish() {
    last_infer_tsc_ = tsc_now();
    // done already == target (bumped once per settled B item). Wake exec once.
    if (active_batch_ready_) slot_wake_all(active_batch_ready_);
    active_clear_state();
    last_pf_tel_tsc_ = tsc_now();
    last_pf_refill_tsc_ = 0;
    refill_prefetch();
}

void expert_scheduler::active_clear_state() {
    active_present_ = false;
    active_layer_ = 0;
    for (uint32_t w = 0; w < BITMAP_WORDS; ++w) active_still_need_[w] = 0;
    active_n_left_ = 0;
    active_pinned_slots_.clear();
    active_batch_ready_ = nullptr;
    active_failed_ = nullptr;
    active_stall_armed_ = false;
}

bool expert_scheduler::active_has_unsubmitted_absent() const {
    if (!active_present_ || !topo_) return false;
    const uint32_t n_experts = topo_->n_expert_for_layer(active_layer_);
    for (uint32_t e = 0; e < n_experts; ++e) {
        if (!bit_test(active_still_need_, e)) continue;
        bool tracked = false;
        for (uint32_t p = 0; p < n_pools_; ++p) {
            const expert_state st = dir_->state(active_layer_, e, p);
            if (st == EXPERT_READY || st == EXPERT_LOADING ||
                st == EXPERT_MOVING_IN || st == EXPERT_MOVING_OUT) {
                tracked = true;
                break;
            }
        }
        if (!tracked) return true;
    }
    return false;
}

bool expert_scheduler::active_waiting_for_dma() const {
    if (!active_present_ || !topo_) return false;
    const uint32_t n_experts = topo_->n_expert_for_layer(active_layer_);
    for (uint32_t e = 0; e < n_experts; ++e) {
        if (!bit_test(active_still_need_, e)) continue;
        // Only treat active request as DMA-blocked when a still-needed expert is
        // actively moving/loading into a device pool (p > 0). SSD-only DIO into RAM
        // (p == 0) does not contend with PCIe H2D, so Path A can overlap safely.
        for (uint32_t p = 1; p < n_pools_; ++p) {
            const expert_state st = dir_->state(active_layer_, e, p);
            if (st == EXPERT_MOVING_IN || st == EXPERT_LOADING) {
                return true;
            }
        }
    }
    return false;
}

double expert_scheduler::sole_miss_cost() const {
    const double t_ssd = ssd_lat_ema_ns_.load(std::memory_order_relaxed);
    const double t_dma = dma_lat_ema_ns_.load(std::memory_order_relaxed);
    if (t_ssd > 0.0 && t_dma > 0.0) {
        const double ratio = t_ssd / t_dma;
        return std::max(2.0, std::min(16.0, ratio));
    }
    return 4.0;
}

std::pair<uint32_t, uint64_t> expert_scheduler::expert_disk_key(uint32_t layer, uint32_t expert) const {
    if (!topo_ || layer >= topo_->n_layer || expert >= topo_->n_expert_for_layer(layer)) {
        return { UINT32_MAX, UINT64_MAX };
    }
    const auto& plan = topo_->get_expert(layer, expert).read_plan;
    if (plan.num_tensors == 0) return { UINT32_MAX, UINT64_MAX };
    uint32_t min_shard = plan.slices[0].shard_idx;
    uint64_t min_off   = plan.slices[0].file_read_start;
    for (uint32_t s = 1; s < plan.num_tensors; ++s) {
        const uint32_t sh = plan.slices[s].shard_idx;
        const uint64_t of = plan.slices[s].file_read_start;
        if (sh < min_shard || (sh == min_shard && of < min_off)) {
            min_shard = sh;
            min_off   = of;
        }
    }
    return { min_shard, min_off };
}

void expert_scheduler::settle_loaded(async_load_t* t) {
    // Shared settle tail of drain_completions (DIO done) and drain_htod
    // (HtoD done): mark the slot READY (or FAILED) + dir entry + M5 active
    // accounting, then free the ring element.
    if (!t->failed) {
        slots_[t->slot].mark_ready();
        dir_->set(t->layer, t->expert, t->pool, t->slot);
        if (!t->is_prefetch && !t->is_warmup) {
            n_misses_.fetch_add(1, std::memory_order_relaxed);
        }
        SCHED_DIAG("sched: loaded L" << t->layer << " E" << t->expert
                  << " -> pool " << t->pool << " slot " << t->slot
                  << " (staging_mask=" << (unsigned)t->staging_mask << ")"
                  << " dio=" << (t->dio_tsc > t->req_tsc ? tsc_delta_ns(t->dio_tsc - t->req_tsc) / 1000 : 0) << "us");
    } else {
        if (t->is_prefetch && t->slot < prefetched_slot_.size()) {
            prefetched_slot_[t->slot] = 0;
        }
        slots_[t->slot].mark_failed();
        // Revert LOADING -> ABSENT so a later retry can reload the
        // expert (an ABSENT dir entry is what triggers a new load). A
        // FAILED dir state would make accept skip it forever.
        dir_->transition(t->layer, t->expert, t->pool, EXPERT_ABSENT, SLOT_UNASSIGNED);
        LOG_ERROR("expert_scheduler: async load failed for L" << t->layer << " E" << t->expert);
    }
    // M5 settle accounting: a load for the active request (B subset)
    // that just became READY -> pin for exec (refcount+1, RAII ledger,
    // done bump). At zero n_left active_finish wakes exec once. exec
    // never re-pins B - the pin happens HERE on the owner thread.
    if (!t->failed && active_present_ && t->layer == active_layer_ &&
        bit_test(active_still_need_, t->expert)) {
        active_settle(t->layer, t->expert, t->slot);
    } else if (t->failed && active_present_ && t->layer == active_layer_ &&
               bit_test(active_still_need_, t->expert)) {
        // A B load hard-failed: all-or-nothing. Release the already
        // pinned B slots, set failed, wake exec once.
        active_fail("async load failed");
    }
    // Non-active settles (prefetch / legacy) just mark READY - nothing to wake.
    t->done_tsc = tsc_now();   // [TMR] slot settled (ready or failed)
    const size_t off = static_cast<size_t>(reinterpret_cast<uint8_t*>(t) - load_pool_);
    const uint32_t idx = static_cast<uint32_t>(off / load_stride_);
    load_free_.push_back(idx);
    load_in_use_[idx] = 0;
}

void expert_scheduler::begin_htod(async_load_t* t) {
    // Enqueue the staging -> device copies for every staged slice, then
    // park the load on the HtoD-pending list. The ring element (and its
    // staging bytes) must stay allocated until drain_htod settles it.
    const subpool_t* osp = subpool_of_slot(static_cast<int32_t>(t->slot));
    const pool_dma_write_fn dma_write =
        (t->pool > 0 && t->pool <= MAX_DEVICE_POOLS) ? pool_dma_write_[t->pool - 1] : nullptr;
    const pool_dma_wait_fn dma_wait =
        (t->pool > 0 && t->pool <= MAX_DEVICE_POOLS) ? pool_dma_wait_[t->pool - 1] : nullptr;
    const pool_dma_poll_fn dma_poll =
        (t->pool > 0 && t->pool <= MAX_DEVICE_POOLS) ? pool_dma_poll_[t->pool - 1] : nullptr;
    if (!osp || !osp->dev_buf || !dma_write) {
        LOG_ERROR("expert_scheduler: no DMA writer for pool " << t->pool
                  << " - HtoD for L" << t->layer << " E" << t->expert << " cannot run");
        t->failed = true;
        settle_loaded(t);
        return;
    }
    htod_pending_t p;
    p.load = t;
    p.wait = dma_wait;
    p.poll = dma_poll;
    for (uint32_t s = 0; s < t->plan.num_tensors; ++s) {
        if (!(t->staging_mask & (uint8_t)(1u << s))) {
            // A non-host-mapped slot forces every slice to staging; a slice
            // that is not staged here was never read anywhere - fail loudly
            // instead of silently leaving a hole in the device slot.
            LOG_ERROR("expert_scheduler: HtoD slice " << s << " L" << t->layer
                      << " E" << t->expert << " is not staged (pool " << t->pool << ")");
            t->failed = true;
            break;
        }
        const auto& sl = t->plan.slices[s];
        size_t col_off = 0, col_stride = 0;
        if (!osp->column_at(sl.column, col_off, col_stride)) {
            LOG_ERROR("expert_scheduler: HtoD column " << sl.column << " not in pool " << t->pool);
            t->failed = true;
            break;
        }
        const size_t dev_off = col_off +
            static_cast<size_t>(t->slot - osp->slot_begin) * col_stride + sl.copy_dst_offset;
        pool_dma_token_t tok = dma_write(osp->dev_buf, dev_off,
                                         t->staging + sl.copy_src_offset, sl.copy_byte_len);
        if (tok) p.tokens.push_back(tok);
    }
    if (t->failed) {
        // A slice could not be addressed: reap any tokens already enqueued,
        // then fail the load (its staging bytes are freed with the element).
        for (pool_dma_token_t tok : p.tokens) {
            if (p.wait) p.wait(tok);
        }
        settle_loaded(t);
        return;
    }
    if (!p.tokens.empty() && (!dma_wait || !dma_poll)) {
        // The writer returned async tokens but the pool has no wait/poll
        // callbacks to observe them: a broken registration. Reap what we
        // can and fail the load rather than leaking the tokens.
        LOG_ERROR("expert_scheduler: HtoD tokens without wait/poll callbacks (pool " << t->pool << ")");
        for (pool_dma_token_t tok : p.tokens) {
            if (p.wait) p.wait(tok);
        }
        t->failed = true;
        settle_loaded(t);
        return;
    }
    SCHED_DIAG("sched: HtoD L" << t->layer << " E" << t->expert
              << " -> pool " << t->pool << " slot " << t->slot
              << " (" << p.tokens.size() << " async copie(s))");
    htod_pending_.push_back(std::move(p));
}

bool expert_scheduler::drain_htod(bool throttled) {
    // Poll pending HtoD transfers: a load settles (READY + active accounting +
    // ring free) once all its copies report complete. Non-blocking: a load
    // whose copies are still in flight stays parked for the next tick.
    if (htod_pending_.empty()) {
        last_htod_poll_tsc_ = 0;
        return false;
    }
    constexpr uint64_t kHtodPollIntervalNs = 30'000ULL; // 30 us throttle avoids cudaEventQuery storms
    const uint64_t now = tsc_now();
    if (throttled && last_htod_poll_tsc_ != 0 &&
        tsc_delta_ns(now - last_htod_poll_tsc_) < kHtodPollIntervalNs) {
        return false;
    }

    bool settled_any = false;
    uint32_t busy_pool_mask = 0;
    for (auto it = htod_pending_.begin(); it != htod_pending_.end();) {
        const uint32_t pbit = (it->load && it->load->pool > 0 && it->load->pool < 32u)
                                  ? (1u << it->load->pool)
                                  : 0u;
        // All async copies for a device pool share a FIFO stream: if an earlier
        // load on the same pool is not ready, later loads on that pool cannot be ready.
        if (pbit && (busy_pool_mask & pbit)) {
            ++it;
            continue;
        }
        bool all_done = true;
        if (it->poll && !it->tokens.empty()) {
            // Check the last enqueued slice first (FIFO stream order).
            if (!it->poll(it->tokens.back())) {
                all_done = false;
            } else {
                for (size_t k = 0; k + 1 < it->tokens.size(); ++k) {
                    if (!it->poll(it->tokens[k])) { all_done = false; break; }
                }
            }
        }
        if (!all_done) {
            busy_pool_mask |= pbit;
            ++it;
            continue;
        }
        // Reap (destroy) the tokens, then settle the load.
        bool ok = true;
        for (pool_dma_token_t tok : it->tokens) {
            if (it->wait && !it->wait(tok)) ok = false;
        }
        async_load_t* t = it->load;
        it = htod_pending_.erase(it);
        if (!ok) {
            LOG_ERROR("expert_scheduler: HtoD wait failed for L" << t->layer << " E" << t->expert);
            t->failed = true;
        }
        settle_loaded(t);
        settled_any = true;
    }
    last_htod_poll_tsc_ = (settled_any || htod_pending_.empty()) ? 0 : now;
    return settled_any;
}

void expert_scheduler::drain_completions(aio_req_t** done, uint32_t n) {
    // IOCP has no batch completion - we aggregate per async_load_t via `pending`.
    for (uint32_t i = 0; i < n; ++i) {
        async_load_t* t = static_cast<async_load_t*>(done[i]->user_data);
        const int slice = static_cast<int>(done[i] - t->reqs);
        if (done[i]->error_code != 0) {
            t->failed = true;
        } else if (!t->failed && (t->staging_mask & (uint8_t)(1u << slice))) {
            // plan.direct but the runtime destination was not 4K aligned: the
            // read went to staging, so copy payload to the column slot now.
            // A non-host-mapped slot (CUDA) has a device address as its slot
            // base: never memcpy into it on the host. Its staged slices are
            // moved by begin_htod at pending == 0 instead.
            const subpool_t* osp = subpool_of_slot(static_cast<int32_t>(t->slot));
            if (!osp || osp->host_mapped) {
                const auto& sl = t->plan.slices[slice];
                const uint8_t* dst = slot_col_mem(static_cast<int32_t>(t->slot), sl.column);
                if (dst) {
                    std::memcpy(const_cast<uint8_t*>(dst) + sl.copy_dst_offset,
                                t->staging + sl.copy_src_offset, sl.copy_byte_len);
                }
            }
        }
        --t->pending;
        if (t->pending == 0) {
            t->dio_tsc = tsc_now();   // [TMR] all sub-tensor DIO reads complete
            const uint32_t prev_if = dio_in_flight_.load(std::memory_order_relaxed);
            if (prev_if > 0) dio_in_flight_.store(prev_if - 1, std::memory_order_relaxed);
            if (t->is_prefetch && dio_prefetch_in_flight_ > 0) --dio_prefetch_in_flight_;
            if (t->is_warmup) {
                if (warmup_in_flight_ > 0) --warmup_in_flight_;
                if (!t->failed) ++warmup_loaded_;
                if (warmup_done_ && warmup_in_flight_ == 0 && warmup_start_tsc_ > 0) {
                    const double sec = static_cast<double>(tsc_delta_ns(tsc_now() - warmup_start_tsc_)) / 1e9;
                    std::fprintf(stderr, "[warmup] complete: loaded %u experts in %.2fs (misses_so_far=%llu)\n", warmup_loaded_, sec, static_cast<unsigned long long>(n_misses_.load(std::memory_order_relaxed))); std::fflush(stderr);
                    warmup_start_tsc_ = 0;
                }
            } else if (!t->failed && t->dio_tsc > t->req_tsc) {
                record_ssd_completion(tsc_delta_ns(t->dio_tsc - t->req_tsc), t->read_bytes, t->is_prefetch);
            }
            const subpool_t* osp = subpool_of_slot(static_cast<int32_t>(t->slot));
            if (!t->failed && osp && !osp->host_mapped) {
                // The bytes are all in staging; the slot is a device address.
                // Hand them to the DMA writer now; the load settles (READY +
                // active accounting + ring free) in drain_htod once the HtoD
                // copies complete. The slot stays LOADING until then.
                begin_htod(t);
            } else {
                settle_loaded(t);
            }
        }
    }
}

bool expert_scheduler::accept_requests() {
    // M5 single-active discipline: one ACTIVE request per model. While an active
    // request is in flight we do NOT pop a new one - we only serve the active:
    // start loads for its ABSENT B items, pin B items that raced to READY since
    // registration, and arm/check the stall clock when nothing can be placed.
    // Completion happens in drain (active_settle -> active_finish clears the
    // slot). exec submits the whole still-missing layer bitmap once - there is
    // no leftover requeue.
    //
    // Returns true when this pass made real progress (started a load / pinned a
    // raced B item / registered a new request); a pass that made no progress
    // returns false and the worker loop sleeps instead of spinning.
    if (active_present_) {
        const uint32_t n_experts = topo_->n_expert_for_layer(active_layer_);
        bool started_load = false, no_slot = false;
        const uint32_t gidx = group_of(active_layer_);
        if (gidx == static_cast<uint32_t>(-1)) { active_fail("bad layer"); return true; }
        struct dio_item_t { uint32_t e; uint32_t shard; uint64_t off; };
        std::vector<dio_item_t> to_load;
        for (uint32_t e = 0; e < n_experts; ++e) {
            if (!bit_test(active_still_need_, e)) continue;
            bool in_flight = false, resident = false;
            for (uint32_t p = 0; p < n_pools_; ++p) {
                const expert_state st = dir_->state(active_layer_, e, p);
                if (st == EXPERT_READY) resident = true;
                else if (st == EXPERT_LOADING || st == EXPERT_MOVING_IN || st == EXPERT_MOVING_OUT) in_flight = true;
            }
            if (resident) {
                uint32_t pool = 0;
                const uint32_t s = dir_->scan(active_layer_, e, &pool);
                if (s != SLOT_UNASSIGNED) { active_settle(active_layer_, e, s); }
                continue;
            }
            if (in_flight) continue;
            const auto dk = expert_disk_key(active_layer_, e);
            to_load.push_back({ e, dk.first, dk.second });
        }
        if (to_load.size() > 1) {
            std::sort(to_load.begin(), to_load.end(), [](const dio_item_t& a, const dio_item_t& b) {
                return (a.shard != b.shard) ? (a.shard < b.shard) : (a.off < b.off);
            });
        }
        bool miss_prefer_ram = false;
        if (gidx < group_tiers_.size() && group_tiers_[gidx].size() >= 2) {
            const uint32_t miss_B = has_last_pf_ctx_ ? std::max<uint32_t>(1u, last_pf_nt_) : 1u;
            const uint32_t n_exp_used = std::max<uint32_t>(1u, topo_->n_expert_used);
            const uint32_t exp_act = std::min<uint32_t>(topo_->n_expert, miss_B * n_exp_used);
            const double avg_tok = std::max(1.0,
                static_cast<double>(miss_B * n_exp_used) / static_cast<double>(std::max<uint32_t>(1u, exp_act)));
            miss_prefer_ram = !hw_profile_store::instance().is_dev_faster_than_cpu(
                pool_device_name(group_tiers_[gidx][0]), group_expert_mb(gidx), avg_tok);
        }
        {
        dio_batch_guard dio_batch(dio_);
        for (const auto& item : to_load) {
            if (load_free_.empty()) break;
            const uint32_t e = item.e;
            int32_t slot = -1;
            if (gidx < group_tiers_.size()) {
                const auto& tiers = group_tiers_[gidx];
                if (miss_prefer_ram) {
                    for (size_t ti = tiers.size(); ti > 0; --ti) {
                        slot = alloc_or_evict(active_layer_, e, tiers[ti - 1]);
                        if (slot >= 0) break;
                    }
                } else {
                    for (uint32_t p : tiers) {
                        slot = alloc_or_evict(active_layer_, e, p);
                        if (slot >= 0) break;
                    }
                }
            }
            if (slot < 0) { no_slot = true; continue; }
            async_load_t* t = start_async_load(slot, active_layer_, e);
            if (!t) {
                dir_->transition(active_layer_, e,
                                 subpool_of_slot(slot) ? subpool_of_slot(slot)->pool : 0,
                                 EXPERT_ABSENT, SLOT_UNASSIGNED);
                break;
            }
            started_load = true;
        }
        }
        // Stall bound: nothing placed this pass and the pool is full with no
        // evictable victim -> wall-clock window; past it, fail the whole active
        // request (releases pinned B via RAII, sets failed, wakes exec).
        if (started_load || active_n_left_ == 0) {
            active_stall_armed_ = false;
        } else if (no_slot) {
            const auto now = std::chrono::steady_clock::now();
            if (!active_stall_armed_) {
                active_stall_armed_ = true;
                active_stall_since_ = now;
            } else if (now - active_stall_since_ >= STALL_FAIL_MS) {
                active_fail("no evictable victim (stall)");
                return true;
            }
        }
        return started_load;
    }

    // No active request: pop ONE exec request and register it as active. The
    // serve path above (next pass, or the same pass after registration) drives
    // it to completion. exec is single-ctx/single-decode-thread per model, so at
    // most one request is ever queued behind an in-flight active; a queued one
    // waits here until active_clears.
    slot_request_t req;
    if (!requests_.pop(req)) return false;
    SCHED_DIAG("sched: accept req L" << req.layer << " needed-bits=" << bit_count(req.needed, topo_->n_expert)
              << " target=" << req.n_load_target << " load_free=" << load_free_.size());
    active_register(req);
    // Immediately serve the newly registered request in disk-offset elevator order.
    bool served = false;
    if (active_present_) {
        const uint32_t n_experts = topo_->n_expert_for_layer(active_layer_);
        const uint32_t gidx = group_of(active_layer_);
        if (gidx == static_cast<uint32_t>(-1)) { active_fail("bad layer"); return true; }
        struct dio_item_t { uint32_t e; uint32_t shard; uint64_t off; };
        std::vector<dio_item_t> to_load;
        for (uint32_t e = 0; e < n_experts; ++e) {
            if (!bit_test(active_still_need_, e)) continue;
            bool in_flight = false, resident = false;
            for (uint32_t p = 0; p < n_pools_; ++p) {
                const expert_state st = dir_->state(active_layer_, e, p);
                if (st == EXPERT_READY) resident = true;
                else if (st == EXPERT_LOADING || st == EXPERT_MOVING_IN || st == EXPERT_MOVING_OUT) in_flight = true;
            }
            if (resident) {
                uint32_t pool = 0;
                const uint32_t s = dir_->scan(active_layer_, e, &pool);
                if (s != SLOT_UNASSIGNED) active_settle(active_layer_, e, s);
                continue;
            }
            if (in_flight) continue;
            const auto dk = expert_disk_key(active_layer_, e);
            to_load.push_back({ e, dk.first, dk.second });
        }
        if (to_load.size() > 1) {
            std::sort(to_load.begin(), to_load.end(), [](const dio_item_t& a, const dio_item_t& b) {
                return (a.shard != b.shard) ? (a.shard < b.shard) : (a.off < b.off);
            });
        }
        bool miss_prefer_ram = false;
        if (gidx < group_tiers_.size() && group_tiers_[gidx].size() >= 2) {
            const uint32_t miss_B = has_last_pf_ctx_ ? std::max<uint32_t>(1u, last_pf_nt_) : 1u;
            const uint32_t n_exp_used = std::max<uint32_t>(1u, topo_->n_expert_used);
            const uint32_t exp_act = std::min<uint32_t>(topo_->n_expert, miss_B * n_exp_used);
            const double avg_tok = std::max(1.0,
                static_cast<double>(miss_B * n_exp_used) / static_cast<double>(std::max<uint32_t>(1u, exp_act)));
            miss_prefer_ram = !hw_profile_store::instance().is_dev_faster_than_cpu(
                pool_device_name(group_tiers_[gidx][0]), group_expert_mb(gidx), avg_tok);
        }
        {
        dio_batch_guard dio_batch(dio_);
        for (const auto& item : to_load) {
            if (load_free_.empty()) break;
            const uint32_t e = item.e;
            int32_t slot = -1;
            if (gidx < group_tiers_.size()) {
                const auto& tiers = group_tiers_[gidx];
                if (miss_prefer_ram) {
                    for (size_t ti = tiers.size(); ti > 0; --ti) {
                        slot = alloc_or_evict(active_layer_, e, tiers[ti - 1]);
                        if (slot >= 0) break;
                    }
                } else {
                    for (uint32_t p : tiers) {
                        slot = alloc_or_evict(active_layer_, e, p);
                        if (slot >= 0) break;
                    }
                }
            }
            if (slot < 0) continue;
            async_load_t* t = start_async_load(slot, active_layer_, e);
            if (!t) {
                dir_->transition(active_layer_, e,
                                 subpool_of_slot(slot) ? subpool_of_slot(slot)->pool : 0,
                                 EXPERT_ABSENT, SLOT_UNASSIGNED);
                break;
            }
            served = true;
        }
        }
    }
    (void)served;
    return true;
}

void expert_scheduler::update_alpha() {
    // alpha = clamp(1 - hit_rate_ema, 0.1, 0.9) from overall hit rate EMA.
    const uint64_t lookups = n_lookups_.load(std::memory_order_relaxed);
    const uint64_t hits = n_hits_.load(std::memory_order_relaxed);
    const uint64_t misses = n_misses_.load(std::memory_order_relaxed);
    if (lookups != alpha_last_lookups_ && lookups > 0) {
        alpha_last_lookups_ = lookups;
        const double hr = static_cast<double>(hits) / static_cast<double>(lookups);
        hit_rate_ema_ = hit_rate_ema_ * 0.9 + hr * 0.1;
        double a = 1.0 - hit_rate_ema_;
        if (a < 0.1) a = 0.1;
        if (a > 0.9) a = 0.9;
        alpha_.store(a, std::memory_order_relaxed);
    }
    // Update post-fill capacity miss rate EMA once RAM subpools have no empty slots
    // (excludes cold-start compulsory misses during initial model fill).
    if (lookups >= cap_last_lookups_ + 64u) {
        const uint64_t d_lookups = lookups - cap_last_lookups_;
        const uint64_t d_misses  = (misses >= cap_last_misses_) ? (misses - cap_last_misses_) : 0u;
        cap_last_lookups_ = lookups;
        cap_last_misses_  = misses;
        bool any_tight_ram_free = false;
        bool has_tight_group = false;
        if (topo_) {
            for (uint32_t g = 0; g < topo_->groups.size(); ++g) {
                const uint32_t g_exp = static_cast<uint32_t>(topo_->groups[g].layers.size()) * topo_->group_n_expert(g);
                uint32_t g_slots = 0;
                for (const auto& sp : subpools_) {
                    if (sp.group == g) g_slots += sp.n_slots;
                }
                if (g_slots >= g_exp) continue; // wide group (e.g. single-layer group fits in VRAM)
                has_tight_group = true;
                if (pool_has_free_slot(g, 0u)) { any_tight_ram_free = true; break; }
            }
        }
        if (has_tight_group && !any_tight_ram_free && d_lookups > 0) {
            const double mr = static_cast<double>(d_misses) / static_cast<double>(d_lookups);
            cap_miss_ema_ = cap_miss_seeded_ ? (cap_miss_ema_ * 0.85 + mr * 0.15) : mr;
            cap_miss_seeded_ = true;
        }
    }
}

uint32_t expert_scheduler::compute_move_pipeline_cap(uint8_t regime) const {
    if (!policy_cfg_.dynamic_move_inflight) return 4u;
    double avg_exp_mb = 0.0;
    uint32_t n_grp = 0;
    if (topo_) {
        for (uint32_t g = 0; g < topo_->groups.size(); ++g) {
            const double mb = group_expert_mb(g);
            if (mb > 0.0) { avg_exp_mb += mb; ++n_grp; }
        }
    }
    avg_exp_mb = (n_grp > 0) ? (avg_exp_mb / static_cast<double>(n_grp)) : 2.0;
    double ns_per_mb = 120'000.0; // default ~8.3 GB/s PCIe 3.0
    for (const auto& sp : subpools_) {
        if (sp.pool != 0) {
            const double d = hw_profile_store::instance().predict_dma_ns(pool_device_name(sp.pool), 1.0);
            if (d > 1'000.0) { ns_per_mb = d; break; }
        }
    }
    const double bw_mb_per_ms = 1'000'000.0 / std::max(5'000.0, ns_per_mb);
    const double eff_exp_mb = std::max(0.25, avg_exp_mb);
    const uint32_t by_ring = static_cast<uint32_t>(std::floor(48.0 / eff_exp_mb));
    const uint32_t hard_max = std::max<uint32_t>(4u, std::min<uint32_t>(16u, by_ring));
    if (regime != 0u) {
        // Prefill BDP: ceil(BtlBw * RTprop * pacing_gain / exp_mb), clamped to bounce ring cap.
        const double rtprop_ms = (bbr_state_[1].rtt_base_ns > 0.0)
            ? std::max(0.5, std::min(4.0, bbr_state_[1].rtt_base_ns / 1'000'000.0))
            : 1.5;
        constexpr double pacing_gain = 1.25;
        const double target_mb = bw_mb_per_ms * rtprop_ms * pacing_gain;
        const uint32_t by_bdp = static_cast<uint32_t>(std::ceil(target_mb / eff_exp_mb));
        return std::max<uint32_t>(4u, std::min<uint32_t>(hard_max, by_bdp));
    }
    const double target_mb = bw_mb_per_ms * 0.6; // ~0.6 ms BDP pipeline depth for low-latency decode
    const uint32_t by_bdp = static_cast<uint32_t>(std::floor(target_mb / eff_exp_mb));
    return std::max<uint32_t>(4u, std::min<uint32_t>(hard_max, by_bdp));
}

double expert_scheduler::group_capacity_pressure(uint32_t gidx) const {
    if (!topo_ || gidx >= topo_->groups.size()) return 0.0;
    const uint32_t total_experts = static_cast<uint32_t>(topo_->groups[gidx].layers.size()) * topo_->group_n_expert(gidx);
    if (total_experts == 0) return 0.0;
    uint32_t total_slots = 0;
    for (const auto& sp : subpools_) {
        if (sp.group == gidx) total_slots += sp.n_slots;
    }
    // Static zero-pressure short-circuit: full group physically fits in VRAM+RAM.
    if (total_slots >= total_experts) return 0.0;
    if (cap_miss_seeded_) {
        return std::min(1.0, std::max(0.0, cap_miss_ema_ / 0.15));
    }
    // Before RAM fills up, no capacity eviction pressure yet.
    if (pool_has_free_slot(gidx, 0u)) return 0.0;
    const double shortfall = 1.0 - (static_cast<double>(total_slots) / static_cast<double>(total_experts));
    return std::min(1.0, std::max(0.0, shortfall * 0.5));
}

void expert_scheduler::publish_layer_ids(uint32_t layer, uint32_t batch_seq, uint32_t n_t,
                                         uint64_t tsc_ids, const uint16_t* experts,
                                         const uint16_t* counts, uint16_t n_active,
                                         const uint16_t* tok_ids, uint16_t markov_n_tok, uint8_t markov_k) {
    telemetry_.try_push_ids(layer, batch_seq, n_t, tsc_ids, experts, counts, n_active,
                            tok_ids, markov_n_tok, markov_k);
    global_expert_scheduler::instance().notify_work();
}

void expert_scheduler::publish_layer_timing(uint32_t layer, uint32_t batch_seq, uint32_t n_t,
                                            uint64_t tsc_pin_start, uint64_t tsc_pin_done,
                                            uint64_t tsc_exec_done, uint32_t n_hit, uint32_t n_miss) {
    telemetry_.try_push_timing(layer, batch_seq, n_t, tsc_pin_start, tsc_pin_done,
                               tsc_exec_done, n_hit, n_miss);
    global_expert_scheduler::instance().notify_work();
}

bool expert_scheduler::drain_telemetry() {
    bool drained_any = false;
    telemetry_hdr_t hdr{};
    const uint32_t buf_cap = static_cast<uint32_t>(drain_exp_buf_.size());
    while (telemetry_.pop(hdr, drain_exp_buf_.data(), drain_cnt_buf_.data(), buf_cap,
                          drain_tok_buf_, TELEMETRY_MARKOV_SLAB_ELEMS)) {
        drained_any = true;
        n_telemetry_events_.fetch_add(1, std::memory_order_relaxed);
        const uint64_t now = tsc_now();

        if (hdr.kind == TELEMETRY_LAYER_IDS) {
            if (hdr.tsc_a > 0 && now >= hdr.tsc_a) {
                const double lag_ns = static_cast<double>(tsc_delta_ns(now - hdr.tsc_a));
                const double prev = telemetry_lag_ema_ns_.load(std::memory_order_relaxed);
                telemetry_lag_ema_ns_.store(prev == 0.0 ? lag_ns : (prev * 0.9 + lag_ns * 0.1),
                                            std::memory_order_relaxed);
            }
            stats_.record_layer_batch(hdr.layer, hdr.n_t,
                                      drain_exp_buf_.data(), drain_cnt_buf_.data(),
                                      hdr.n_active);
            if (ids_dump_fp_) {
                const uint16_t n_act = (hdr.n_active <= buf_cap)
                    ? hdr.n_active : static_cast<uint16_t>(buf_cap);
                const uint32_t dump_mk_elems = static_cast<uint32_t>(hdr.markov_n_tok) * static_cast<uint32_t>(hdr.markov_k);
                const bool has_mk = (dump_mk_elems > 0 && dump_mk_elems <= TELEMETRY_MARKOV_SLAB_ELEMS);
                struct {
                    uint32_t batch_seq;
                    uint32_t n_t;
                    uint16_t layer;
                    uint16_t n_active;
                    uint16_t markov_n_tok;
                    uint16_t markov_k;
                } rec = {
                    hdr.batch_seq,
                    hdr.n_t,
                    static_cast<uint16_t>(hdr.layer),
                    n_act,
                    static_cast<uint16_t>(has_mk ? hdr.markov_n_tok : 0),
                    static_cast<uint16_t>(has_mk ? hdr.markov_k : 0)
                };
                std::fwrite(&rec, sizeof(rec), 1, ids_dump_fp_);
                if (n_act > 0) {
                    std::fwrite(drain_exp_buf_.data(), sizeof(uint16_t), n_act, ids_dump_fp_);
                    std::fwrite(drain_cnt_buf_.data(), sizeof(uint16_t), n_act, ids_dump_fp_);
                }
                if (has_mk) {
                    std::fwrite(drain_tok_buf_, sizeof(uint16_t), dump_mk_elems, ids_dump_fp_);
                }
                if ((++ids_dump_records_ & 255u) == 0u) {
                    std::fflush(ids_dump_fp_);
                }
            }
            // Advance global token counter once per ubatch (not once per layer)
            if (!has_token_batch_seq_ || hdr.batch_seq != last_token_batch_seq_) {
                has_token_batch_seq_ = true;
                last_token_batch_seq_ = hdr.batch_seq;
                stats_.notify_tokens_generated(hdr.n_t);
            }
            // Account prefetch hits across all tiers of this layer's group (VRAM + RAM/LLC)
            const uint32_t cur_gidx = group_of(hdr.layer);
            if (cur_gidx < group_tiers_.size()) {
                for (uint32_t pool_id : group_tiers_[cur_gidx]) {
                    for (uint16_t i = 0; i < hdr.n_active; ++i) {
                        const uint32_t s = dir_->find(hdr.layer, drain_exp_buf_[i], pool_id);
                        if (s != SLOT_UNASSIGNED && s < prefetched_slot_.size() && prefetched_slot_[s]) {
                            prefetched_slot_[s] = 0;
                            n_prefetch_hits_.fetch_add(1, std::memory_order_relaxed);
                            ++prefetch_win_hits_;
                            update_prefetch_guardrail();
                        }
                    }
                }
            }
            // Online per-token cross-layer Markov update for ANY batch size (decode, verify, prefill)
            if (prev_layer_valid_ && prev_batch_seq_ == hdr.batch_seq &&
                hdr.layer == prev_layer_ + 1) {
                if (hdr.markov_n_tok > 0 && hdr.markov_k > 0 &&
                    hdr.markov_n_tok == prev_markov_n_tok_ && hdr.markov_k == prev_markov_k_) {
                    const uint32_t mk_k = hdr.markov_k;
                    for (uint16_t ti = 0; ti < hdr.markov_n_tok; ++ti) {
                        stats_.record_cross_layer(hdr.layer,
                                                  prev_tok_buf_ + static_cast<size_t>(ti) * mk_k, mk_k,
                                                  drain_tok_buf_ + static_cast<size_t>(ti) * mk_k, mk_k);
                    }
                } else if (hdr.n_t == 1) {
                    stats_.record_cross_layer(hdr.layer,
                                              prev_layer_exp_buf_.data(), prev_layer_n_active_,
                                              drain_exp_buf_.data(), hdr.n_active);
                }
            }
            const uint16_t n_copy = (hdr.n_active <= buf_cap)
                ? hdr.n_active : static_cast<uint16_t>(buf_cap);
            if (n_copy > 0) {
                std::memcpy(prev_layer_exp_buf_.data(), drain_exp_buf_.data(),
                            static_cast<size_t>(n_copy) * sizeof(uint16_t));
            }
            prev_layer_n_active_ = n_copy;
            const uint32_t mk_elems = static_cast<uint32_t>(hdr.markov_n_tok) * static_cast<uint32_t>(hdr.markov_k);
            if (mk_elems > 0 && mk_elems <= TELEMETRY_MARKOV_SLAB_ELEMS) {
                std::memcpy(prev_tok_buf_, drain_tok_buf_, static_cast<size_t>(mk_elems) * sizeof(uint16_t));
                prev_markov_n_tok_ = hdr.markov_n_tok;
                prev_markov_k_ = hdr.markov_k;
            } else {
                prev_markov_n_tok_ = 0;
                prev_markov_k_ = 0;
            }
            prev_layer_ = hdr.layer;
            prev_batch_seq_ = hdr.batch_seq;
            prev_layer_valid_ = true;

            last_pf_layer_ = hdr.layer;
            last_pf_nt_ = hdr.n_t;
            last_pf_tel_tsc_ = now;
            has_last_pf_ctx_ = true;
            // Reactive hit-driven RAM->VRAM promotion + proactive cross-layer prefetch
            path_a_moves_this_layer_ = 0;
            maybe_promote_reactive(hdr.layer, hdr.n_t, drain_exp_buf_.data(), n_copy);
            maybe_prefetch_ahead(hdr.layer, hdr.n_t, drain_exp_buf_.data(), n_copy);
        } else if (hdr.kind == TELEMETRY_LAYER_TIMING) {
            if (hdr.tsc_b >= hdr.tsc_a && hdr.tsc_c >= hdr.tsc_b) {
                const double pin_ns = static_cast<double>(tsc_delta_ns(hdr.tsc_b - hdr.tsc_a));
                const double cmp_ns = static_cast<double>(tsc_delta_ns(hdr.tsc_c - hdr.tsc_b));
                t_layer_last_ns_ = (t_layer_last_ns_ == 0.0) ? cmp_ns : (t_layer_last_ns_ * 0.8 + cmp_ns * 0.2);
                if (hdr.n_t <= 1) {
                    const double p_cmp = decode_compute_ema_ns_.load(std::memory_order_relaxed);
                    decode_compute_ema_ns_.store(p_cmp == 0.0 ? cmp_ns : (p_cmp * 0.9 + cmp_ns * 0.1),
                                                 std::memory_order_relaxed);
                    const double p_wait = decode_pin_wait_ema_ns_.load(std::memory_order_relaxed);
                    decode_pin_wait_ema_ns_.store(p_wait == 0.0 ? pin_ns : (p_wait * 0.9 + pin_ns * 0.1),
                                                  std::memory_order_relaxed);
                    t_layer_f1_ns_ = (t_layer_f1_ns_ == 0.0) ? cmp_ns : (t_layer_f1_ns_ * 0.85 + cmp_ns * 0.15);
                } else {
                    const double p_pre = prefill_compute_ema_ns_.load(std::memory_order_relaxed);
                    prefill_compute_ema_ns_.store(p_pre == 0.0 ? cmp_ns : (p_pre * 0.9 + cmp_ns * 0.1),
                                                  std::memory_order_relaxed);
                    if (t_layer_f1_ns_ > 0.0) {
                        const double v_samp = std::max(0.0, (cmp_ns - t_layer_f1_ns_) / static_cast<double>(hdr.n_t - 1));
                        t_layer_v_ns_ = (t_layer_v_ns_ == 0.0) ? v_samp : (t_layer_v_ns_ * 0.85 + v_samp * 0.15);
                    } else {
                        const double v_samp = cmp_ns / static_cast<double>(hdr.n_t);
                        t_layer_v_ns_ = (t_layer_v_ns_ == 0.0) ? v_samp : (t_layer_v_ns_ * 0.85 + v_samp * 0.15);
                    }
                }
            }
        }
    }
    return drained_any;
}

void expert_scheduler::update_prefetch_guardrail() {
    const uint32_t total = prefetch_win_hits_ + prefetch_win_wasted_;
    if (total < 64) return;
    const double waste_rate = static_cast<double>(prefetch_win_wasted_) / static_cast<double>(total);
    uint32_t b = prefetch_budget_.load(std::memory_order_relaxed);
    if (waste_rate > 0.65 && b > 1) {
        prefetch_budget_.store(b - 1, std::memory_order_relaxed);
    } else if (waste_rate < 0.25 && b < prefetch_max_budget_) {
        prefetch_budget_.store(b + 1, std::memory_order_relaxed);
    }
    if (waste_rate > 0.50) {
        ssd_pf_min_prob_ = std::min(0.75, ssd_pf_min_prob_ + 0.05);
    } else if (waste_rate < 0.25) {
        ssd_pf_min_prob_ = std::max(0.15, ssd_pf_min_prob_ - 0.03);
    }
    prefetch_win_hits_ = 0;
    prefetch_win_wasted_ = 0;
}

double expert_scheduler::estimate_layer_prior_ns(uint32_t n_t) const {
    const uint32_t B = std::max<uint32_t>(1u, n_t);
    const double t_dense = (t_layer_f1_ns_ > 0.0) ? t_layer_f1_ns_ : 500'000.0;
    if (!topo_ || topo_->n_expert == 0) return std::max(t_dense, 5'000'000.0);

    const uint32_t n_exp_used = std::max<uint32_t>(1u, topo_->n_expert_used);
    const uint32_t e_act = std::min<uint32_t>(topo_->n_expert, B * n_exp_used);
    const double avg_tok = std::max(1.0,
        static_cast<double>(B * n_exp_used) / static_cast<double>(std::max<uint32_t>(1u, e_act)));

    double avg_exp_mb = 0.0;
    uint32_t n_grp = 0;
    for (uint32_t g = 0; g < topo_->groups.size(); ++g) {
        const double mb = group_expert_mb(g);
        if (mb > 0.0) { avg_exp_mb += mb; ++n_grp; }
    }
    const double exp_mb = (n_grp > 0) ? (avg_exp_mb / static_cast<double>(n_grp)) : 2.0;

    std::string dev_name;
    for (const auto& sp : subpools_) {
        if (sp.pool != 0) {
            dev_name = pool_device_name(sp.pool);
            if (!dev_name.empty()) break;
        }
    }

    const double t_cpu_exp = hw_profile_store::instance().predict_expert_ns("CPU", exp_mb, avg_tok);
    if (dev_name.empty()) {
        return t_dense + static_cast<double>(e_act) * t_cpu_exp;
    }
    const double t_dev_exp = hw_profile_store::instance().predict_expert_ns(dev_name, exp_mb, avg_tok);
    const double r_star = hw_profile_store::instance().optimal_dev_work_share(
        dev_name, exp_mb, avg_tok, e_act);
    const double n_gpu = std::round(r_star * static_cast<double>(e_act));
    const double n_cpu = std::max(0.0, static_cast<double>(e_act) - n_gpu);
    const double t_moe = std::max(n_gpu * t_dev_exp, n_cpu * t_cpu_exp);
    return t_dense + t_moe;
}

double expert_scheduler::estimate_layer_ns(uint32_t n_t) const {
    const uint32_t B = std::max<uint32_t>(1u, n_t);
    const double b = static_cast<double>(B);
    if (B >= 16u) {
        // Feedforward prior eliminates Decode -> Prefill EMA lag immediately on layer 0.
        const double t_prior = estimate_layer_prior_ns(B);
        if (t_layer_v_ns_ > 0.0) {
            const double t_obs = ((t_layer_f1_ns_ > 0.0) ? t_layer_f1_ns_ : 0.0) + t_layer_v_ns_ * (b - 1.0);
            return std::max(0.5 * t_prior, 0.5 * t_obs + 0.5 * t_prior);
        }
        return t_prior;
    }
    if (t_layer_f1_ns_ > 0.0) {
        return t_layer_f1_ns_ + t_layer_v_ns_ * (b - 1.0);
    }
    if (t_layer_last_ns_ > 0.0) return t_layer_last_ns_;
    return estimate_layer_prior_ns(B);
}

void expert_scheduler::record_ssd_completion(uint64_t dio_ns, uint32_t bytes, bool is_prefetch) {
    const double lat = static_cast<double>(dio_ns);
    const uint32_t inflight = dio_in_flight_.load(std::memory_order_relaxed);
    const uint32_t pf_cap_now = ssd_pf_cap_.load(std::memory_order_relaxed);
    // Do not let giant demand-miss bursts (e.g. 100+ prefill misses queued at once)
    // pollute the prefetch BBR latency EMA or collapse ssd_pf_cap_.
    const bool demand_burst = (!is_prefetch && inflight > std::max<uint32_t>(pf_cap_now + 4u, 16u));
    double new_ema = ssd_lat_ema_ns_.load(std::memory_order_relaxed);
    if (!demand_burst) {
        new_ema = (new_ema == 0.0) ? lat : (new_ema * 0.85 + lat * 0.15);
        ssd_lat_ema_ns_.store(new_ema, std::memory_order_relaxed);
    }

    double base = ssd_lat_base_ns_.load(std::memory_order_relaxed);
    if (base == 0.0) {
        base = lat;
    } else if (lat < base) {
        base = base * 0.8 + lat * 0.2;
    } else if (inflight <= 2) {
        base = base * 0.95 + lat * 0.05;
    } else if (!demand_burst && new_ema > 0.0) {
        base = std::min(new_ema, base * 1.001);
    }
    ssd_lat_base_ns_.store(base, std::memory_order_relaxed);

    const uint64_t now = tsc_now();
    if (ssd_win_start_tsc_ == 0) ssd_win_start_tsc_ = now;
    ssd_win_bytes_ += bytes;
    ++ssd_win_done_;
    const uint64_t dt_ns = (now > ssd_win_start_tsc_) ? tsc_delta_ns(now - ssd_win_start_tsc_) : 0;
    if (dt_ns >= 100'000'000ULL) {
        if (dt_ns > 0 && ssd_win_bytes_ > 0) {
            const double gbps = static_cast<double>(ssd_win_bytes_) / static_cast<double>(dt_ns);
            const double prev_bw = ssd_bw_gbps_.load(std::memory_order_relaxed);
            ssd_bw_gbps_.store(prev_bw == 0.0 ? gbps : (prev_bw * 0.7 + gbps * 0.3),
                               std::memory_order_relaxed);
        }
        ssd_win_start_tsc_ = now;
        ssd_win_bytes_ = 0;
        ssd_win_done_ = 0;
    }

    if (!demand_burst) {
        ++ssd_knee_samples_;
        if (ssd_knee_samples_ >= 16) {
            ssd_knee_samples_ = 0;
            update_ssd_prefetch_cap();
        }
    }
}

void expert_scheduler::update_ssd_prefetch_cap() {
    const double base = ssd_lat_base_ns_.load(std::memory_order_relaxed);
    const double cur  = ssd_lat_ema_ns_.load(std::memory_order_relaxed);
    if (base <= 0.0 || cur <= 0.0) return;
    const double ratio = cur / base;
    uint32_t cap = ssd_pf_cap_.load(std::memory_order_relaxed);
    if (ratio < 1.35) {
        cap = std::min<uint32_t>(ssd_pf_max_cap_, cap + 2u);
    } else if (ratio > 1.80) {
        cap = (cap > 4u) ? (cap - 2u) : 2u;
    }
    ssd_pf_cap_.store(cap, std::memory_order_relaxed);
}

bool expert_scheduler::promote_expert_nine(uint32_t layer, uint32_t expert, uint32_t dst_pool,
                                           uint32_t protect_layer, double min_cand_val,
                                           double admit_margin) {
    const uint32_t gidx = group_of(layer);
    if (gidx == static_cast<uint32_t>(-1)) return false;
    const expert_state dst_st = dir_->state(layer, expert, dst_pool);
    if (dst_st == EXPERT_READY || dst_st == EXPERT_LOADING || dst_st == EXPERT_MOVING_IN) {
        return false;
    }
    // Find a READY lower-tier replica to promote from
    uint32_t src_pool = UINT32_MAX;
    uint32_t src_slot = SLOT_UNASSIGNED;
    for (uint32_t lp = next_tier_pool(gidx, dst_pool); lp != UINT32_MAX; lp = next_tier_pool(gidx, lp)) {
        const uint32_t s = dir_->find(layer, expert, lp);
        if (s != SLOT_UNASSIGNED) {
            src_pool = lp;
            src_slot = s;
            break;
        }
    }
    if (src_slot == SLOT_UNASSIGNED) return false;

    const int32_t dst_slot = alloc_or_evict(layer, expert, dst_pool, protect_layer, min_cand_val, admit_margin);
    if (dst_slot < 0) return false;

    if (submit_move(layer, expert, src_pool, src_slot, dst_pool, static_cast<uint32_t>(dst_slot),
                    /*keep_src=*/true, /*high_priority=*/false)) {
        dir_->transition(layer, expert, dst_pool, EXPERT_MOVING_IN, static_cast<uint32_t>(dst_slot));
        if (static_cast<size_t>(dst_slot) < prefetched_slot_.size()) {
            prefetched_slot_[dst_slot] = 1;
        }
        n_prefetch_issued_.fetch_add(1, std::memory_order_relaxed);
        SCHED_DIAG("expert_scheduler: NINE prefetch L" << layer << " E" << expert
                  << " pool " << src_pool << " -> " << dst_pool << " slot " << dst_slot);
        return true;
    }
    dir_->transition(layer, expert, dst_pool, EXPERT_ABSENT, SLOT_UNASSIGNED);
    slots_[dst_slot].release_to_empty();
    return false;
}

void expert_scheduler::maybe_promote_reactive(uint32_t layer, uint32_t n_t,
                                              const uint16_t* experts, uint16_t n_active) {
    if (!prefetch_enabled_.load(std::memory_order_relaxed)) return;
    if (active_present_ || !topo_ || !experts || n_active == 0) return;
    const uint32_t gidx = group_of(layer);
    if (gidx >= group_tiers_.size() || group_tiers_[gidx].size() < 2) return;

    const uint32_t B = std::max<uint32_t>(1u, n_t);
    const uint8_t regime = (B >= 16u) ? 1u : 0u;
    last_regime_.store(regime, std::memory_order_relaxed);

    const uint32_t dst_pool = group_tiers_[gidx][0];
    const auto& bbr = bbr_state_[regime];
    const uint32_t MAX_REACTIVE_IF = policy_cfg_.bbr_promo_cc
        ? bbr.max_if
        : ((regime != 0u) ? compute_move_pipeline_cap(1u) : policy_cfg_.promo_max_if);
    const uint32_t total_if = moves_in_flight_.load(std::memory_order_relaxed);
    const uint32_t d2h_if = d2h_moves_in_flight_.load(std::memory_order_relaxed);
    const uint32_t cur_if = (total_if > d2h_if) ? (total_if - d2h_if) : 0u;
    if (MAX_REACTIVE_IF == 0u || cur_if >= MAX_REACTIVE_IF) {
        maybe_clean_copy_vram(layer, B);
        return;
    }

    const double exp_mb = group_expert_mb(gidx);
    const uint32_t n_exp_used = std::max<uint32_t>(1u, topo_->n_expert_used);
    const uint32_t expected_active = std::min<uint32_t>(topo_->n_expert, B * n_exp_used);
    const double avg_tok_per_exp = std::max(1.0,
        static_cast<double>(B * n_exp_used) / static_cast<double>(std::max<uint32_t>(1u, expected_active)));
    const std::string dev_name = pool_device_name(dst_pool);
    const bool dev_faster = hw_profile_store::instance().is_dev_faster_than_cpu(dev_name, exp_mb, avg_tok_per_exp);
    if (!dev_faster && !pool_has_free_slot(gidx, dst_pool)) return;

    const uint32_t per_layer_cap = (regime != 0u) ? 8u : 4u;
    const uint32_t k_lim = std::min<uint32_t>(per_layer_cap, MAX_REACTIVE_IF - cur_if);
    if (k_lim == 0u) return;

    uint32_t top_e[8];
    double   top_s[8];
    uint32_t n_cand = 0;

    for (uint16_t i = 0; i < n_active; ++i) {
        const uint32_t e = experts[i];
        if (e >= topo_->n_expert) continue;
        const expert_state dst_st = dir_->state(layer, e, dst_pool);
        if (dst_st == EXPERT_READY || dst_st == EXPERT_LOADING || dst_st == EXPERT_MOVING_IN) continue;
        bool in_lower = false;
        for (uint32_t lp = next_tier_pool(gidx, dst_pool); lp != UINT32_MAX; lp = next_tier_pool(gidx, lp)) {
            if (dir_->find(layer, e, lp) != SLOT_UNASSIGNED) { in_lower = true; break; }
        }
        if (!in_lower) continue;

        const double score = stats_.get_lfu_score(layer, e);
        if ((score <= 0.0 || score < policy_cfg_.promo_min_lfu) && dev_faster) continue;

        if (n_cand < k_lim) {
            uint32_t pos = n_cand++;
            while (pos > 0 && score > top_s[pos - 1]) {
                top_s[pos] = top_s[pos - 1];
                top_e[pos] = top_e[pos - 1];
                --pos;
            }
            top_s[pos] = score;
            top_e[pos] = e;
        } else if (score > top_s[k_lim - 1]) {
            uint32_t pos = k_lim - 1;
            while (pos > 0 && score > top_s[pos - 1]) {
                top_s[pos] = top_s[pos - 1];
                top_e[pos] = top_e[pos - 1];
                --pos;
            }
            top_s[pos] = score;
            top_e[pos] = e;
        }
    }

    const uint32_t protect_L = (topo_->groups[gidx].layers.size() > 1)
        ? ((layer + 1u) % topo_->n_layer)
        : UINT32_MAX;
    for (uint32_t i = 0; i < n_cand; ++i) {
        const uint32_t tot_now = moves_in_flight_.load(std::memory_order_relaxed);
        const uint32_t d2h_now = d2h_moves_in_flight_.load(std::memory_order_relaxed);
        const uint32_t h2d_now = (tot_now > d2h_now) ? (tot_now - d2h_now) : 0u;
        if (h2d_now >= MAX_REACTIVE_IF) break;
        const double min_val = dev_faster ? top_s[i] : 0.0;
        const double margin = policy_cfg_.bbr_promo_cc ? bbr.admit_margin : policy_cfg_.promo_admit_margin;
        if (!promote_expert_nine(layer, top_e[i], dst_pool, protect_L, min_val, margin)) {
            continue;
        }
        ++path_a_moves_this_layer_;
    }
    maybe_clean_copy_vram(layer, B);
}

void expert_scheduler::maybe_clean_copy_vram(uint32_t cur_layer, uint32_t n_t) {
    // Pause preventive clean-copy D2H during prefill (B >= 16) so PCIe stays 100% dedicated to H2D.
    if (n_t >= 16u || policy_cfg_.vram_clean_cushion == 0u || active_present_ || !topo_) return;
    const uint32_t gidx = group_of(cur_layer);
    if (gidx >= group_tiers_.size() || group_tiers_[gidx].size() < 2) return;
    const uint32_t vram_pool = group_tiers_[gidx][0];
    const uint32_t lower_pool = next_tier_pool(gidx, vram_pool);
    if (lower_pool == UINT32_MAX) return;

    // Only proactively back up VRAM sole copies when RAM has headroom / low capacity pressure.
    if (policy_cfg_.adaptive_pressure && group_capacity_pressure(gidx) >= 0.20) return;
    if (!pool_has_free_slot(gidx, lower_pool)) return;

    const uint32_t max_if = compute_move_pipeline_cap();
    const uint32_t d2h_cap = std::max<uint32_t>(1u, max_if / 3u);
    const uint32_t cur_d2h = d2h_moves_in_flight_.load(std::memory_order_relaxed);
    if (cur_d2h >= d2h_cap) return;

    uint32_t vram_slots = 0;
    uint32_t free_vram = 0;
    for (const auto& sp : subpools_) {
        if (sp.group != gidx || sp.pool != vram_pool) continue;
        vram_slots += sp.active_slots;
        for (uint32_t s = sp.slot_begin; s < sp.slot_begin + sp.active_slots; ++s) {
            if (slot_word_state(slots_[s].load()) == SLOT_EMPTY) ++free_vram;
        }
    }
    if (vram_slots == 0) return;
    const uint32_t target_cushion = std::min<uint32_t>(
        16u, std::min<uint32_t>(policy_cfg_.vram_clean_cushion, std::max<uint32_t>(1u, vram_slots / 4u)));
    if (free_vram >= target_cushion) return;

    const std::vector<uint32_t>& g_layers = topo_->groups[gidx].layers;
    const uint32_t n_g_layers = static_cast<uint32_t>(g_layers.size());
    uint32_t pos = 0;
    for (; pos < n_g_layers; ++pos) if (g_layers[pos] == cur_layer) break;
    if (pos == n_g_layers) return;
    const uint32_t next_layer = (cur_layer + 1u) % topo_->n_layer;
    const uint64_t cur_tok = token_.load(std::memory_order_relaxed);
    stats_.snapshot_lfu_scores(lfu_snap_);

    // Track the target_cushion coldest unpinned VRAM experts (by base eviction score)
    // so hot R2V replicas never mask cold VRAM sole copies that alloc_or_evict will pick next.
    struct cand_t { uint32_t layer; uint32_t expert; uint32_t slot; double score; bool has_lower; };
    cand_t coldest[16];
    uint32_t n_cold = 0;
    const uint32_t max_emit = std::min<uint32_t>(4u, d2h_cap - cur_d2h);

    for (uint32_t u_pos = 0; u_pos < n_g_layers; ++u_pos) {
        const uint32_t L_u = g_layers[u_pos];
        if (L_u == cur_layer || L_u == next_layer) continue;
        uint32_t d_mod = (u_pos + n_g_layers - pos) % n_g_layers;
        if (d_mod == 0) d_mod = n_g_layers;
        const double d_den = policy_cfg_.vram_use_dmod
            ? std::max(1.0, std::pow(static_cast<double>(d_mod), policy_cfg_.vram_dmod_pow))
            : 1.0;
        for (uint32_t e = 0; e < topo_->n_expert; ++e) {
            const uint32_t s = dir_->find(L_u, e, vram_pool);
            if (s == SLOT_UNASSIGNED) continue;
            const uint64_t w = slots_[s].load();
            if (slot_word_state(w) != SLOT_READY || slot_word_refcount(w) != 0) continue;
            bool has_lower = false;
            for (uint32_t lp = lower_pool; lp != UINT32_MAX; lp = next_tier_pool(gidx, lp)) {
                const expert_state lst = dir_->state(L_u, e, lp);
                if (lst == EXPERT_READY || lst == EXPERT_LOADING || lst == EXPERT_MOVING_IN) {
                    has_lower = true;
                    break;
                }
            }
            const size_t idx = static_cast<size_t>(L_u) * topo_->n_expert + e;
            const double lfu = (idx < lfu_snap_.size()) ? lfu_snap_[idx] : 0.0;
            const uint64_t last = dir_->last_used(L_u, e);
            const uint64_t recency = (cur_tok > last) ? (cur_tok - last) : 0;
            const double sc = (lfu + 1e-6 / (1.0 + static_cast<double>(recency))) / d_den;
            if (n_cold < target_cushion) {
                uint32_t k = n_cold++;
                while (k > 0 && sc < coldest[k - 1].score) {
                    coldest[k] = coldest[k - 1];
                    --k;
                }
                coldest[k] = { L_u, e, s, sc, has_lower };
            } else if (sc < coldest[target_cushion - 1].score) {
                uint32_t k = target_cushion - 1;
                while (k > 0 && sc < coldest[k - 1].score) {
                    coldest[k] = coldest[k - 1];
                    --k;
                }
                coldest[k] = { L_u, e, s, sc, has_lower };
            }
        }
    }

    uint32_t cold_clean = 0;
    for (uint32_t i = 0; i < n_cold; ++i) {
        if (coldest[i].has_lower) ++cold_clean;
    }
    const uint32_t cushion_now = free_vram + cold_clean;
    if (cushion_now >= target_cushion) return;
    uint32_t emitted = 0;
    const uint32_t need = std::min<uint32_t>(max_emit, target_cushion - cushion_now);
    for (uint32_t i = 0; i < n_cold && emitted < need; ++i) {
        if (coldest[i].has_lower) continue;
        const int32_t dst = alloc_free_slot_only(coldest[i].layer, coldest[i].expert, lower_pool);
        if (dst < 0) break; // RAM has no free slots left; stop without evicting any sole RAM expert
        if (submit_move(coldest[i].layer, coldest[i].expert, vram_pool, coldest[i].slot,
                        lower_pool, static_cast<uint32_t>(dst),
                        /*keep_src=*/true, /*high_priority=*/false)) {
            dir_->transition(coldest[i].layer, coldest[i].expert, lower_pool,
                             EXPERT_MOVING_IN, static_cast<uint32_t>(dst));
            n_vram_clean_copies_.fetch_add(1, std::memory_order_relaxed);
            ++emitted;
        } else {
            dir_->transition(coldest[i].layer, coldest[i].expert, lower_pool, EXPERT_ABSENT, SLOT_UNASSIGNED);
            slots_[dst].release_to_empty();
        }
    }
}

void expert_scheduler::maybe_prefetch_ahead(uint32_t cur_layer, uint32_t n_t,
                                            const uint16_t* cur_experts, uint16_t n_cur) {
    if (!prefetch_enabled_.load(std::memory_order_relaxed)) return;
    if (!topo_ || topo_->n_layer < 2) return;

    const uint32_t B = std::max<uint32_t>(1u, n_t);
    const uint32_t total_dio_if_pre = dio_in_flight_.load(std::memory_order_relaxed);
    // Obey the BBR-adapted ssd_pf_cap_ for both decode and prefill so speculative
    // prefetch does not saturate DRAM-less NVMe queues and HoL-block demand misses.
    const uint32_t pf_cap = ssd_pf_cap_.load(std::memory_order_relaxed);
    const double t_layer_ns = std::max(100'000.0, estimate_layer_ns(B));
    const double t_ssd_raw  = ssd_lat_ema_ns_.load(std::memory_order_relaxed);
    const double t_ssd_ns   = (t_ssd_raw > 0.0) ? t_ssd_raw : 10'000'000.0;
    const uint32_t d_max_cap = std::max<uint32_t>(1u, std::min<uint32_t>(6u, topo_->n_layer / 4u));
    const double bw_gbps = ssd_bw_gbps_.load(std::memory_order_relaxed);
    double t_drain_ns = t_ssd_ns;
    if (bw_gbps > 0.05 && total_dio_if_pre > 0u) {
        const uint32_t next_g = group_of((cur_layer + 1u) % topo_->n_layer);
        const double exp_bytes = (next_g < group_tiers_.size())
            ? (group_expert_mb(next_g) * 1024.0 * 1024.0)
            : (2.0 * 1024.0 * 1024.0);
        const double queue_ns = static_cast<double>(total_dio_if_pre + 1u) * exp_bytes / bw_gbps;
        t_drain_ns = std::max(t_ssd_ns, queue_ns);
    }
    const uint32_t d_time    = static_cast<uint32_t>(std::ceil(t_drain_ns / t_layer_ns));
    const uint32_t D_ssd     = std::max<uint32_t>(1u, std::min<uint32_t>(d_time, d_max_cap));
    ssd_pf_horizon_.store(D_ssd, std::memory_order_relaxed);

    const double uniform_p = static_cast<double>(std::max<uint32_t>(1u, topo_->n_expert_used))
                           / static_cast<double>(std::max<uint32_t>(1u, topo_->n_expert));

    // Path A: hardware-profiled load-balanced RAM -> VRAM promotion across d = 1..D_dma.
    // Path A: decoupled 3-knob control:
    //  1) max_move_if (<= 8): instant in-flight queue depth for 64 MiB bounce ring.
    //  2) layer_move_cap: cumulative per-layer move budget = min(time_cap, space_cap),
    //     independent of max_move_if, allowing SSD->RAM->VRAM chaining across active_present_
    //     and refill_prefetch() without DDR4/VRAM thrashing.
    //  3) D_dma = 1 when vram_slots < 2 * layer_move_cap to protect L+1 from self-eviction.
    const uint8_t regime = (B >= 16u) ? 1u : 0u;
    last_regime_.store(regime, std::memory_order_relaxed);
    // Gate Path A only when active_present_ is waiting on device DMA (not SSD-only DIO),
    // allowing PCIe RAM->VRAM promotions to overlap with SSD loads.
    if (!active_waiting_for_dma()) {
        const uint32_t next_layer_1 = (cur_layer + 1) % topo_->n_layer;
        const uint32_t gidx_1 = group_of(next_layer_1);
        if (gidx_1 < group_tiers_.size() && group_tiers_[gidx_1].size() >= 2) {
            const uint32_t dst_pool_1 = group_tiers_[gidx_1][0];
            const uint32_t vram_slots = pool_slot_count(gidx_1, dst_pool_1);
            const double   exp_mb     = group_expert_mb(gidx_1);
            const uint32_t n_exp_used = std::max<uint32_t>(1u, topo_->n_expert_used);
            const uint32_t expected_active = std::min<uint32_t>(topo_->n_expert, B * n_exp_used);
            const double   avg_tok_per_exp = std::max(1.0,
                static_cast<double>(B * n_exp_used) / static_cast<double>(std::max<uint32_t>(1u, expected_active)));

            const std::string dev_name = pool_device_name(dst_pool_1);
            const double r_gpu = hw_profile_store::instance().optimal_dev_work_share(
                dev_name, exp_mb, avg_tok_per_exp, expected_active);
            const bool dev_faster = hw_profile_store::instance().is_dev_faster_than_cpu(
                dev_name, exp_mb, avg_tok_per_exp);
            const double t_dma_raw = dma_lat_ema_ns_.load(std::memory_order_relaxed);
            const double t_dma_ns  = (t_dma_raw > 0.0) ? t_dma_raw
                : hw_profile_store::instance().predict_dma_ns(dev_name, exp_mb);
            const double t_dev_exp = hw_profile_store::instance().predict_expert_ns(dev_name, exp_mb, avg_tok_per_exp);
            const double t_cpu_exp = hw_profile_store::instance().predict_expert_ns("CPU", exp_mb, avg_tok_per_exp);
            // Natural promotion value penalty: scales smoothly by net compute gain over CPU
            // amortized against DMA cost. When GPU is slower than CPU (t_dev >= t_cpu),
            // promo_scale = 0.0 -> fills free VRAM slots once (expanding total cache capacity),
            // then never evicts/thrashes existing VRAM residents.
            // Long-horizon residency amortizes DMA across many reuses; when GPU is faster than
            // CPU, do not penalize promotion by single-use DMA cost.
            double promo_scale = 0.0;
            if (t_cpu_exp > t_dev_exp && t_cpu_exp > 0.0) {
                promo_scale = 1.0;
            }
            // Keep single-layer GPU work well below Windows WDDM 2s TDR timeout
            // (<= 350 ms) and below CPU's layer window when the GPU is slower than CPU.
            const double tdr_budget_ns = dev_faster ? 600'000'000.0 : std::min(350'000'000.0, 0.55 * t_layer_ns);
            const uint32_t tdr_exp_cap = (t_dev_exp > 0.0)
                ? static_cast<uint32_t>(std::floor(tdr_budget_ns / t_dev_exp))
                : vram_slots;
            // During prefill (B >= 16), target the compute-balanced GPU share r*_gpu(B)
            // instead of hardcoding 1.0, preventing VRAM self-eviction thrashing.
            const double eff_r_gpu = dev_faster
                ? ((B >= 16u) ? r_gpu : 1.0)
                : ((t_dev_exp > 0.0) ? (r_gpu * (t_dev_exp / (t_dev_exp + t_dma_ns))) : r_gpu);
            const uint32_t target_gpu_exp = (eff_r_gpu > 0.0)
                ? std::min<uint32_t>(std::min<uint32_t>(vram_slots, tdr_exp_cap),
                    static_cast<uint32_t>(std::ceil(eff_r_gpu * static_cast<double>(expected_active))))
                : 0u;

            const auto& bbr = bbr_state_[regime];
            const uint32_t budget = prefetch_budget_.load(std::memory_order_relaxed);
            const uint32_t prefill_if_cap = policy_cfg_.bbr_promo_cc
                ? std::max<uint32_t>(4u, bbr.max_if)
                : compute_move_pipeline_cap(1u);
            const uint32_t max_move_if = (B >= 16u)
                ? (dev_faster ? prefill_if_cap : 2u)
                : std::max<uint32_t>(4u, std::min<uint32_t>(8u, prefetch_max_budget_));
            const double win_alpha = policy_cfg_.bbr_promo_cc ? bbr.window_alpha : 0.45;
            const uint32_t time_cap = static_cast<uint32_t>(
                std::floor((win_alpha * t_layer_ns) / std::max(100'000.0, t_dma_ns)));
            const uint32_t space_cap = std::min<uint32_t>(
                target_gpu_exp, std::max<uint32_t>(1u, (vram_slots * 2u) / 3u));
            const uint32_t layer_move_cap = (target_gpu_exp == 0u)
                ? 0u
                : ((B >= 16u)
                    ? std::min<uint32_t>(space_cap, std::max<uint32_t>(dev_faster ? 4u : 1u, time_cap))
                    : std::min<uint32_t>(budget, space_cap));

            const uint32_t d_dma_time = static_cast<uint32_t>(
                std::ceil((static_cast<double>(std::max<uint32_t>(1u, layer_move_cap)) * t_dma_ns * 0.5) / t_layer_ns));
            const uint32_t d_dma_cap  = (vram_slots < 2u * std::max<uint32_t>(1u, layer_move_cap))
                ? 1u
                : std::max<uint32_t>(1u, std::min<uint32_t>(4u, vram_slots / std::max<uint32_t>(1u, layer_move_cap)));
            const uint32_t D_dma = std::max<uint32_t>(1u, std::min<uint32_t>(d_dma_time, d_dma_cap));

            const uint32_t cur_if = moves_in_flight_.load(std::memory_order_relaxed);
            if (budget > 0 && layer_move_cap > 0 && path_a_moves_this_layer_ < layer_move_cap && cur_if < max_move_if) {
                static constexpr uint32_t MAX_PF_BATCH = 64;
                const uint32_t rem_layer = layer_move_cap - path_a_moves_this_layer_;
                const uint32_t rem_if    = max_move_if - cur_if;
                const uint32_t k_lim = std::min<uint32_t>(MAX_PF_BATCH, std::min<uint32_t>(rem_layer, rem_if));

                for (uint32_t d = 1; d <= D_dma; ++d) {
                    if (moves_in_flight_.load(std::memory_order_relaxed) >= max_move_if) break;
                    const uint32_t L = (cur_layer + d) % topo_->n_layer;
                    const uint32_t gidx = group_of(L);
                    if (gidx >= group_tiers_.size() || group_tiers_[gidx].size() < 2) continue;
                    const uint32_t dst_pool = group_tiers_[gidx][0];
                    // During steady-state decode (B <= 8), avoid speculative Path A evictions when
                    // the pool is already full so reactive promotion drives working-set changes
                    // without PCIe/WDDM copy-queue contention.
                    if ((promo_scale <= 0.0 || B <= 8u) && !pool_has_free_slot(gidx, dst_pool)) continue;
                    const double dist_denom = std::pow(static_cast<double>(d), 0.50);

                    uint32_t top_e[MAX_PF_BATCH];
                    double   top_k[MAX_PF_BATCH];
                    double   top_w[MAX_PF_BATCH];
                    double   top_p[MAX_PF_BATCH];
                    uint32_t n_cand = 0;

                    double total_work = 0.0;
                    double gpu_work   = 0.0;

                    const uint32_t n_exp_L = topo_->n_expert_for_layer(L);
                    for (uint32_t e = 0; e < n_exp_L; ++e) {
                        double p_tok = (B <= 8 && d == 1 && n_cur > 0)
                            ? stats_.score_next_layer_markov(L, cur_experts, n_cur, e)
                            : stats_.get_combined_prob(L, e);
                        if (p_tok <= 0.0 && B >= 8) p_tok = uniform_p;
                        if (p_tok <= 0.0) continue;

                        const double p_use = (B == 1) ? p_tok
                            : (1.0 - std::pow(1.0 - std::min(p_tok, 0.999), static_cast<double>(B)));
                        // For large batches, rank by expected token hits (B * p_tok) to avoid
                        // p_use saturation at 1.0: offload heaviest experts when GPU is faster
                        // than CPU, or lighter active experts when GPU is slower so heavy
                        // hotspot experts stay on the faster CPU without creating a straggler.
                        const double w_e = (B >= 16) ? (static_cast<double>(B) * p_tok) : p_use;
                        total_work += w_e;

                        const expert_state dst_st = dir_->state(L, e, dst_pool);
                        if (dst_st == EXPERT_READY || dst_st == EXPERT_LOADING || dst_st == EXPERT_MOVING_IN) {
                            gpu_work += w_e;
                            continue;
                        }
                        if (!dev_faster && B >= 16 && p_use < 0.50) continue;
                        bool in_lower = false;
                        for (uint32_t lp = next_tier_pool(gidx, dst_pool); lp != UINT32_MAX; lp = next_tier_pool(gidx, lp)) {
                            if (dir_->find(L, e, lp) != SLOT_UNASSIGNED) { in_lower = true; break; }
                        }
                        if (!in_lower) continue;

                        const double rank_k = (!dev_faster && B >= 16) ? (1.0 / std::max(1e-6, w_e)) : w_e;
                        if (n_cand < k_lim) {
                            uint32_t pos = n_cand++;
                            while (pos > 0 && rank_k > top_k[pos - 1]) {
                                top_k[pos] = top_k[pos - 1];
                                top_w[pos] = top_w[pos - 1];
                                top_p[pos] = top_p[pos - 1];
                                top_e[pos] = top_e[pos - 1];
                                --pos;
                            }
                            top_k[pos] = rank_k;
                            top_w[pos] = w_e;
                            top_p[pos] = p_use;
                            top_e[pos] = e;
                        } else if (rank_k > top_k[k_lim - 1]) {
                            uint32_t pos = k_lim - 1;
                            while (pos > 0 && rank_k > top_k[pos - 1]) {
                                top_k[pos] = top_k[pos - 1];
                                top_w[pos] = top_w[pos - 1];
                                top_p[pos] = top_p[pos - 1];
                                top_e[pos] = top_e[pos - 1];
                                --pos;
                            }
                            top_k[pos] = rank_k;
                            top_w[pos] = w_e;
                            top_p[pos] = p_use;
                            top_e[pos] = e;
                        }
                    }

                    if (total_work <= 0.0) continue;
                    const double target_gpu_work = eff_r_gpu * total_work;
                    if (gpu_work >= target_gpu_work) continue; // layer already load-balanced

                    const uint32_t protect_L = active_present_ ? active_layer_ : ((d == 1) ? L : next_layer_1);
                    const double path_a_margin = (B >= 16u && policy_cfg_.bbr_promo_cc) ? bbr.admit_margin : 1.08;
                    for (uint32_t i = 0; i < n_cand; ++i) {
                        if (gpu_work >= target_gpu_work) break;
                        if (path_a_moves_this_layer_ >= layer_move_cap) break;
                        if (moves_in_flight_.load(std::memory_order_relaxed) >= max_move_if) break;
                        const double cand_lfu = stats_.get_lfu_score(L, top_e[i]);
                        const double cand_val = (cand_lfu > 0.0)
                            ? (cand_lfu * promo_scale)
                            : ((top_p[i] * promo_scale) / dist_denom);
                        if (!promote_expert_nine(L, top_e[i], dst_pool, protect_L, cand_val, path_a_margin)) {
                            continue;
                        }
                        ++path_a_moves_this_layer_;
                        gpu_work += top_w[i];
                    }
                }
            }
        }
    }

    // Demand misses preempt speculative SSD prefetch, EXCEPT during large-batch prefill's
    // tail-wait phase when all demand misses are already in flight and QD has drained.
    const bool tail_mode = active_present_ && (B >= 16) &&
                           !active_has_unsubmitted_absent() && (total_dio_if_pre < pf_cap);
    if (active_present_ && !tail_mode) return;

    // Path B: SSD -> LLC async DIO prefetch across d = 1..D_ssd
    if (dio_prefetch_in_flight_ >= pf_cap) return;
    if (load_free_.size() <= 8) return; // keep headroom for demand misses
    const uint32_t total_dio_if = dio_in_flight_.load(std::memory_order_relaxed);
    const double base_ns = ssd_lat_base_ns_.load(std::memory_order_relaxed);
    const double ssd_ratio = (base_ns > 0.0 && t_ssd_raw > 0.0) ? (t_ssd_raw / base_ns) : 1.0;
    // Only throttle on high ssd_ratio while DIO is actually busy; when the SSD queue
    // is completely idle (total_dio_if == 0), allow probing so a stale EMA cannot deadlock.
    if (total_dio_if > 0 && ssd_ratio > 1.80) return;
    const double eff_ratio = (total_dio_if == 0) ? 1.0 : ssd_ratio;

    // Opportunistic aggressiveness: relax admission margin & probability floor when
    // SSD lag is low (ratio < 1.35) or the destination pool still has free slots.
    const double admit_margin = (eff_ratio < 1.35) ? 1.08
                              : (eff_ratio > 1.55) ? 1.25 : 1.15;

    const uint32_t cap_headroom = (total_dio_if < pf_cap)
        ? std::min<uint32_t>(pf_cap - dio_prefetch_in_flight_, pf_cap - total_dio_if)
        : 0u;
    const uint32_t avail_slots = std::min<uint32_t>(
        cap_headroom,
        static_cast<uint32_t>(load_free_.size() - 8));
    if (avail_slots == 0) return;

    static constexpr uint32_t MAX_SSD_CAND = 64;
    const uint32_t k_max = std::min<uint32_t>(avail_slots, MAX_SSD_CAND);
    struct ssd_cand_t {
        uint32_t layer; uint32_t expert; uint32_t pool; double val;
        uint32_t shard; uint64_t off;
    };
    ssd_cand_t cands[MAX_SSD_CAND];
    uint32_t n_cands = 0;

    const double sole_cost = sole_miss_cost();
    const double k_used = static_cast<double>(std::max<uint32_t>(1u, topo_->n_expert_used));
    // Multi-hop Markov chain state for d = 1..3 (zero extra storage, reuses MRK1)
    static constexpr uint32_t CHAIN_K = 8;
    const uint32_t chain_limit = std::min<uint32_t>(CHAIN_K, std::max<uint32_t>(1u, topo_->n_expert_used));
    uint16_t chain_exp[CHAIN_K] = {};
    uint32_t chain_n = 0;
    for (uint32_t d = 1; d <= D_ssd; ++d) {
        const uint32_t L = (cur_layer + d) % topo_->n_layer;
        const uint32_t gidx = group_of(L);
        if (gidx >= group_tiers_.size() || group_tiers_[gidx].empty()) { chain_n = 0; continue; }
        const uint32_t dst_pool = group_tiers_[gidx].back();
        const double dist_denom = std::pow(static_cast<double>(d), 0.85);

        // Low eviction pressure (free slots available) or low SSD load -> gently lower floor
        const bool has_free = pool_has_free_slot(gidx, dst_pool);
        double eff_min_prob = ssd_pf_min_prob_;
        if (has_free && eff_ratio < 1.35) {
            eff_min_prob = std::min(eff_min_prob, 0.15);
        }
        if (B >= 16 && (d == 1 || has_free)) {
            // Large-batch prefill streams nearly the entire next layer, and looks further
            // ahead across D_ssd when the destination pool still has free slots.
            eff_min_prob = 0.05;
        }

        // Normalize raw Markov co-occurrence counts into proper per-token probabilities [0, 1]
        // across d = 1..3 when B <= 8 (chained via top-K predicted experts), with hop-attenuated
        // Bayesian shrinkage toward EST1+EMA when counts are sparse.
        const uint16_t* mk_src = (d == 1) ? cur_experts : chain_exp;
        const uint32_t  mk_src_n = (d == 1) ? static_cast<uint32_t>(n_cur) : chain_n;
        const bool use_mk = (d <= 3 && L > 0 && B <= 8 && mk_src_n > 0 && topo_->n_expert <= 1024);
        double mk_sum = 0.0;
        double mk_raw[1024];
        const uint32_t n_exp_L = topo_->n_expert_for_layer(L);
        if (use_mk) {
            for (uint32_t e = 0; e < n_exp_L; ++e) {
                const double s = stats_.score_next_layer_markov(L, mk_src, mk_src_n, e);
                mk_raw[e] = s;
                mk_sum += s;
            }
        }
        const double hop_decay = (d == 1) ? 1.0 : (d == 2) ? 0.65 : 0.40;
        const double w_mk = use_mk ? ((mk_sum / (mk_sum + 4.0 * k_used)) * hop_decay) : 0.0;

        uint16_t next_chain_e[CHAIN_K] = {};
        double   next_chain_p[CHAIN_K] = {};
        uint32_t next_chain_n = 0;
        const bool track_chain = (B <= 8 && d < 3 && d < D_ssd);

        for (uint32_t e = 0; e < n_exp_L; ++e) {
            const double p_base = stats_.get_combined_prob(L, e);
            double p_tok = p_base;
            if (use_mk && mk_sum > 0.0) {
                const double p_mk = std::min(1.0, k_used * mk_raw[e] / mk_sum);
                p_tok = w_mk * p_mk + (1.0 - w_mk) * p_base;
            }
            if (track_chain && p_tok > 0.0) {
                if (next_chain_n < chain_limit) {
                    uint32_t pos = next_chain_n++;
                    while (pos > 0 && p_tok > next_chain_p[pos - 1]) {
                        next_chain_p[pos] = next_chain_p[pos - 1];
                        next_chain_e[pos] = next_chain_e[pos - 1];
                        --pos;
                    }
                    next_chain_p[pos] = p_tok;
                    next_chain_e[pos] = static_cast<uint16_t>(e);
                } else if (p_tok > next_chain_p[chain_limit - 1]) {
                    uint32_t pos = chain_limit - 1;
                    while (pos > 0 && p_tok > next_chain_p[pos - 1]) {
                        next_chain_p[pos] = next_chain_p[pos - 1];
                        next_chain_e[pos] = next_chain_e[pos - 1];
                        --pos;
                    }
                    next_chain_p[pos] = p_tok;
                    next_chain_e[pos] = static_cast<uint16_t>(e);
                }
            }

            bool present_anywhere = false;
            for (uint32_t tp : group_tiers_[gidx]) {
                const expert_state st = dir_->state(L, e, tp);
                if (st == EXPERT_READY || st == EXPERT_LOADING || st == EXPERT_MOVING_IN) {
                    present_anywhere = true;
                    break;
                }
            }
            if (present_anywhere) continue;

            if (p_tok <= 0.0 && B >= 16) {
                p_tok = uniform_p; // cold-start streaming prior for prefill batches
            }
            if (p_tok <= 0.0) continue;

            const double p_use = (B == 1) ? std::min(p_tok, 1.0)
                : (1.0 - std::pow(1.0 - std::min(p_tok, 0.999), static_cast<double>(B)));
            if (p_use < eff_min_prob) continue;
            const double freq_tie = 1.0 + 0.5 * std::min(p_tok, 1.0);
            const double val = (p_use * sole_cost * freq_tie) / dist_denom;

            if (n_cands < k_max) {
                uint32_t pos = n_cands++;
                while (pos > 0 && val > cands[pos - 1].val) {
                    cands[pos] = cands[pos - 1];
                    --pos;
                }
                cands[pos] = { L, e, dst_pool, val, 0u, 0ull };
            } else if (val > cands[k_max - 1].val) {
                uint32_t pos = k_max - 1;
                while (pos > 0 && val > cands[pos - 1].val) {
                    cands[pos] = cands[pos - 1];
                    --pos;
                }
                cands[pos] = { L, e, dst_pool, val, 0u, 0ull };
            }
        }
        chain_n = next_chain_n;
        for (uint32_t ci = 0; ci < chain_n; ++ci) chain_exp[ci] = next_chain_e[ci];
    }

    // Elevator-sort selected top-value prefetch candidates by (shard, file_offset)
    if (n_cands > 1) {
        for (uint32_t i = 0; i < n_cands; ++i) {
            const auto dk = expert_disk_key(cands[i].layer, cands[i].expert);
            cands[i].shard = dk.first;
            cands[i].off   = dk.second;
        }
        std::sort(cands, cands + n_cands, [](const ssd_cand_t& a, const ssd_cand_t& b) {
            return (a.shard != b.shard) ? (a.shard < b.shard) : (a.off < b.off);
        });
    }

    {
    dio_batch_guard dio_batch(dio_);
    for (uint32_t i = 0; i < n_cands; ++i) {
        if (dio_prefetch_in_flight_ >= pf_cap || load_free_.size() <= 8) break;
        const auto& c = cands[i];
        const uint32_t prot_layer = (B >= 16) ? ((cur_layer + 1) % topo_->n_layer) : cur_layer;
        const int32_t dst_slot = alloc_or_evict(c.layer, c.expert, c.pool,
                                                prot_layer, c.val, admit_margin);
        if (dst_slot < 0) continue;
        dir_->transition(c.layer, c.expert, c.pool, EXPERT_LOADING, static_cast<uint32_t>(dst_slot));
        if (start_async_load(dst_slot, c.layer, c.expert, /*is_prefetch=*/true)) {
            if (static_cast<size_t>(dst_slot) < prefetched_slot_.size()) {
                prefetched_slot_[dst_slot] = 1;
            }
            n_prefetch_issued_.fetch_add(1, std::memory_order_relaxed);
            SCHED_DIAG("expert_scheduler: SSD prefetch L" << c.layer << " E" << c.expert
                      << " -> pool " << c.pool << " slot " << dst_slot);
        } else {
            dir_->transition(c.layer, c.expert, c.pool, EXPERT_ABSENT, SLOT_UNASSIGNED);
            slots_[dst_slot].release_to_empty();
            break;
        }
    }
    }
}

void expert_scheduler::init_warmup_queue() {
    warmup_initialized_ = true;
    if (!warmup_enabled_.load(std::memory_order_relaxed) || !topo_ || !dir_) {
        warmup_done_ = true;
        warmup_vram_done_ = true;
        return;
    }
    struct scored_t {
        uint64_t count;
        uint32_t layer;
        uint32_t expert;
        uint32_t pool;
    };
    std::vector<scored_t> cands;
    cands.reserve(static_cast<size_t>(topo_->n_layer) * topo_->n_expert);
    for (uint32_t l = 0; l < topo_->n_layer; ++l) {
        const uint32_t gidx = group_of(l);
        if (gidx >= group_tiers_.size() || group_tiers_[gidx].empty()) continue;
        const uint32_t dst_pool = group_tiers_[gidx].back();
        const uint32_t n_exp_l = topo_->n_expert_for_layer(l);
        for (uint32_t e = 0; e < n_exp_l; ++e) {
            const uint64_t cnt = stats_.get_global_count(l, e);
            cands.push_back({ cnt, l, e, dst_pool });
        }
    }
    if (cands.empty()) {
        warmup_done_ = true;
        warmup_vram_done_ = true;
        return;
    }
    std::sort(cands.begin(), cands.end(), [](const scored_t& a, const scored_t& b) {
        return a.count > b.count;
    });
    warmup_queue_.reserve(cands.size());
    for (const auto& c : cands) {
        warmup_queue_.push_back({ c.layer, c.expert, c.pool });
    }
    warmup_cursor_ = 0;
    warmup_start_tsc_ = tsc_now();
    const uint32_t wave_cap = std::max<uint32_t>(4u, std::min<uint32_t>(12u, max_in_flight_ / 4u));
    std::fprintf(stderr, "[warmup] queued %zu experts from .est (wave_cap=%u)\n",
                 warmup_queue_.size(), wave_cap);
}

void expert_scheduler::signal_warmup_finished() {
    if (!warmup_finished_.exchange(true, std::memory_order_acq_rel)) {
        std::lock_guard<std::mutex> lk(warmup_cv_mtx_);
        warmup_cv_.notify_all();
    }
}

void expert_scheduler::arm_warmup() {
    if (!warmup_armed_.exchange(true, std::memory_order_acq_rel)) {
        if (warmup_enabled_.load(std::memory_order_relaxed)) {
            global_expert_scheduler::instance().notify_work();
        } else {
            signal_warmup_finished();
        }
    }
}

void expert_scheduler::wait_warmup() {
    if (!warmup_enabled_.load(std::memory_order_relaxed)) return;
    if (!running_.load(std::memory_order_acquire)) return;
    if (warmup_finished_.load(std::memory_order_acquire)) return;
    const uint64_t t0 = tsc_now();
    std::fprintf(stderr, "[preload] waiting for .est expert pool warmup...\n");
    std::fflush(stderr);
    std::unique_lock<std::mutex> lk(warmup_cv_mtx_);
    warmup_cv_.wait(lk, [this] {
        return warmup_finished_.load(std::memory_order_acquire) ||
               !running_.load(std::memory_order_acquire);
    });
    const double sec = static_cast<double>(tsc_delta_ns(tsc_now() - t0)) / 1e9;
    std::fprintf(stderr, "[preload] ready in %.2fs (ram=%u, vram=%u)\n",
                 sec, warmup_loaded_, warmup_vram_promoted_);
    std::fflush(stderr);
}

bool expert_scheduler::refill_warmup() {
    if (!warmup_armed_.load(std::memory_order_acquire)) return false;
    if (warmup_done_ && warmup_vram_done_) {
        if (warmup_in_flight_ == 0 && moves_in_flight_.load(std::memory_order_acquire) == 0) {
            signal_warmup_finished();
        }
        return false;
    }
    if (!warmup_initialized_) {
        init_warmup_queue();
        if (warmup_done_ && warmup_vram_done_) {
            signal_warmup_finished();
            return false;
        }
    }
    if (!warmup_enabled_.load(std::memory_order_relaxed)) {
        warmup_done_ = true;
        warmup_vram_done_ = true;
        signal_warmup_finished();
        return false;
    }
    // Pause immediately when real inference is active or recently active (1s cooldown).
    // Phase-2 VRAM warmup drives moves_in_flight_ itself, so only check moves_in_flight_
    // during Phase-1 (SSD->RAM).
    const bool infer_busy = active_present_ || !htod_pending_.empty() || has_pending_borrow() ||
                            (!warmup_done_ && moves_in_flight_.load(std::memory_order_relaxed) > 0);
    if (infer_busy) {
        last_infer_tsc_ = tsc_now();
        return false;
    }
    const uint64_t now = tsc_now();
    if (last_infer_tsc_ > 0 && now >= last_infer_tsc_ &&
        tsc_delta_ns(now - last_infer_tsc_) < 1'000'000'000ULL) {
        return false;
    }
    if (warmup_done_) {
        if (warmup_vram_done_ || warmup_in_flight_ > 0) return false;
        if (warmup_vram_start_tsc_ == 0) warmup_vram_start_tsc_ = tsc_now();
        static constexpr uint32_t VRAM_WARM_IF = 8u;
        if (moves_in_flight_.load(std::memory_order_relaxed) >= VRAM_WARM_IF) return true;
        bool submitted = false;
        while (warmup_vram_cursor_ < warmup_queue_.size() &&
               moves_in_flight_.load(std::memory_order_relaxed) < VRAM_WARM_IF) {
            const warmup_item_t& item = warmup_queue_[warmup_vram_cursor_++];
            const uint32_t gidx = group_of(item.layer);
            if (gidx >= group_tiers_.size() || group_tiers_[gidx].size() < 2) continue;
            const uint32_t vram_pool = group_tiers_[gidx][0];
            if (dir_->state(item.layer, item.expert, vram_pool) != EXPERT_ABSENT) continue;
            const uint32_t src_slot = dir_->find(item.layer, item.expert, item.pool);
            if (src_slot == SLOT_UNASSIGNED) continue;
            const int32_t dst_slot = alloc_free_slot_only(item.layer, item.expert, vram_pool);
            if (dst_slot < 0) {
                bool any_vram_free = false;
                for (uint32_t g = 0; g < group_tiers_.size(); ++g) {
                    if (group_tiers_[g].size() >= 2 && pool_has_free_slot(g, group_tiers_[g][0])) {
                        any_vram_free = true;
                        break;
                    }
                }
                if (!any_vram_free) {
                    warmup_vram_done_ = true;
                    const double sec = static_cast<double>(tsc_delta_ns(tsc_now() - warmup_vram_start_tsc_)) / 1e9;
                    std::fprintf(stderr, "[warmup] VRAM complete: promoted %u experts in %.2fs (misses_so_far=%llu)\n",
                                 warmup_vram_promoted_, sec,
                                 static_cast<unsigned long long>(n_misses_.load(std::memory_order_relaxed)));
                    std::fflush(stderr);
                    break;
                }
                continue;
            }
            if (submit_move(item.layer, item.expert, item.pool, src_slot,
                            vram_pool, static_cast<uint32_t>(dst_slot),
                            /*keep_src=*/true, /*high_priority=*/false)) {
                dir_->transition(item.layer, item.expert, vram_pool, EXPERT_MOVING_IN,
                                 static_cast<uint32_t>(dst_slot));
                ++warmup_vram_promoted_;
                submitted = true;
            } else {
                dir_->transition(item.layer, item.expert, vram_pool, EXPERT_ABSENT, SLOT_UNASSIGNED);
                slots_[dst_slot].release_to_empty();
                break;
            }
        }
        if (!warmup_vram_done_ && warmup_vram_cursor_ >= warmup_queue_.size()) {
            warmup_vram_done_ = true;
            const double sec = static_cast<double>(tsc_delta_ns(tsc_now() - warmup_vram_start_tsc_)) / 1e9;
            std::fprintf(stderr, "[warmup] VRAM complete: promoted %u experts in %.2fs (misses_so_far=%llu)\n",
                         warmup_vram_promoted_, sec,
                         static_cast<unsigned long long>(n_misses_.load(std::memory_order_relaxed)));
            std::fflush(stderr);
        }
        if (warmup_vram_done_ && warmup_in_flight_ == 0 && moves_in_flight_.load(std::memory_order_acquire) == 0) {
            signal_warmup_finished();
        }
        return submitted;
    }
    const uint32_t wave_cap = std::max<uint32_t>(4u, std::min<uint32_t>(12u, max_in_flight_ / 4u));
    const size_t min_free_reserve = std::min<size_t>(16u, max_in_flight_ / 2u);
    if (warmup_in_flight_ >= wave_cap || load_free_.size() <= min_free_reserve) return false;

    bool submitted = false;
    {
    dio_batch_guard dio_batch(dio_);
    while (warmup_cursor_ < warmup_queue_.size() &&
           warmup_in_flight_ < wave_cap &&
           load_free_.size() > min_free_reserve) {
        const warmup_item_t& item = warmup_queue_[warmup_cursor_++];
        const uint32_t gidx = group_of(item.layer);
        if (gidx >= group_tiers_.size()) continue;
        if (dir_->state(item.layer, item.expert, item.pool) != EXPERT_ABSENT) continue;
        const int32_t slot = alloc_free_slot_only(item.layer, item.expert, item.pool);
        if (slot < 0) {
            // Check whether any group still has a free slot in its LLC pool
            bool any_free = false;
            for (uint32_t g = 0; g < group_tiers_.size(); ++g) {
                if (!group_tiers_[g].empty() && pool_has_free_slot(g, group_tiers_[g].back())) {
                    any_free = true;
                    break;
                }
            }
            if (!any_free) {
                warmup_done_ = true;
                if (warmup_in_flight_ == 0 && warmup_start_tsc_ > 0) {
                    const double sec = static_cast<double>(tsc_delta_ns(tsc_now() - warmup_start_tsc_)) / 1e9;
                    std::fprintf(stderr, "[warmup] complete: loaded %u experts in %.2fs (misses_so_far=%llu)\n", warmup_loaded_, sec, static_cast<unsigned long long>(n_misses_.load(std::memory_order_relaxed))); std::fflush(stderr);
                    warmup_start_tsc_ = 0;
                }
                break;
            }
            continue;
        }
        if (start_async_load(slot, item.layer, item.expert, /*is_prefetch=*/false, /*is_warmup=*/true)) {
            ++warmup_in_flight_;
            submitted = true;
        } else {
            dir_->transition(item.layer, item.expert, item.pool, EXPERT_ABSENT, SLOT_UNASSIGNED);
            slots_[slot].release_to_empty();
            break;
        }
    }
    }
    if (!warmup_done_ && warmup_cursor_ >= warmup_queue_.size()) {
        warmup_done_ = true;
        if (warmup_in_flight_ == 0 && warmup_start_tsc_ > 0) {
            const double sec = static_cast<double>(tsc_delta_ns(tsc_now() - warmup_start_tsc_)) / 1e9;
            std::fprintf(stderr, "[warmup] complete: loaded %u experts in %.2fs (misses_so_far=%llu)\n", warmup_loaded_, sec, static_cast<unsigned long long>(n_misses_.load(std::memory_order_relaxed))); std::fflush(stderr);
            warmup_start_tsc_ = 0;
        }
    }
    if (warmup_done_ && warmup_vram_done_ && warmup_in_flight_ == 0 &&
        moves_in_flight_.load(std::memory_order_acquire) == 0) {
        signal_warmup_finished();
    }
    return submitted;
}

void expert_scheduler::refill_prefetch() {
    if (!has_last_pf_ctx_) return;
    if (last_pf_nt_ < 16) return; // continuous streaming refill is for compute-bound prefill layers
    if (!prefetch_enabled_.load(std::memory_order_relaxed)) return;
    if (active_present_ && active_has_unsubmitted_absent() && active_waiting_for_dma()) return;
    const uint32_t eff_cap = ssd_pf_cap_.load(std::memory_order_relaxed);
    const bool ssd_has_room = (dio_prefetch_in_flight_ < (eff_cap * 3u) / 4u);
    const bool dma_has_room = !active_waiting_for_dma() &&
        (moves_in_flight_.load(std::memory_order_relaxed) < std::max<uint32_t>(2u, bbr_state_[1].max_if / 2u));
    if (!ssd_has_room && !dma_has_room) return;
    const uint64_t now = tsc_now();
    const uint64_t win_ns = std::max<uint64_t>(2'000'000'000ULL,
        static_cast<uint64_t>(3.0 * estimate_layer_ns(last_pf_nt_)));
    if (now < last_pf_tel_tsc_ || tsc_delta_ns(now - last_pf_tel_tsc_) > win_ns) {
        return; // inference idle; do not speculate between requests
    }
    if (last_pf_refill_tsc_ > 0 && now >= last_pf_refill_tsc_ &&
        tsc_delta_ns(now - last_pf_refill_tsc_) < 2'000'000ULL) {
        return; // 2ms cooldown avoids hot spin when next layer is already resident
    }
    last_pf_refill_tsc_ = now;
    maybe_prefetch_ahead(last_pf_layer_, last_pf_nt_,
                         prev_layer_exp_buf_.data(), prev_layer_n_active_);
}

int32_t expert_scheduler::pin_layer(uint32_t layer, const uint64_t* needed, batch_await_t& await,
                                    expert_handle_t* out, uint32_t out_cap,
                                    uint32_t* out_hits, uint32_t* out_misses) {
    if (!topo_ || layer >= topo_->n_layer) return -1;
    const uint32_t n_experts = topo_->n_expert_for_layer(layer);
    const uint32_t want = bit_count(needed, n_experts);
    if (want == 0) return 0;
    if (want > out_cap) {
        LOG_ERROR("expert_scheduler: pin_layer out_cap " << out_cap << " < needed " << want);
        return -1;
    }

    // M5 single-pass (docs/EXPERT_MOVE_PIPELINE.md §7.4): split into A (pinned
    // HERE right now - refcount +1 protects it while we wait) and B (submitted
    // as ONE active request; the scheduler pins every B item for us). On wake
    // exec scans B to record slots - it does NOT re-pin (refcount already +1 by
    // the scheduler) and does NOT loop/re-measure. Releasing after compute is a
    // single unpin per returned handle (A + B), balancing exec's +1 (A) and the
    // scheduler's +1 (B).
    uint64_t missing[BITMAP_WORDS] = { 0 };
    uint32_t n_missing = 0, n_hit = 0;
    uint32_t pool_hits_local[8] = { 0 };
    bool pin_prefer_ram = false;
    if (want <= std::max<uint32_t>(1u, topo_->n_expert_used)) {
        const uint32_t gidx = group_of(layer);
        if (gidx < group_tiers_.size() && group_tiers_[gidx].size() >= 2 &&
            group_tiers_[gidx].back() == 0u) {
            const double r_gpu = hw_profile_store::instance().optimal_dev_work_share(
                pool_device_name(group_tiers_[gidx][0]), group_expert_mb(gidx), 1.0, want);
            pin_prefer_ram = (r_gpu <= 0.0);
        }
    }
    uint32_t o = 0;
    for (uint32_t e = 0; e < n_experts; ++e) {
        if (!bit_test(needed, e)) continue;
        uint32_t pool = 0;
        uint32_t s = SLOT_UNASSIGNED;
        if (pin_prefer_ram) {
            s = dir_->find(layer, e, 0u);
            if (s != SLOT_UNASSIGNED) pool = 0u;
        }
        if (s == SLOT_UNASSIGNED) {
            s = dir_->scan(layer, e, &pool);
        }
        if (s == SLOT_UNASSIGNED) {
            bit_set(missing, e);   // no READY copy anywhere: B
            ++n_missing;
            continue;
        }
        int64_t gen = slots_[s].try_pin();   // atomic CAS READY -> READY+ref
        if (gen >= 0) {
            out[o++] = { static_cast<int32_t>(s), static_cast<uint32_t>(gen), layer, e, pool, true };
            ++n_hit;
            if (pool < 8) ++pool_hits_local[pool];
            const uint64_t t = token_.fetch_add(1, std::memory_order_relaxed) + 1;
            dir_->touch_last_used(layer, e, t);
        } else {
            bit_set(missing, e);   // READY at scan but CAS failed (evicting / race): B
            ++n_missing;
        }
    }

    if (out_hits)   *out_hits = n_hit;
    if (out_misses) *out_misses = n_missing;

    for (uint32_t p = 0; p < 8; ++p) {
        if (pool_hits_local[p]) n_pool_hits_[p].fetch_add(pool_hits_local[p], std::memory_order_relaxed);
    }
    if (n_missing == 0) {
        n_lookups_.fetch_add(want, std::memory_order_relaxed);
        n_hits_.fetch_add(n_hit, std::memory_order_relaxed);
        return static_cast<int32_t>(want);
    }

#ifdef STREAM_MOE_TENSOR_DUMP
    if (std::getenv("STREAM_MOE_TMP_CHAIN_DEBUG"))
        std::fprintf(stderr, "[pin] L%u want=%u hit=%u miss=%u\n", layer, want, n_hit, n_missing);
#endif

    // Submit ONE active request for B. `await` counts the scheduler's per-settle
    // pins; exec sleeps once until done == n_load_target (all B pinned) or the
    // failed flag is set (any B hard-failed; RAII already released what was
    // pinned). No retry round - a genuine capacity deadlock surfaces as failed.
    SCHED_DIAG("exec->sched: pin_layer L" << layer << " want=" << want
              << " hit=" << n_hit << " miss=" << n_missing);
    slot_request_t req;
    req.layer = layer;
    req.n_load_target = n_missing;
    for (uint32_t w = 0; w < BITMAP_WORDS; ++w) req.needed[w] = missing[w];
    await.reset();
    await.target = n_missing;
    req.batch_ready = &await.done;
    req.failed      = &await.failed;
    n_lookups_.fetch_add(want, std::memory_order_relaxed);
    n_hits_.fetch_add(n_hit, std::memory_order_relaxed);

    const auto stall_t0 = std::chrono::steady_clock::now();
    requests_.push(req);                 // MPSC batch submit (blocking if full)
    global_expert_scheduler::instance().notify_work();
    await.wait();                        // wake-once: done == target, or failed
    const uint64_t stall_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - stall_t0).count());
    n_pin_stalls_.fetch_add(1, std::memory_order_relaxed);
    pin_stall_ns_.fetch_add(stall_ns, std::memory_order_relaxed);

    if (await.is_failed()) {
        // All-or-nothing: release the A pins we took (B was already released by
        // active_fail's RAII), report failure to the caller (GGML_STATUS_FAILED).
        for (uint32_t i = 0; i < o; ++i) unpin(out[i]);
        LOG_ERROR("expert_scheduler: pin_layer L" << layer << " failed (B load error)");
        return -1;
    }

    // Success: every B item is READY and already pinned by the scheduler. Record
    // their slots (scan; do NOT try_pin again). The refcounts we return are the
    // scheduler's +1 - exec releases them once with unpin() after compute.
    for (uint32_t e = 0; e < n_experts; ++e) {
        if (!bit_test(missing, e)) continue;
        uint32_t pool = 0;
        const uint32_t s = dir_->scan(layer, e, &pool);
        if (s == SLOT_UNASSIGNED) {
            LOG_ERROR("expert_scheduler: pin_layer L" << layer << " E" << e
                      << " READY expected but not found after active completion");
            // roll back what we already collected in this post-wait scan + A
            for (uint32_t i = 0; i < o; ++i) unpin(out[i]);
            return -1;
        }
        out[o++] = { static_cast<int32_t>(s), slot_word_generation(slots_[s].load()),
                     layer, e, pool, true };
    }
    return static_cast<int32_t>(want);
}

void expert_scheduler::unpin(const expert_handle_t& h) {
    if (h.slot >= 0 && h.slot < static_cast<int32_t>(num_slots_)) {
        slots_[h.slot].unpin();
    }
}

// ---- global scheduler thread (multi-level cache controller) ----------------

static std::atomic<bool> g_global_sched_alive{false};

global_expert_scheduler& global_expert_scheduler::instance() {
    static global_expert_scheduler g;
    return g;
}

global_expert_scheduler::~global_expert_scheduler() {
    g_global_sched_alive.store(false, std::memory_order_release);
    { std::lock_guard<std::mutex> lk(mtx_); running_.store(false, std::memory_order_release); }
    notify_work();
    if (worker_.joinable()) worker_.join();
}

void global_expert_scheduler::register_scheduler(expert_scheduler* s) {
    g_global_sched_alive.store(true, std::memory_order_release);
    std::lock_guard<std::mutex> lk(mtx_);
    schedulers_.push_back(s);
    // One worker for the process lifetime: started on first registration and
    // never torn down per-pool (a pool unregistering while others remain, or
    // re-registering later, must not restart/race the thread).
    if (!worker_.joinable()) {
        running_.store(true, std::memory_order_release);
        worker_ = std::thread(&global_expert_scheduler::worker_loop, this);
    }
    notify_work();
}

void global_expert_scheduler::unregister_scheduler(expert_scheduler* s) {
    if (!g_global_sched_alive.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(mtx_);
    schedulers_.erase(std::remove(schedulers_.begin(), schedulers_.end(), s), schedulers_.end());
    // worker keeps running (idle when no pools are registered) until process exit.
}

void expert_scheduler::debug_dump_exit_slots() const {
    // Audit every slot after stop(). Normal end state: EMPTY (never used) or
    // READY with refcount 0 (resident expert, evictable). Anything else is a
    // leak / abort residue: refcount > 0 (a pin never released) or a non-READY
    // non-EMPTY state (EVICTING / IO_INFLIGHT / FAILED from an aborted move or
    // failed load). Reverse-map the slot to (L,E) by scanning the directory.
    if (!topo_ || !dir_ || !slots_) return;
    const uint32_t n_slots = num_slots_;
    uint32_t n_used = 0, n_bad = 0;
    struct bad_t { uint32_t slot; uint32_t ref; uint32_t state; };
    std::vector<bad_t> bad;
    for (uint32_t s = 0; s < n_slots; ++s) {
        const uint64_t w = slots_[s].load();
        const uint32_t st = slot_word_state(w);
        const uint32_t rc = slot_word_refcount(w);
        if (st == SLOT_EMPTY) continue;
        ++n_used;
        const bool leak = rc > 0;
        const bool residue = st == SLOT_EVICTING || st == SLOT_IO_INFLIGHT || st == SLOT_FAILED;
        if (leak || residue) {
            bad.push_back({ s, rc, st });
            ++n_bad;
        }
    }
    if (n_bad == 0) {
        std::fprintf(stdout, "[stream_moe] exit: pool ok - %u/%u slots used, all refcount 0\n",
                     n_used, n_slots);
        std::fflush(stdout);
        return;
    }
    std::fprintf(stdout, "[stream_moe] exit: %u slot(s) with residual refcount/state (used %u/%u):\n",
                 n_bad, n_used, n_slots);
    // Reverse-map each bad slot: find every (L,E,pool) whose dir entry points at
    // it. Exit-time only; cost is one full directory scan per bad slot.
    for (const auto& b : bad) {
        std::vector<std::string> owners;
        for (uint32_t L = 0; L < topo_->n_layer; ++L) {
            for (uint32_t e = 0; e < topo_->n_expert; ++e) {
                for (uint32_t p = 0; p < dir_->n_pools(); ++p) {
                    const expert_state es = dir_->state(L, e, p);
                    if (es == EXPERT_ABSENT) continue;
                    if (dir_->slot(L, e, p) == b.slot) {
                        char buf[64];
                        std::snprintf(buf, sizeof buf, "L%uE%u%s", L, e,
                                      p == 0 ? "" : ("@" + std::to_string(p)).c_str());
                        owners.emplace_back(buf);
                    }
                }
            }
        }
        std::fprintf(stdout, "  slot %u Ref%u state=%u (", b.slot, b.ref, b.state);
        for (size_t i = 0; i < owners.size(); ++i) {
            std::fprintf(stdout, "%s%s", i ? " " : "", owners[i].c_str());
        }
        std::fprintf(stdout, ")\n");
    }
    std::fflush(stdout);
}


// ---- Multi-subpool prefill arena tail-slot borrowing -----------------------
static size_t align_up_4k(size_t n) {
    return (n + 4095u) & ~size_t(4095u);
}

bool expert_scheduler::borrow_device_regions(const char* dev_name,
                                             const size_t region_sizes[kBorrowRegionCount],
                                             uint32_t max_pct,
                                             uint32_t next_n_tok,
                                             borrowed_region_grant_t out_grants[kBorrowRegionCount],
                                             borrow_summary_t* out_summary) {
    for (size_t i = 0; i < kBorrowRegionCount; ++i) out_grants[i] = borrowed_region_grant_t{};
    if (!dev_name || !*dev_name || max_pct == 0) return false;
    const uint32_t eff_next_ntok = std::max<uint32_t>(1u, next_n_tok);

    if (!running_.load(std::memory_order_acquire)) {
        {
            std::lock_guard<std::mutex> lk(borrow_mtx_);
            borrow_op_            = BORROW_OP_BORROW;
            borrow_phase_         = BORROW_PHASE_IDLE;
            borrow_dev_name_      = dev_name;
            borrow_req_max_pct_   = max_pct;
            borrow_req_next_ntok_ = eff_next_ntok;
            borrow_d2h_est_ns_    = 0.0;
            for (size_t i = 0; i < kBorrowRegionCount; ++i) borrow_req_sizes_[i] = region_sizes[i];
            borrow_cmd_done_      = false;
            borrow_res_ok_        = false;
            borrow_pending_.store(true, std::memory_order_release);
        }
        while (!borrow_cmd_done_) {
            process_borrow_cmd();
            if (!borrow_cmd_done_) std::this_thread::yield();
        }
        std::lock_guard<std::mutex> lk(borrow_mtx_);
        if (borrow_res_ok_) {
            for (size_t i = 0; i < kBorrowRegionCount; ++i) out_grants[i] = borrow_res_grants_[i];
            if (out_summary) *out_summary = borrow_res_summary_;
        }
        return borrow_res_ok_;
    }

    std::unique_lock<std::mutex> lk(borrow_mtx_);
    borrow_op_            = BORROW_OP_BORROW;
    borrow_phase_         = BORROW_PHASE_IDLE;
    borrow_dev_name_      = dev_name;
    borrow_req_max_pct_   = max_pct;
    borrow_req_next_ntok_ = eff_next_ntok;
    borrow_d2h_est_ns_    = 0.0;
    for (size_t i = 0; i < kBorrowRegionCount; ++i) borrow_req_sizes_[i] = region_sizes[i];
    borrow_cmd_done_      = false;
    borrow_res_ok_        = false;
    borrow_pending_.store(true, std::memory_order_release);
    lk.unlock();

    global_expert_scheduler::instance().notify_work();

    lk.lock();
    borrow_cv_.wait(lk, [&]() { return borrow_cmd_done_ || !running_.load(std::memory_order_acquire); });
    if (!borrow_cmd_done_) {
        borrow_pending_.store(false, std::memory_order_release);
        borrow_op_ = BORROW_OP_NONE;
        borrow_phase_ = BORROW_PHASE_IDLE;
        return false;
    }
    if (borrow_res_ok_) {
        for (size_t i = 0; i < kBorrowRegionCount; ++i) out_grants[i] = borrow_res_grants_[i];
        if (out_summary) *out_summary = borrow_res_summary_;
    }
    return borrow_res_ok_;
}

void expert_scheduler::release_device_regions(const char* dev_name) {
    if (!dev_name || !*dev_name) return;

    if (!running_.load(std::memory_order_acquire)) {
        {
            std::lock_guard<std::mutex> lk(borrow_mtx_);
            borrow_op_       = BORROW_OP_RELEASE;
            borrow_phase_    = BORROW_PHASE_IDLE;
            borrow_dev_name_ = dev_name;
            borrow_cmd_done_ = false;
            borrow_pending_.store(true, std::memory_order_release);
        }
        process_borrow_cmd();
        return;
    }

    std::unique_lock<std::mutex> lk(borrow_mtx_);
    borrow_op_       = BORROW_OP_RELEASE;
    borrow_phase_    = BORROW_PHASE_IDLE;
    borrow_dev_name_ = dev_name;
    borrow_cmd_done_ = false;
    borrow_pending_.store(true, std::memory_order_release);
    lk.unlock();

    global_expert_scheduler::instance().notify_work();

    lk.lock();
    borrow_cv_.wait(lk, [&]() { return borrow_cmd_done_ || !running_.load(std::memory_order_acquire); });
}

bool expert_scheduler::process_borrow_cmd() {
    if (!borrow_pending_.load(std::memory_order_acquire)) return false;

    auto finish_cmd = [&](bool ok) {
        std::lock_guard<std::mutex> lk(borrow_mtx_);
        borrow_res_ok_ = ok;
        borrow_cmd_done_ = true;
        borrow_op_ = BORROW_OP_NONE;
        borrow_phase_ = BORROW_PHASE_IDLE;
        borrow_pending_.store(false, std::memory_order_release);
        borrow_cv_.notify_all();
    };

    if (borrow_op_ == BORROW_OP_RELEASE) {
        uint32_t target_pool = UINT32_MAX;
        for (uint32_t p = 1; p < n_pools_; ++p) {
            if (pool_device_name(p) == borrow_dev_name_) { target_pool = p; break; }
        }
        for (auto& sp : subpools_) {
            if (sp.pool == target_pool && sp.borrowed_slots > 0) {
                sp.active_slots = sp.n_slots;
                sp.borrowed_slots = 0;
            }
        }
        finish_cmd(true);
        return true;
    }

    if (borrow_op_ != BORROW_OP_BORROW) {
        finish_cmd(false);
        return true;
    }

    // Phase 1: plan multi-subpool tail allocation and clamp active_slots.
    if (borrow_phase_ == BORROW_PHASE_IDLE) {
        uint32_t target_pool = UINT32_MAX;
        for (uint32_t p = 1; p < n_pools_; ++p) {
            if (pool_device_name(p) == borrow_dev_name_) { target_pool = p; break; }
        }
        if (target_pool == UINT32_MAX) {
            finish_cmd(false);
            return true;
        }
        borrow_target_pool_ = target_pool;

        // Release any previous borrow on this pool first (re-plan cleanly).
        for (auto& sp : subpools_) {
            if (sp.pool == target_pool && sp.borrowed_slots > 0) {
                sp.active_slots = sp.n_slots;
                sp.borrowed_slots = 0;
            }
        }

        struct cand_col_t {
            size_t off        = 0;
            size_t stride     = 0;
            size_t end_off    = 0;
            size_t max_bytes  = 0;
            size_t used_bytes = 0;
        };
        struct cand_sp_t {
            size_t   sp_idx      = 0;
            uint32_t n_slots     = 0;
            uint32_t n_scratch   = 0;
            uint32_t max_evict   = 0;
            uint32_t evict_slots = 0;
            bool     any_used    = false;
            std::vector<cand_col_t> cols;
        };

        std::vector<cand_sp_t> cands;
        uint32_t total_pool_slots = 0;
        for (size_t i = 0; i < subpools_.size(); ++i) {
            const auto& sp = subpools_[i];
            if (sp.pool != target_pool || sp.n_slots == 0) continue;
            total_pool_slots += sp.n_slots;
            if (!sp.dev_buf || !sp.base || sp.cols.empty()) continue;
            const uint32_t per_layer = topo_ ? topo_->group_n_expert(sp.group) : 0u;
            // Keep at least 1 full layer or 20% of slots in every subpool so no group starves.
            const uint32_t min_keep = std::min<uint32_t>(
                sp.n_slots, std::max<uint32_t>(per_layer, sp.n_slots / 5u));
            const uint32_t max_evict = (sp.n_slots > min_keep) ? (sp.n_slots - min_keep) : 0u;
            // Keep tail scratch slots [n_slots, n_slots + n_scratch) strictly unborrowed so
            // decode and prefill overload scratch-slot DMA remain disjoint from borrowed arenas.
            const size_t total_col_slots = static_cast<size_t>(sp.n_slots);
            const size_t borrowable_slots = static_cast<size_t>(max_evict);
            if (borrowable_slots == 0) continue;
            cand_sp_t cand;
            cand.sp_idx    = i;
            cand.n_slots   = sp.n_slots;
            cand.n_scratch = 0u;
            cand.max_evict = max_evict;
            for (const auto& col : sp.cols) {
                if (col.stride == 0) continue;
                cand_col_t cc;
                cc.off       = col.off;
                cc.stride    = col.stride;
                cc.end_off   = col.off + total_col_slots * col.stride;
                cc.max_bytes = borrowable_slots * col.stride;
                cand.cols.push_back(cc);
            }
            if (!cand.cols.empty()) cands.push_back(std::move(cand));
        }

        if (cands.empty() || total_pool_slots == 0) {
            finish_cmd(false);
            return true;
        }

        const uint32_t max_total_evict = static_cast<uint32_t>(
            (static_cast<uint64_t>(total_pool_slots) * borrow_req_max_pct_) / 100ull);

        // Sort non-empty regions largest-first and pack symmetrically across all SoA
        // columns of all eligible subpools (Min-Delta-Evict, preferring free shadow tails).
        std::vector<size_t> order;
        for (size_t r = 0; r < kBorrowRegionCount; ++r) {
            borrow_res_grants_[r] = borrowed_region_grant_t{};
            if (borrow_req_sizes_[r] > 0) order.push_back(r);
        }
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return borrow_req_sizes_[a] > borrow_req_sizes_[b];
        });

        uint32_t total_evict = 0;
        size_t total_granted_bytes = 0;
        for (size_t r : order) {
            const size_t sz = align_up_4k(borrow_req_sizes_[r]);
            int best_ci = -1;
            int best_col = -1;
            bool best_is_free = false;
            double best_cost = std::numeric_limits<double>::infinity();
            uint32_t best_new_evict = 0;
            double best_tie_score = -1.0;

            for (int ci = 0; ci < static_cast<int>(cands.size()); ++ci) {
                const auto& cand = cands[ci];
                for (int col_i = 0; col_i < static_cast<int>(cand.cols.size()); ++col_i) {
                    const auto& cc = cand.cols[col_i];
                    const size_t new_used = cc.used_bytes + sz;
                    if (new_used > cc.max_bytes) continue;
                    const uint32_t tail_slots = static_cast<uint32_t>((new_used + cc.stride - 1) / cc.stride);
                    const uint32_t col_evict = (tail_slots > cand.n_scratch) ? (tail_slots - cand.n_scratch) : 0u;
                    if (col_evict > cand.max_evict) continue;
                    const uint32_t new_evict = std::max(cand.evict_slots, col_evict);
                    const uint32_t delta_evict = new_evict - cand.evict_slots;
                    if (total_evict + delta_evict > max_total_evict) continue;

                    // Free shadow-tail placement (delta_evict == 0) always wins.
                    // Otherwise use a concave per-subpool balanced cost:
                    //   cost = delta_evict * (1 + 2 * (new_evict / n_slots)^2)
                    // so a small wide-stride subpool is not heavily squeezed when a larger
                    // subpool can absorb the region at a much lower per-subpool eviction fraction.
                    const bool is_free = (delta_evict == 0u);
                    const double evict_frac = static_cast<double>(new_evict) /
                                              static_cast<double>(std::max<uint32_t>(1u, cand.n_slots));
                    const double cost = is_free
                        ? 0.0
                        : static_cast<double>(delta_evict) * (1.0 + 2.0 * evict_frac * evict_frac);

                    double tie_score = 0.0;
                    if (is_free) {
                        const size_t shadow_cap = static_cast<size_t>(cand.evict_slots + cand.n_scratch) * cc.stride;
                        tie_score = static_cast<double>(shadow_cap >= new_used ? (shadow_cap - new_used) : 0u);
                    } else {
                        tie_score = static_cast<double>(cand.max_evict - new_evict) /
                                    static_cast<double>(std::max<uint32_t>(1u, cand.n_slots));
                    }

                    const bool better = (best_ci < 0) ||
                        (is_free && !best_is_free) ||
                        (is_free == best_is_free && (cost + 1e-6 < best_cost ||
                         (std::abs(cost - best_cost) <= 1e-6 && tie_score > best_tie_score)));
                    if (better) {
                        best_ci = ci;
                        best_col = col_i;
                        best_is_free = is_free;
                        best_cost = cost;
                        best_new_evict = new_evict;
                        best_tie_score = tie_score;
                    }
                }
            }
            if (best_ci < 0) {
                finish_cmd(false);
                return true;
            }
            auto& cand = cands[best_ci];
            auto& cc = cand.cols[best_col];
            cc.used_bytes += sz;
            cand.any_used = true;
            total_evict += (best_new_evict - cand.evict_slots);
            cand.evict_slots = best_new_evict;
            const size_t base_off = cc.end_off - cc.used_bytes;
            const auto& sp = subpools_[cand.sp_idx];
            borrow_res_grants_[r].dev_buf       = sp.dev_buf;
            borrow_res_grants_[r].base_ptr      = sp.base + base_off;
            borrow_res_grants_[r].base_off      = base_off;
            borrow_res_grants_[r].size          = sz;
            borrow_res_grants_[r].subpool_index = static_cast<uint32_t>(cand.sp_idx);
            borrow_res_grants_[r].group_index   = sp.group;
            borrow_res_grants_[r].col_index     = static_cast<uint32_t>(best_col);
            total_granted_bytes += sz;
        }

        // Commit active_slots clamp so no new alloc/prefetch/warmup enters borrowed tails.
        borrow_res_summary_                  = borrow_summary_t{};
        uint32_t sp_used = 0;
        for (const auto& cand : cands) {
            if (cand.any_used) {
                ++sp_used;
                auto& sp = subpools_[cand.sp_idx];
                sp.borrowed_slots = cand.evict_slots;
                sp.active_slots   = sp.n_slots - cand.evict_slots;
                if (borrow_res_summary_.n_sp_stats < kMaxBorrowSubpoolStats) {
                    size_t placed = 0;
                    for (const auto& cc : cand.cols) placed += cc.used_bytes;
                    auto& st = borrow_res_summary_.sp_stats[borrow_res_summary_.n_sp_stats++];
                    st.group          = sp.group;
                    st.borrowed_slots = cand.evict_slots;
                    st.n_slots        = sp.n_slots;
                    st.placed_bytes   = placed;
                    st.slot_cap_bytes = static_cast<size_t>(cand.evict_slots) * sp.expert_size;
                }
            }
        }
        borrow_res_summary_.total_bytes      = total_granted_bytes;
        borrow_res_summary_.borrowed_slots   = total_evict;
        borrow_res_summary_.total_pool_slots = total_pool_slots;
        borrow_res_summary_.subpools_used    = sp_used;
        borrow_d2h_est_ns_                   = 0.0;
        borrow_phase_ = BORROW_PHASE_DRAINING;
    }

    // Phase 2: drain any in-flight IO/DMA/pins in the borrowed tails, compact hot tail
    // residents into reserved head slots via batched D2D, and evict remaining tail residents
    // using the unified next_n_tok-aware eviction/demote logic.
    const uint32_t next_ntok = std::max<uint32_t>(1u, borrow_req_next_ntok_);
    const uint64_t cur_tok = token_.load(std::memory_order_relaxed);
    const double sole_cost = sole_miss_cost();
    const double est_d2h_ns = (dma_lat_ema_ns_.load(std::memory_order_relaxed) > 0.0)
        ? dma_lat_ema_ns_.load(std::memory_order_relaxed) : 200'000.0;
    constexpr double kBorrowD2HBudgetNs = 50'000'000.0; // 50 ms soft cap per borrow
    stats_.snapshot_lfu_scores(lfu_snap_);

    bool all_quiescent = true;
    for (const auto& sp : subpools_) {
        if (sp.pool != borrow_target_pool_ || sp.borrowed_slots == 0) continue;
        const uint32_t h_lo = sp.slot_begin;
        const uint32_t b_lo = sp.slot_begin + sp.active_slots;
        const uint32_t b_hi = sp.slot_begin + sp.n_slots;
        const uint32_t lower_pool = next_tier_pool(sp.group, sp.pool);
        const double cap_pressure = policy_cfg_.adaptive_pressure ? group_capacity_pressure(sp.group) : 0.0;
        const double eff_ram_rep_mult = policy_cfg_.adaptive_pressure
            ? (policy_cfg_.ram_replica_mult + (0.04 - policy_cfg_.ram_replica_mult) * cap_pressure)
            : policy_cfg_.ram_replica_mult;

        if (topo_ && sp.group < topo_->groups.size()) {
            const auto& g_layers = topo_->groups[sp.group].layers;
            const uint32_t n_exp = topo_->group_n_expert(sp.group);

            struct resident_entry_t {
                uint32_t layer = 0;
                uint32_t expert = 0;
                uint32_t slot = 0;
                double   val = 0.0;
                bool     is_empty = false;
                bool     has_lower = false;
            };

            std::vector<resident_entry_t> tail_ready;
            for (uint32_t L : g_layers) {
                for (uint32_t e = 0; e < n_exp; ++e) {
                    const uint32_t s = dir_->find(L, e, sp.pool);
                    if (s == SLOT_UNASSIGNED || s < b_lo || s >= b_hi) continue;
                    const uint64_t w = slots_[s].load();
                    if (slot_word_state(w) == SLOT_READY && slot_word_refcount(w) == 0) {
                        resident_entry_t re;
                        re.layer = L;
                        re.expert = e;
                        re.slot = s;
                        re.has_lower = has_replica_in_lower_tier(sp.group, sp.pool, L, e);
                        re.val = eval_slot_evict_value(L, e, sp.pool, sp.group, cur_tok, next_ntok,
                                                       1.0, 1u, cap_pressure, eff_ram_rep_mult, sole_cost);
                        tail_ready.push_back(re);
                    }
                }
            }

            // Sort tail residents hottest-first so D2D compaction and D2H budget preserve the hottest experts.
            std::sort(tail_ready.begin(), tail_ready.end(), [](const resident_entry_t& a, const resident_entry_t& b) {
                return a.val > b.val;
            });

            // Step 1: In-device batched D2D compaction of hot tail residents into empty or drop-eligible cold head slots.
            const pool_dma_d2d_batch_fn d2d_fn = (sp.pool > 0 && sp.pool <= MAX_DEVICE_POOLS)
                ? pool_dma_d2d_batch_[sp.pool - 1] : nullptr;
            const bool can_d2d = !tail_ready.empty() && !sp.cols.empty() &&
                                 ((d2d_fn && sp.dev_buf) || (sp.host_mapped && sp.base));

            std::vector<bool> tail_compacted(tail_ready.size(), false);
            if (can_d2d && sp.active_slots > 0) {
                std::vector<resident_entry_t> head_cands;
                for (uint32_t s = h_lo; s < b_lo; ++s) {
                    if (slot_word_state(slots_[s].load()) == SLOT_EMPTY) {
                        resident_entry_t hc;
                        hc.slot = s;
                        hc.val = 0.0;
                        hc.is_empty = true;
                        head_cands.push_back(hc);
                    }
                }
                for (uint32_t L : g_layers) {
                    for (uint32_t e = 0; e < n_exp; ++e) {
                        const uint32_t s = dir_->find(L, e, sp.pool);
                        if (s == SLOT_UNASSIGNED || s < h_lo || s >= b_lo) continue;
                        const uint64_t w = slots_[s].load();
                        if (slot_word_state(w) != SLOT_READY || slot_word_refcount(w) != 0) continue;
                        const bool has_lower = has_replica_in_lower_tier(sp.group, sp.pool, L, e);
                        // Only displace an occupied head slot if it is zero-cost drop or drop-eligible sole copy,
                        // so D2D compaction never silently loses a sole copy that deserves D2H writeback.
                        const bool safe_to_displace = (lower_pool == UINT32_MAX) || has_lower ||
                            !should_demote_vram_sole(L, e, next_ntok, cap_pressure, sole_cost, nullptr);
                        if (!safe_to_displace) continue;
                        resident_entry_t hc;
                        hc.layer = L;
                        hc.expert = e;
                        hc.slot = s;
                        hc.is_empty = false;
                        hc.has_lower = has_lower;
                        hc.val = eval_slot_evict_value(L, e, sp.pool, sp.group, cur_tok, next_ntok,
                                                       1.0, 1u, cap_pressure, eff_ram_rep_mult, sole_cost);
                        head_cands.push_back(hc);
                    }
                }
                std::sort(head_cands.begin(), head_cands.end(), [](const resident_entry_t& a, const resident_entry_t& b) {
                    if (a.is_empty != b.is_empty) return a.is_empty > b.is_empty;
                    return a.val < b.val;
                });

                struct d2d_move_pair_t {
                    size_t           tail_idx = 0;
                    resident_entry_t tail;
                    resident_entry_t head;
                };
                std::vector<d2d_move_pair_t> pairs;
                std::vector<pool_d2d_copy_t> batch_copies;
                size_t hi_idx = 0;
                for (size_t ti = 0; ti < tail_ready.size() && hi_idx < head_cands.size(); ++ti) {
                    const auto& t = tail_ready[ti];
                    const auto& h = head_cands[hi_idx];
                    if (!h.is_empty && t.val <= h.val * 1.05) break;
                    if (!slots_[t.slot].begin_evict()) {
                        all_quiescent = false;
                        continue;
                    }
                    if (h.is_empty) {
                        if (slot_word_state(slots_[h.slot].load()) != SLOT_EMPTY) {
                            slots_[t.slot].begin_reload();
                            slots_[t.slot].mark_ready();
                            ++hi_idx;
                            continue;
                        }
                        slots_[h.slot].begin_reload();
                    } else {
                        if (!slots_[h.slot].begin_evict()) {
                            slots_[t.slot].begin_reload();
                            slots_[t.slot].mark_ready();
                            ++hi_idx;
                            continue;
                        }
                        dir_->clear(h.layer, h.expert, sp.pool);
                        if (h.slot < prefetched_slot_.size()) prefetched_slot_[h.slot] = 0;
                        slots_[h.slot].begin_reload();
                        if (h.has_lower) {
                            n_nine_zero_cost_evicts_.fetch_add(1, std::memory_order_relaxed);
                        } else if (lower_pool != UINT32_MAX) {
                            n_vram_direct_drops_.fetch_add(1, std::memory_order_relaxed);
                        }
                        ++borrow_res_summary_.direct_dropped;
                    }
                    const uint32_t src_local = t.slot - sp.slot_begin;
                    const uint32_t dst_local = h.slot - sp.slot_begin;
                    for (const auto& col : sp.cols) {
                        pool_d2d_copy_t cp;
                        cp.dev_buf = sp.dev_buf;
                        cp.src_off = col.off + static_cast<size_t>(src_local) * col.stride;
                        cp.dst_off = col.off + static_cast<size_t>(dst_local) * col.stride;
                        cp.bytes   = col.stride;
                        batch_copies.push_back(cp);
                    }
                    pairs.push_back({ti, t, h});
                    ++hi_idx;
                }

                if (!pairs.empty()) {
                    bool d2d_ok = false;
                    if (d2d_fn && sp.dev_buf) {
                        d2d_ok = d2d_fn(batch_copies.data(), batch_copies.size());
                    } else if (sp.host_mapped && sp.base) {
                        for (const auto& cp : batch_copies) {
                            std::memmove(sp.base + cp.dst_off, sp.base + cp.src_off, cp.bytes);
                        }
                        d2d_ok = true;
                    }
                    if (d2d_ok) {
                        for (const auto& p : pairs) {
                            if (p.tail.slot < prefetched_slot_.size()) prefetched_slot_[p.tail.slot] = 0;
                            dir_->clear(p.tail.layer, p.tail.expert, sp.pool);
                            slots_[p.head.slot].mark_ready();
                            dir_->set(p.tail.layer, p.tail.expert, sp.pool, p.head.slot);
                            slots_[p.tail.slot].release_to_empty();
                            tail_compacted[p.tail_idx] = true;
                            ++borrow_res_summary_.d2d_compacted;
                        }
                    } else {
                        // Roll back failed D2D: free head targets and restore tail slots to READY
                        // so Step 2 cleanly evicts/demotes them.
                        for (const auto& p : pairs) {
                            slots_[p.head.slot].release_to_empty();
                            slots_[p.tail.slot].begin_reload();
                            slots_[p.tail.slot].mark_ready();
                        }
                    }
                }
            }

            // Step 2: Unified next_n_tok-driven eviction (D2H demote vs direct drop) for remaining tail residents.
            for (size_t ti = 0; ti < tail_ready.size(); ++ti) {
                if (tail_compacted[ti]) continue;
                const auto& t = tail_ready[ti];
                if (!slots_[t.slot].begin_evict()) {
                    all_quiescent = false;
                    continue;
                }
                if (t.slot < prefetched_slot_.size()) prefetched_slot_[t.slot] = 0;
                dir_->clear(t.layer, t.expert, sp.pool);
                while (slot_word_refcount(slots_[t.slot].load()) != 0) {
                    std::this_thread::yield();
                }

                if (lower_pool == UINT32_MAX || has_replica_in_lower_tier(sp.group, sp.pool, t.layer, t.expert)) {
                    if (lower_pool != UINT32_MAX) {
                        n_nine_zero_cost_evicts_.fetch_add(1, std::memory_order_relaxed);
                    }
                    slots_[t.slot].release_to_empty();
                    ++borrow_res_summary_.direct_dropped;
                    continue;
                }

                // VRAM sole copy: evaluate writeback vs drop using incoming next_n_tok (ub)
                // and unified RAM admission (alloc_or_evict with b_eff_override = next_ntok).
                double cand_val = 0.0;
                bool want_demote = should_demote_vram_sole(t.layer, t.expert, next_ntok,
                                                           cap_pressure, sole_cost, &cand_val);
                if (want_demote && (borrow_d2h_est_ns_ + est_d2h_ns > kBorrowD2HBudgetNs)) {
                    want_demote = false;
                }
                bool demoted = false;
                if (want_demote) {
                    const int32_t dst = alloc_or_evict(t.layer, t.expert, lower_pool,
                                                       UINT32_MAX, cand_val, 1.05, next_ntok);
                    if (dst >= 0) {
                        if (running_.load(std::memory_order_acquire)) {
                            if (submit_move(t.layer, t.expert, sp.pool, t.slot,
                                            lower_pool, static_cast<uint32_t>(dst),
                                            /*keep_src=*/false, /*high_priority=*/true)) {
                                dir_->transition(t.layer, t.expert, lower_pool, EXPERT_MOVING_IN,
                                                 static_cast<uint32_t>(dst));
                                borrow_d2h_est_ns_ += est_d2h_ns;
                                ++borrow_res_summary_.d2h_demoted;
                                demoted = true;
                                all_quiescent = false; // wait for drain_moves() to release t.slot
                            } else {
                                dir_->transition(t.layer, t.expert, lower_pool, EXPERT_ABSENT, SLOT_UNASSIGNED);
                                slots_[dst].release_to_empty();
                            }
                        } else {
                            // Synchronous fallback when scheduler worker is not running (e.g. unit tests).
                            const subpool_t* dsp = subpool_of_slot(dst);
                            bool sync_ok = (dsp != nullptr && dsp->cols.size() == sp.cols.size());
                            if (sync_ok) {
                                const pool_dma_read_fn rfn = (sp.pool > 0 && sp.pool <= MAX_DEVICE_POOLS)
                                    ? pool_dma_read_[sp.pool - 1] : nullptr;
                                const pool_dma_wait_fn wfn = (sp.pool > 0 && sp.pool <= MAX_DEVICE_POOLS)
                                    ? pool_dma_wait_[sp.pool - 1] : nullptr;
                                for (size_t c = 0; c < sp.cols.size() && sync_ok; ++c) {
                                    uint8_t* sptr = col_slice_ptr(sp, sp.cols[c], static_cast<int32_t>(t.slot));
                                    uint8_t* dptr = col_slice_ptr(*dsp, dsp->cols[c], dst);
                                    if (!sptr || !dptr || sp.cols[c].stride != dsp->cols[c].stride) {
                                        sync_ok = false; break;
                                    }
                                    if (rfn && sp.dev_buf) {
                                        pool_dma_token_t tok = rfn(sp.dev_buf, static_cast<size_t>(sptr - sp.base),
                                                                   dptr, sp.cols[c].stride);
                                        if (tok && wfn && !wfn(tok)) sync_ok = false;
                                    } else if (sp.host_mapped) {
                                        std::memcpy(dptr, sptr, sp.cols[c].stride);
                                    } else {
                                        sync_ok = false;
                                    }
                                }
                            }
                            if (sync_ok) {
                                slots_[dst].mark_ready();
                                dir_->set(t.layer, t.expert, lower_pool, static_cast<uint32_t>(dst));
                                slots_[t.slot].release_to_empty();
                                borrow_d2h_est_ns_ += est_d2h_ns;
                                ++borrow_res_summary_.d2h_demoted;
                                demoted = true;
                            } else {
                                dir_->transition(t.layer, t.expert, lower_pool, EXPERT_ABSENT, SLOT_UNASSIGNED);
                                slots_[dst].release_to_empty();
                            }
                        }
                    }
                }
                if (!demoted) {
                    slots_[t.slot].release_to_empty();
                    n_vram_direct_drops_.fetch_add(1, std::memory_order_relaxed);
                    ++borrow_res_summary_.direct_dropped;
                }
            }
        }

        for (uint32_t s = b_lo; s < b_hi; ++s) {
            const uint64_t w = slots_[s].load();
            const uint32_t st = slot_word_state(w);
            const uint32_t rc = slot_word_refcount(w);
            if (st == SLOT_EMPTY && rc == 0) continue;
            if (st == SLOT_FAILED && rc == 0) {
                slots_[s].release_to_empty();
                continue;
            }
            all_quiescent = false;
        }
    }

    if (all_quiescent) {
        finish_cmd(true);
    }
    return true;
}

void expert_scheduler::maybe_log_profile(bool force) {
    if (prof_interval_ns_ == 0) return;
    const uint64_t now = tsc_now();
    if (prof_start_tsc_ == 0) {
        prof_start_tsc_ = now;
        prof_last_tsc_ = now;
        if (!force) return;
    }
    if (!force && tsc_delta_ns(now - prof_last_tsc_) < prof_interval_ns_) return;
    const uint64_t lookups = n_lookups_.load(std::memory_order_relaxed);
    const uint64_t hits    = n_hits_.load(std::memory_order_relaxed);
    const uint64_t misses  = n_misses_.load(std::memory_order_relaxed);
    const uint64_t pf_iss  = n_prefetch_issued_.load(std::memory_order_relaxed);
    const uint64_t pf_hit  = n_prefetch_hits_.load(std::memory_order_relaxed);
    const uint64_t pf_wst  = n_prefetch_wasted_.load(std::memory_order_relaxed);
    const uint32_t dio_if  = dio_in_flight_.load(std::memory_order_relaxed);
    const uint64_t dlook   = lookups - prof_last_lookups_;
    const uint64_t dhit    = hits - prof_last_hits_;
    const uint64_t dmiss   = misses - prof_last_misses_;
    const uint64_t dpf     = pf_iss - prof_last_pf_iss_;
    if (!force && dlook == 0 && dpf == 0 && dio_if == 0) {
        prof_last_tsc_ = now;
        return;
    }
    const double elapsed_s   = static_cast<double>(tsc_delta_ns(now - prof_start_tsc_)) * 1e-9;
    const double hit_pct     = lookups ? (100.0 * static_cast<double>(hits) / static_cast<double>(lookups)) : 0.0;
    const double win_hit_pct = dlook ? (100.0 * static_cast<double>(dhit) / static_cast<double>(dlook)) : 0.0;
    const uint8_t reg_idx    = last_regime_.load(std::memory_order_relaxed) ? 1u : 0u;
    const char reg_ch        = reg_idx ? 'P' : 'D';
    const auto& bbr          = bbr_state_[reg_idx];
    const double ssd_bw      = ssd_bw_gbps_.load(std::memory_order_relaxed);
    const double ssd_ema_ms  = ssd_lat_ema_ns_.load(std::memory_order_relaxed) * 1e-6;
    const double ssd_base_ms = ssd_lat_base_ns_.load(std::memory_order_relaxed) * 1e-6;
    const double lag_ms      = telemetry_lag_ema_ns_.load(std::memory_order_relaxed) * 1e-6;
    const double bbr_ema_ms  = bbr.rtt_ema_ns * 1e-6;
    const double bbr_base_ms = bbr.rtt_base_ns * 1e-6;
    std::fprintf(stderr,
                 "[stream_moe] sched_prof t=%.1fs reg=%c look=%llu(+%llu) hit=%.1f%%(win=%.1f%%) "
                 "miss=%llu(+%llu) pf=%llu(+%llu,hit=%llu,wst=%llu) dio_if=%u(pf=%u) "
                 "ssd_cap=%u/%u hor=%u ssd_bw=%.2fGB/s ssd_lat=%.1f/%.1fms "
                 "bbr_if=%u bbr_rtt=%.1f/%.1fms lag=%.1fms\n",
                 elapsed_s, reg_ch,
                 static_cast<unsigned long long>(lookups), static_cast<unsigned long long>(dlook),
                 hit_pct, win_hit_pct,
                 static_cast<unsigned long long>(misses), static_cast<unsigned long long>(dmiss),
                 static_cast<unsigned long long>(pf_iss), static_cast<unsigned long long>(dpf),
                 static_cast<unsigned long long>(pf_hit), static_cast<unsigned long long>(pf_wst),
                 dio_if, dio_prefetch_in_flight_,
                 ssd_pf_cap_.load(std::memory_order_relaxed), ssd_pf_max_cap_,
                 ssd_pf_horizon_.load(std::memory_order_relaxed),
                 ssd_bw, ssd_ema_ms, ssd_base_ms,
                 bbr.max_if, bbr_ema_ms, bbr_base_ms, lag_ms);
    std::fflush(stderr);
    prof_last_lookups_ = lookups;
    prof_last_hits_    = hits;
    prof_last_misses_  = misses;
    prof_last_pf_iss_  = pf_iss;
    prof_last_tsc_     = now;
}

void global_expert_scheduler::worker_loop() {
    uint64_t last_activity_tsc = tsc_now();
    for (;;) {
        // Snapshot wake epoch BEFORE polling so no producer wake is ever lost.
        const uint32_t ep = wake_epoch_.load(std::memory_order_acquire);
        std::vector<expert_scheduler*> snap;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!running_.load(std::memory_order_acquire)) break;
            snap = schedulers_;
        }
        bool any = false;
        bool any_inflight_dio = false;
        bool any_active_work = false;
        bool any_warmup_pending = false;
        async_dio_engine* primary_dio = nullptr;

        for (auto* s : snap) {
            if (!s->is_running()) continue;
            async_dio_engine* dio = s->dio_engine();
            if (!dio) continue;
            if (!primary_dio) primary_dio = dio;
            aio_req_t* done[64];
            const uint32_t n = dio->wait_events(done, 64, 0, 0);
            if (n) any = true;
            for (uint32_t i = 0; i < n; ++i) {
                async_load_t* t = static_cast<async_load_t*>(done[i]->user_data);
                if (t->sched && t->sched->is_running()) {
                    t->sched->drain_completions(&done[i], 1);
                }
            }
        }
        const bool htod_throttled = !any;
        for (auto* s : snap) {
            if (s->is_running() && s->drain_htod(htod_throttled)) any = true;
        }
        for (auto* s : snap) {
            if (s->is_running() && s->accept_requests()) any = true;
        }
        for (auto* s : snap) {
            if (s->is_running()) s->drain_moves();
        }
        for (auto* s : snap) {
            if (s->is_running() && s->process_borrow_cmd()) any = true;
        }
        for (auto* s : snap) {
            if (s->is_running() && s->drain_telemetry()) any = true;
        }
        // 2d. Continuously refill SSD prefetch pipeline during long compute layers (e.g. prefill)
        for (auto* s : snap) {
            if (s->is_running()) s->refill_prefetch();
        }
        // 2e. Background .est-ordered startup warmup (fills free slots only, pauses during inference)
        for (auto* s : snap) {
            if (s->is_running() && s->refill_warmup()) any = true;
        }
        for (auto* s : snap) {
            if (!s->is_running()) continue;
            s->update_alpha();
            s->maybe_log_profile();
            if (s->has_inflight_dio())   any_inflight_dio = true;
            if (s->has_active_work() || s->has_pending_borrow()) any_active_work = true;
            if (s->has_warmup_pending()) any_warmup_pending = true;
        }
        if (any) {
            last_activity_tsc = tsc_now();
            continue;
        }
        // Event-driven wait: zero sleep_for(1ms) during active inference or in-flight IO.
        if (any_inflight_dio && primary_dio) {
            aio_req_t* done[64];
            const uint32_t n = primary_dio->wait_events(done, 64, 1, 1);
            if (n) {
                last_activity_tsc = tsc_now();
                for (uint32_t i = 0; i < n; ++i) {
                    async_load_t* t = static_cast<async_load_t*>(done[i]->user_data);
                    if (t->sched && t->sched->is_running()) {
                        t->sched->drain_completions(&done[i], 1);
                    }
                }
            }
        } else if (any_active_work || tsc_delta_ns(tsc_now() - last_activity_tsc) < 20'000'000ULL) {
            std::this_thread::yield();
        } else if (any_warmup_pending) {
            // Warmup is paused in post-inference cooldown; sleep briefly instead of parking forever.
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        } else if (running_.load(std::memory_order_acquire) &&
                   wake_epoch_.load(std::memory_order_acquire) == ep) {
            // Truly idle (no inference/IO for >20ms): park on WaitOnAddress/futex.
            slot_wait_addr(&wake_epoch_, &ep, sizeof(ep));
        }
    }
}

} // namespace stream_moe
