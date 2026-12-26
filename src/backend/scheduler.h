#pragma once

#include "backend/hw_profile.h"

// Route B expert scheduler (docs/Backend.md §5, docs/LLAMA_MOE_NO_MMAP_RESEARCH.md §4).
// Owns the bounded expert pool, streams expert slices from GGUF shards via DIO
// on a background thread, and exposes a blocking "pin" API consumed by the
// backend's graph_compute.
//
// Model-agnostic: operates purely on moe_model_topology_t read plans (standard
// llama.cpp MoE schema). Cross-platform: async_dio_engine (Win IOCP / POSIX
// pread) + slot.h wait/wake (WaitOnAddress / futex).
//
// Memory guarantee: the whole pool is committed once at init (fixed budget),
// so expert residency can never exceed `pool_bytes` - dense/KV/compute buffers
// are the only other allocations.

#include "loader/moe_loader.h"
#include "io/async_dio.h"
#include "io/staging_reader.h"
#include "pool/expert_stats.h"
#include "backend/slot.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace stream_moe {

// A device (non-RAM) expert region added on top of the CPU-RAM pool: one
// contiguous run of slot-aligned whole-expert blocks. When host_mapped is
// true, `base` is a host pointer and the scheduler can load/move expert bytes
// straight into it (Vulkan); when false, `base` is a device address and the
// bytes only move through the pool's DMA reader/writer (CUDA, or Vulkan
// without a host map).
struct vram_region_t {
    uint32_t  pool   = 1;   // device pool index (0 = CPU RAM is not a region)
    uint32_t  group  = 0;   // expert group this region serves
    uint8_t*  base   = nullptr;   // region base: host map, or device address
                                  // when host_mapped is false (nullptr -> skipped)
    bool      host_mapped = true; // false: base is a device address (DMA only)
    uint32_t  n_slots = 0;
    void*     buf    = nullptr;   // device buffer handle (executor tensor shells)
    std::string dev_name;         // optional backend device name ("CUDA0", "Vulkan0", ...) for hw_profile gating
};

struct expert_handle_t {
    int32_t  slot       = -1;
    uint32_t generation = 0;
    uint32_t layer      = 0;
    uint32_t expert     = 0;
    uint32_t pool       = 0;   // device pool index (0 = CPU RAM)
    bool     pinned     = false;
};

// ---- async move pipeline (M4) ---------------------------------------------
// A cross-pool expert move (v2r: device->RAM, or r2v: RAM->device) is executed
// by a dedicated move worker thread. The task carries per-column (src,dst) byte
// ranges resolved at submit time - the worker never touches the scheduler, it
// only memcpys. On completion the worker pushes the task to the done queue; the
// scheduler thread performs the control-plane tail (drain_moves).
struct sched_policy_cfg_t {
    // VRAM eviction scoring (default: adaptive pressure + clean-copy cushion + BBR move-RTT CC)
    double   vram_replica_mult    = 0.15;       // frequency-reversible penalty when lower replica exists
    bool     vram_use_dmod        = true;       // divide VRAM score by pow(d_mod, vram_dmod_pow)
    double   vram_dmod_pow        = 0.50;
    // RAM eviction scoring when VRAM replica exists
    double   ram_replica_mult     = 0.15;       // base penalty (scales down toward 0.04 under capacity pressure)
    bool     ram_replica_inv_lfu  = false;      // false: ram_val * eff_ram_replica_mult
    // VRAM direct drop (skip D2H demote when victim LFU <= eff_thresh and no lower replica)
    double   vram_drop_lfu_thresh = 0.5;        // <0 disabled; scaled by capacity pressure when adaptive_pressure=true
    // Reactive promotion (maybe_promote_reactive)
    double   promo_admit_margin   = 1.5;
    uint32_t promo_max_if         = 2u;
    double   promo_min_lfu        = 0.0;
    bool     bbr_promo_cc         = true;       // BBR-style online move-lag congestion control
    // Adaptive capacity-pressure gating (static headroom + post-fill capacity miss EMA)
    bool     adaptive_pressure    = true;
    // Target zero-cost evictable VRAM slots (free + unpinned lower-backed replicas) per group
    uint32_t vram_clean_cushion   = 12u;        // 0 disables proactive clean-copy D2H
    // Scale move_worker inflight pipeline depth from hw_profile PCIe bandwidth & expert size
    bool     dynamic_move_inflight = true;
};

class expert_scheduler;
struct move_task_t {
    uint32_t layer = 0, expert = 0;
    uint32_t src_pool = 0, src_slot = 0;
    uint32_t dst_pool = 0, dst_slot = 0;
    uint64_t req_tsc = 0;        // [TMR] submit time
    uint64_t exec_start_tsc = 0; // [TMR] actual DMA enqueue start
    uint64_t done_tsc = 0;       // [TMR] DMA/memcpy finished
    bool     high_priority = true; // demand/demote > speculative prefetch
    uint8_t  regime = 0;           // 0 = DECODE (B < 16), 1 = PREFILL (B >= 16)
    bool failed = false;       // set by the move worker when a column could
                               // not be copied (no DMA path / DMA error);
                               // drain_moves then fails the dst slot instead
                               // of marking it READY.
    bool keep_src = false;     // NINE: when true (RAM->VRAM promotion/prefetch),
                               // src_slot stays READY + pinned during copy and
                               // is unpinned (not released) on completion.
    struct copy_t {
        const uint8_t* src = nullptr;   // column slice source (resolved)
        uint8_t*       dst = nullptr;   // column slice destination (resolved)
        size_t         bytes = 0;
        // v2r DMA: when the source lives on a device (vram) region, copying by
        // host memcpy reads the rebar map at ~0.02 GB/s (unusable). Instead the
        // worker dispatches to the source pool's registered DMA reader (see
        // set_pool_dma_read; transfer-queue on vulkan, cudaMemcpyDtoH on cuda)
        // into the dst. `dev_buf` = the source region's device buffer (null =>
        // RAM src, plain memcpy); `dev_off` = byte offset inside that buffer (=
        // src - region base, since a vram region's host map starts at buffer
        // offset 0). A host-mapped device pool without a registered reader
        // falls back to the host-map memcpy; a non-host-mapped pool (CUDA)
        // without a reader has no host map to fall back to, so the worker
        // logs an error and skips the column instead of memcpying a device
        // address on the host.
        void*  dev_buf = nullptr;
        size_t dev_off = 0;
        // r2v DMA: when the DESTINATION lives on a device region, the worker
        // dispatches to the destination pool's registered DMA writer (CUDA
        // HtoD; Vulkan HtoD via the transfer queue, or a memcpy when the
        // Vulkan dst is host-mapped). `dst_dev_buf` = the destination
        // region's device buffer (null => RAM dst, plain memcpy);
        // `dst_dev_off` = byte offset inside it (= dst - region base).
        void*  dst_dev_buf = nullptr;
        size_t dst_dev_off = 0;
    };
    std::vector<copy_t> cols;  // one per tensor column
    expert_scheduler* owner = nullptr;  // scheduler owning both pools
};

// One in-flight expert load. The ringbuffer element is a contiguous 4K-aligned
// block [async_load_t header][staging data area]; `staging` points into that
// data area (0-sized for v2 which DIOs straight into the slot). `reqs` holds
// one async DIO request per sector-aligned slice; `pending` counts down to
// zero (IOCP has no batch-completion - we aggregate ourselves). One pool per
// model (draft/main sizes differ; even one may be v2 and the other original).
// `sched` names the owning pool so shared-dio completions are dispatched to it.
struct async_load_t {
    uint32_t layer = 0, expert = 0, pool = 0, slot = 0;
    expert_read_plan_t plan;
    int pending = 0;
    bool failed = false;
    bool direct = false;      // v2: reqs read straight into the slot
    bool is_prefetch = false; // true when issued speculatively by proactive prefetcher
    bool is_warmup   = false; // true when issued by startup .est-ordered warmup
    uint8_t staging_mask = 0; // per-slice (bit s) 1 = this slice went to staging
    uint32_t read_bytes = 0;  // total file bytes read across all slices
                               // (plan.direct but the destination was not 4K
                               // aligned -> runtime fallback; drain memcpys it)
    uint8_t* staging = nullptr;
    // wake-once (2026-09): this load belongs to a layer batch; on completion
    // (mark_ready) we fetch_add the owner's counter and wake it.
    // (2026-09-05 M5: the per-load batch word is retired - the scheduler's
    // single active slot owns all completion accounting via active_settle /
    // drain; this field stays as history and is no longer written or read.)
    std::atomic<uint32_t>* batch_ready = nullptr;
    uint64_t req_tsc = 0;     // [TMR] raw TSC: async load requested
    uint64_t dio_tsc = 0;     // [TMR] raw TSC: all DIO reads completed
    uint64_t done_tsc = 0;    // [TMR] raw TSC: drain settled the slot
    class expert_scheduler* sched = nullptr;
    aio_req_t reqs[MAX_SUB_TENSORS_PER_EXPERT];
};

class expert_scheduler {
public:
    expert_scheduler() = default;
    ~expert_scheduler();

    expert_scheduler(const expert_scheduler&) = delete;
    expert_scheduler& operator=(const expert_scheduler&) = delete;

    // Allocate the fixed pool and open the DIO engine/files. `pool_bytes` is the
    // hard cap on CPU-RAM expert residency (e.g. 70GB). `vregions` adds
    // host-mapped device (VRAM) regions as extra slot runs on top of the RAM
    // sub-pools - each region is one contiguous run of slot-aligned whole-expert
    // blocks serving one expert group (pool index 1, 2, ...). Call before
    // start(). RAM behaviour is unchanged when `vregions` is empty.
    bool init(const moe_model_topology_t& topo, async_dio_engine& dio,
              const std::vector<dio_file_t*>& files, size_t pool_bytes,
              const std::vector<vram_region_t>& vregions = {});

    // A single process-wide scheduler thread drives all pools (multi-model:
    // main + draft). start() registers this pool with it; stop() unregisters.
    void start();
    void stop();

    // Worker-driven execution hooks (called by the global scheduler thread):
    //  - drain_completions: finish IO completions dispatched to this pool by
    //    their owner (shared-dio completions carry the owning pool in the task)
    //  - accept_requests: pop the MPSC alloc queue and submit async loads
    //  - update_alpha: adapt eviction blend from hit-rate EMA
    void drain_completions(aio_req_t** done, uint32_t n);
    bool accept_requests();
    bool drain_telemetry();
    void refill_prefetch();
    bool refill_warmup();
    bool has_warmup_pending() const {
        return !warmup_finished_.load(std::memory_order_acquire) &&
               warmup_enabled_.load(std::memory_order_relaxed) &&
               warmup_armed_.load(std::memory_order_acquire);
    }
    void update_alpha();
    void maybe_log_profile(bool force = false);
    bool is_running() const { return running_.load(std::memory_order_relaxed); }
    bool has_inflight_dio() const { return dio_in_flight_.load(std::memory_order_relaxed) > 0; }
    bool has_active_work() const {
        return active_present_ || moves_in_flight_.load(std::memory_order_relaxed) > 0 || !htod_pending_.empty();
    }
    // The DIO engine this pool submits loads to. Pools share one engine in
    // production (route_b_inject); tests use their own. The global worker polls
    // each pool's engine and dispatches completions by owner (async_load_t::sched).
    async_dio_engine* dio_engine() const { return dio_; }

    // Compute-side API (called from graph_compute). Batch semantics (2026-09):
    // one call = one whole layer's active expert set. `needed` is a bitmap over
    // experts of `layer` (bit e set => expert e is needed); `await` is the
    // exec-side wake-once counter. Blocks until EVERY needed expert is READY
    // (requesting the missing subset as ONE batch message), then pins each and
    // fills `out` with one expert_handle_t per SET bit (indexed in ascending
    // expert order). Returns the number of needed experts, or -1 on failure.
    int32_t pin_layer(uint32_t layer, const uint64_t* needed, batch_await_t& await,
                      expert_handle_t* out, uint32_t out_cap,
                      uint32_t* out_hits = nullptr, uint32_t* out_misses = nullptr);

    // Non-blocking telemetry publishers (compute thread -> scheduler thread).
    // Preallocated ring: zero runtime heap allocation, drops on overflow.
    void publish_layer_ids(uint32_t layer, uint32_t batch_seq, uint32_t n_t, uint64_t tsc_ids,
                           const uint16_t* experts, const uint16_t* counts, uint16_t n_active,
                           const uint16_t* tok_ids = nullptr, uint16_t markov_n_tok = 0, uint8_t markov_k = 0);
    void publish_layer_timing(uint32_t layer, uint32_t batch_seq, uint32_t n_t,
                              uint64_t tsc_pin_start, uint64_t tsc_pin_done, uint64_t tsc_exec_done,
                              uint32_t n_hit, uint32_t n_miss);

    // Release a pin (refcount--); slot becomes evictable at 0.
    void unpin(const expert_handle_t& h);

    // ---- async move pipeline (M4) ----
    // Queue a cross-pool move (v2r / r2v) for the move worker. Per-column
    // (src,dst,bytes) are resolved here from the owning sub-pools. Returns false
    // when either slot is not in this scheduler or column resolution fails.
    // Scheduler-thread only (the caller already holds the exclusive slots).
    bool submit_move(uint32_t layer, uint32_t expert,
                     uint32_t src_pool, uint32_t src_slot,
                     uint32_t dst_pool, uint32_t dst_slot,
                     bool keep_src = false,
                     bool high_priority = true);
    // Control-plane tail for finished moves: called by the global worker loop
    // after the move worker reports completions. dst slot -> READY + dir READY;
    // src slot released for reuse. Single-threaded (global scheduler thread).
    void drain_moves();

    // Multi-subpool prefill arena tail-slot borrowing (control-plane synchronized).
    // Route-B calls borrow_device_regions() for large prefill ubatches (n_tok > resident_ub)
    // and release_device_regions() when returning to decode or shrinking.
    static constexpr size_t kBorrowRegionCount = 7; // carry1, carryN, sync, scratch, xfer, moe_base, moe_bump
    static constexpr size_t kMaxBorrowSubpoolStats = 16;
    struct borrowed_region_grant_t {
        void*    dev_buf       = nullptr; // ggml_backend_buffer_t of the owning subpool
        uint8_t* base_ptr      = nullptr; // exact device address (sp.base + base_off)
        size_t   base_off      = 0;       // byte offset inside dev_buf
        size_t   size          = 0;       // granted byte size (4096-aligned)
        uint32_t subpool_index = UINT32_MAX;
        uint32_t group_index   = UINT32_MAX;
        uint32_t col_index     = 0;
    };
    struct subpool_borrow_stat_t {
        uint32_t group          = 0;
        uint32_t borrowed_slots = 0;
        uint32_t n_slots        = 0;
        size_t   placed_bytes   = 0;
        size_t   slot_cap_bytes = 0;
    };
    struct borrow_summary_t {
        size_t   total_bytes      = 0;
        uint32_t borrowed_slots   = 0;
        uint32_t total_pool_slots = 0;
        uint32_t subpools_used    = 0;
        uint32_t d2d_compacted    = 0;
        uint32_t d2h_demoted      = 0;
        uint32_t direct_dropped   = 0;
        subpool_borrow_stat_t sp_stats[kMaxBorrowSubpoolStats]{};
        uint32_t n_sp_stats       = 0;
    };
    bool borrow_device_regions(const char* dev_name,
                               const size_t region_sizes[kBorrowRegionCount],
                               uint32_t max_pct,
                               uint32_t next_n_tok,
                               borrowed_region_grant_t out_grants[kBorrowRegionCount],
                               borrow_summary_t* out_summary = nullptr);
    void release_device_regions(const char* dev_name);
    bool process_borrow_cmd();
    bool has_pending_borrow() const {
        return borrow_pending_.load(std::memory_order_acquire);
    }
    // Poll the HtoD-pending list (Phase 2, global scheduler thread): settle
    // every load whose staging -> device copies all completed. Returns true
    // when anything settled.
    bool drain_htod(bool throttled = false);

    // ---- async DMA callbacks (multi-backend, Phase 2) ----------------------
    // A device (vram) expert source is copied by the move worker through a
    // per-pool DMA read callback, not a host memcpy of the rebar map (~0.02
    // GB/s host read vs ~14 GB/s via the backend's transfer queue). The
    // callbacks are registered by the pool owner (route_b_inject) at bind
    // time: pool 0 (CPU RAM) never uses them, every non-RAM pool may have
    // its own (vulkan and cuda each provide their own; both can coexist).
    // The scheduler stays backend-agnostic - it only dispatches
    // (pool, dev_buf, off, dst/src, bytes) to the registered callbacks.
    //
    // Async contract (Phase 2): the read/write callbacks ENQUEUE a copy and
    // return a completion token (nullptr = already complete, e.g. CPU
    // memcpy / sync Vulkan read). They never block. The caller observes
    // completion through the wait callback (blocking reap: waits, then
    // destroys the token) or the poll callback (non-blocking check; the
    // token stays valid until wait reaps it). A missing reader/writer falls
    // back to a plain host memcpy of the host map - but only for host-mapped
    // pools; a non-host-mapped pool (CUDA) has no host map, so a missing
    // callback there is a setup error and the copy is skipped (logged).
    using pool_dma_token_t = void*;
    using pool_dma_read_fn  = pool_dma_token_t (*)(void* dev_buf, size_t off, void* dst, size_t bytes);
    using pool_dma_write_fn = pool_dma_token_t (*)(void* dev_buf, size_t off, const void* src, size_t bytes);
    using pool_dma_wait_fn  = bool (*)(pool_dma_token_t token);
    using pool_dma_poll_fn  = bool (*)(pool_dma_token_t token);
    struct pool_d2d_copy_t {
        void*  dev_buf = nullptr;
        size_t src_off = 0;
        size_t dst_off = 0;
        size_t bytes   = 0;
    };
    using pool_dma_d2d_batch_fn = bool (*)(const pool_d2d_copy_t* copies, size_t n);
    void set_pool_dma_read(uint32_t pool, pool_dma_read_fn fn) {
        if (pool > 0 && pool <= MAX_DEVICE_POOLS) pool_dma_read_[pool - 1] = fn;
    }
    void set_pool_dma_write(uint32_t pool, pool_dma_write_fn fn) {
        if (pool > 0 && pool <= MAX_DEVICE_POOLS) pool_dma_write_[pool - 1] = fn;
    }
    void set_pool_dma_wait(uint32_t pool, pool_dma_wait_fn fn) {
        if (pool > 0 && pool <= MAX_DEVICE_POOLS) pool_dma_wait_[pool - 1] = fn;
    }
    void set_pool_dma_poll(uint32_t pool, pool_dma_poll_fn fn) {
        if (pool > 0 && pool <= MAX_DEVICE_POOLS) pool_dma_poll_[pool - 1] = fn;
    }
    void set_pool_dma_d2d_batch(uint32_t pool, pool_dma_d2d_batch_fn fn) {
        if (pool > 0 && pool <= MAX_DEVICE_POOLS) pool_dma_d2d_batch_[pool - 1] = fn;
    }

    // Bitmap helpers (bit e of a layer's expert bitmap).
    static bool bit_test(const uint64_t* bm, uint32_t e) { return (bm[e >> 6] >> (e & 63)) & 1ull; }
    static void bit_set(uint64_t* bm, uint32_t e) { bm[e >> 6] |= (1ull << (e & 63)); }
    static void bit_clear(uint64_t* bm, uint32_t e) { bm[e >> 6] &= ~(1ull << (e & 63)); }
    static uint32_t bit_count(const uint64_t* bm, uint32_t n_experts) {
        uint32_t c = 0;
        for (uint32_t e = 0; e < n_experts; ++e) c += bit_test(bm, e);
        return c;
    }

    // Sub-pool layout (docs/MULTI_SUBPOOL.md §1a): the pool is struct-of-array.
    // One COLUMN per expert tensor (gate_up / down / ...); a slot (a resident
    // expert) spans one slice in every column at the same local index. Column c
    // slice for local slot i sits at `base + col[c].off + i * col[c].stride`.
    // RAM sub-pool regions come first (pool 0), device (VRAM) regions follow.
    struct column_t {
        uint32_t index = 0;      // column index within the sub-pool (== group topo column)
        std::string tag;         // gate_up / gate / up / down
        size_t   off    = 0;     // byte offset of this column within the sub-pool region
        size_t   stride = 0;     // compact per-expert slice bytes
        bool     direct() const { return stride % 4096 == 0; }  // slice dst always 4K-aligned
    };
    struct subpool_t {
        uint32_t pool       = 0;   // 0 = CPU RAM, 1 = first device, ...
        uint32_t group      = 0;
        uint32_t slot_begin     = 0;
        uint32_t n_slots        = 0;   // immutable physical cache slot count (for column geometry)
        uint32_t active_slots   = 0;   // current allocatable cache slots (<= n_slots; reduced during prefill tail borrow)
        uint32_t borrowed_slots = 0;   // n_slots - active_slots currently lent to route_b_chain prefill arena
        uint32_t n_scratch      = 0;   // transient decode tail slots [n_slots, n_slots + n_scratch), compute-thread owned
        size_t   expert_size = 0;  // total bytes per expert = sum of column strides
        uint8_t* base       = nullptr;   // region base (RAM pool, vram host map,
                                          // or a device address when !host_mapped)
        bool     host_mapped = true;     // false: base is a device address (DMA only)
        void*    dev_buf    = nullptr;   // device buffer handle (executor shells)
        std::vector<column_t> cols;      // per-tensor SoA columns (ORDER, group topo order)
        std::unique_ptr<std::atomic<bool>> scratch_busy; // non-blocking compute-thread guard for tail scratch slots
        // Column (off, stride) of the branch tag in this sub-pool, else false.
        bool column_of(const std::string& tag, size_t& off, size_t& stride) const {
            for (const auto& c : cols) {
                if (c.tag == tag) { off = c.off; stride = c.stride; return true; }
            }
            return false;
        }
        // Column offset/stride by topo column index (matches group.columns order).
        bool column_at(size_t idx, size_t& off, size_t& stride) const {
            if (idx >= cols.size()) return false;
            off = cols[idx].off; stride = cols[idx].stride; return true;
        }
        uint8_t* col_slice(const column_t& c, uint32_t slot) const {
            return base + c.off + static_cast<size_t>(slot - slot_begin) * c.stride;
        }
        size_t total_bytes() const {
            if (cols.empty()) return 0;
            const auto& last = cols.back();
            return last.off + static_cast<size_t>(n_slots + n_scratch) * last.stride;
        }
        size_t last_col_stride() const {
            return cols.empty() ? 0 : cols.back().stride;
        }
    };
    // Group index owning `layer`, or (uint32_t)-1.
    uint32_t group_of(uint32_t layer) const;
    // CPU-RAM sub-pool of `group` (the executor host path), or nullptr when the
    // group has no RAM region. Device regions of the group are later in the
    // sub-pool list.
    const subpool_t* ram_subpool(uint32_t group) const;
    // Sub-pool (region) owning global slot `slot`, or nullptr.
    const subpool_t* subpool_of_slot(int32_t slot) const;
    // The first attached (non-RAM) region of `group`, or nullptr.
    const subpool_t* vram_subpool(uint32_t group) const {
        for (const auto& sp : subpools_) if (sp.pool != 0 && sp.group == group) return &sp;
        return nullptr;
    }
    const subpool_t* subpool_at(size_t idx) const { return &subpools_[idx]; }
    size_t subpools_count() const { return subpools_.size(); }

    // Raw slot memory for a pinned/resident slot (compute side).
    uint8_t* col_slice_ptr(const subpool_t& sp, const column_t& c, int32_t slot) const {
        return sp.base + c.off + static_cast<size_t>(slot - static_cast<int32_t>(sp.slot_begin)) * c.stride;
    }
    // Raw slice memory of `slot` for column index `col` (SoA; an expert spans
    // columns, so there is no single slot base anymore).
    uint8_t* slot_col_mem(int32_t slot, uint32_t col) const {
        if (slot < 0 || slot >= static_cast<int32_t>(num_slots_)) return nullptr;
        for (const auto& sp : subpools_) {
            if (slot >= static_cast<int32_t>(sp.slot_begin) && slot < static_cast<int32_t>(sp.slot_begin + sp.n_slots)) {
                if (col >= sp.cols.size()) return nullptr;
                return col_slice_ptr(sp, sp.cols[col], slot);
            }
        }
        return nullptr;
    }
    // Current slot index for (layer, expert) in any pool, or -1 if not resident.
    int32_t slot_of(uint32_t layer, uint32_t expert) const {
        uint32_t pool = 0;
        uint32_t s = dir_->scan(layer, expert, &pool);
        return s == SLOT_UNASSIGNED ? -1 : static_cast<int32_t>(s);
    }
    // Current READY slot index for (layer, expert) in a specific pool, or -1.
    int32_t slot_in_pool(uint32_t layer, uint32_t expert, uint32_t pool) const {
        if (!dir_ || pool >= n_pools_) return -1;
        const uint32_t s = dir_->find(layer, expert, pool);
        return s == SLOT_UNASSIGNED ? -1 : static_cast<int32_t>(s);
    }
    void set_prefetch_enabled(bool en) { prefetch_enabled_.store(en, std::memory_order_relaxed); }
    void set_warmup_enabled(bool en)   { warmup_enabled_.store(en, std::memory_order_relaxed); }
    void arm_warmup();
    void wait_warmup();
    void unpin_slot(int32_t slot) {
        if (slot >= 0 && slot < static_cast<int32_t>(num_slots_)) slots_[slot].unpin();
    }
    // Executor address of `name`'s tensor slices inside `sp` (SoA column
    // geometry): every expert slice of that branch lives in one column; slot s
    // (global) reads at `col base + (s - sp.slot_begin) * stride`. Returns the
    // column offset within the region + compact per-expert stride.
    // name is the full tensor name (e.g. "blk.5.ffn_gate_exps.weight").
    bool column_layout(const expert_scheduler::subpool_t& sp, const std::string& name,
                       size_t& col_off, size_t& stride, uint32_t& col_index) const {
        std::string tag;
        if (name.find("gate_up") != std::string::npos) tag = "gate_up";
        else if (name.find("ffn_gate_exps") != std::string::npos) tag = "gate";
        else if (name.find("ffn_up_exps") != std::string::npos) tag = "up";
        else if (name.find("down_exps") != std::string::npos) tag = "down";
        else if (name.find("attn_v_exps") != std::string::npos) tag = "attn_v";
        else return false;
        for (const auto& c : sp.cols) {
            if (c.tag == tag) { col_off = c.off; stride = c.stride; col_index = c.index; return true; }
        }
        return false;
    }
    const moe_model_topology_t& topology() const { return *topo_; }

    // Telemetry (feeds profiler hits and dynamic lag profile).
    uint64_t total_lookups()          const { return n_lookups_.load(std::memory_order_relaxed); }
    uint64_t ram_hits()               const { return n_hits_.load(std::memory_order_relaxed); }
    uint64_t disk_misses()            const { return n_misses_.load(std::memory_order_relaxed); }
    uint64_t nine_zero_cost_evicts()  const { return n_nine_zero_cost_evicts_.load(std::memory_order_relaxed); }
    uint64_t prefetch_issued()        const { return n_prefetch_issued_.load(std::memory_order_relaxed); }
    uint64_t prefetch_hits()          const { return n_prefetch_hits_.load(std::memory_order_relaxed); }
    uint64_t prefetch_wasted()        const { return n_prefetch_wasted_.load(std::memory_order_relaxed); }
    uint64_t pool_hits(uint32_t pool) const { return pool < 8 ? n_pool_hits_[pool].load(std::memory_order_relaxed) : 0; }
    uint64_t pin_stalls()             const { return n_pin_stalls_.load(std::memory_order_relaxed); }
    uint64_t pin_stall_ns()           const { return pin_stall_ns_.load(std::memory_order_relaxed); }
    uint32_t prefetch_budget()        const { return prefetch_budget_.load(std::memory_order_relaxed); }
    uint64_t telemetry_drops()        const { return telemetry_.drops(); }
    uint64_t telemetry_events()       const { return n_telemetry_events_.load(std::memory_order_relaxed); }
    uint64_t moves_r2v()              const { return n_moves_r2v_.load(std::memory_order_relaxed); }
    uint64_t moves_v2r()              const { return n_moves_v2r_.load(std::memory_order_relaxed); }
    uint64_t vram_direct_drops()      const { return n_vram_direct_drops_.load(std::memory_order_relaxed); }
    uint64_t vram_clean_copies()      const { return n_vram_clean_copies_.load(std::memory_order_relaxed); }
    uint64_t alloc_evict_stalls()     const { return n_alloc_evict_stalls_.load(std::memory_order_relaxed); }
    uint32_t move_pipeline_cap(uint8_t regime = 0u) const { return compute_move_pipeline_cap(regime); }
    uint32_t bbr_max_if(uint8_t regime) const { return bbr_state_[regime ? 1u : 0u].max_if; }
    double   bbr_admit_margin(uint8_t regime) const { return bbr_state_[regime ? 1u : 0u].admit_margin; }
    double   bbr_window_alpha(uint8_t regime) const { return bbr_state_[regime ? 1u : 0u].window_alpha; }
    double   estimate_layer_prior_ns(uint32_t n_t) const;
    double   estimate_layer_window_ns(uint32_t n_t) const { return estimate_layer_ns(n_t); }
    void     set_policy_cfg(const sched_policy_cfg_t& cfg) {
        policy_cfg_ = cfg;
        bbr_state_[0].max_if = cfg.promo_max_if;
        bbr_state_[0].admit_margin = cfg.promo_admit_margin;
        bbr_state_[0].window_alpha = 0.45;
        bbr_state_[1].max_if = std::max<uint32_t>(cfg.promo_max_if, 8u);
        bbr_state_[1].admit_margin = std::min(cfg.promo_admit_margin, 1.15);
        bbr_state_[1].window_alpha = 0.65;
    }
    const sched_policy_cfg_t& policy_cfg() const { return policy_cfg_; }

    // Machine-level hardware capability profile hooks (Phase 2)
    uint32_t    n_experts_total() const { return topo_ ? topo_->n_expert : 0u; }
    void        register_pool_device_name(uint32_t pool, const std::string& dev_name);
    std::string pool_device_name(uint32_t pool) const;
    bool        should_probe_device_compute(uint32_t pool, bool is_compute_regime);
    void        record_compute_sample(uint32_t pool, double time_ns,
                                      uint32_t n_experts, double total_tok_hits,
                                      uint32_t layer, bool upper_bound_only = false);
    // Minimum pool threshold (n_total < 32 -> 0) and triple cap:
    // min(8, floor(0.05 * n_total), floor(32 MiB / expert_size)).
    static uint32_t compute_scratch_slots(uint32_t n_total, size_t expert_size) {
        if (n_total < 32u || expert_size == 0) return 0u;
        constexpr uint32_t kMaxScratch = 8u;
        constexpr size_t   kMaxScratchBytes = 32u * 1024u * 1024u;
        const uint32_t by_pct   = n_total / 20u;
        const uint32_t by_bytes = static_cast<uint32_t>(kMaxScratchBytes / expert_size);
        return std::min(kMaxScratch, std::min(by_pct, by_bytes));
    }
    bool        should_use_decode_scratch_dma(uint32_t pool, uint32_t layer,
                                              uint32_t k_miss, double avg_tok_per_miss) const;
    double      optimal_dev_work_share(uint32_t pool, uint32_t layer,
                                       double avg_tok_per_exp, uint32_t n_active_exp) const;
    bool        should_offload_prefill_scratch_expert(uint32_t pool, uint32_t layer,
                                                      double tok_hits) const;
    // Predict per-expert H2D DMA, device compute, and CPU compute times (ns) for
    // Phase 3b multi-wave Prefill scratch min-max equilibrium planning.
    bool        predict_prefill_scratch_costs_ns(uint32_t pool, uint32_t layer, double tok_hits,
                                                 double& out_dma_ns, double& out_dev_ns, double& out_cpu_ns) const;
    void        record_prefill_scratch_experts(uint32_t n) {
        n_prefill_scratch_experts_.fetch_add(n, std::memory_order_relaxed);
    }
    uint64_t    prefill_scratch_experts() const {
        return n_prefill_scratch_experts_.load(std::memory_order_relaxed);
    }
    double   decode_compute_ema_ns()  const { return decode_compute_ema_ns_.load(std::memory_order_relaxed); }
    double   decode_pin_wait_ema_ns() const { return decode_pin_wait_ema_ns_.load(std::memory_order_relaxed); }
    double   prefill_compute_ema_ns() const { return prefill_compute_ema_ns_.load(std::memory_order_relaxed); }
    double   telemetry_lag_ema_ns()   const { return telemetry_lag_ema_ns_.load(std::memory_order_relaxed); }
    double   ssd_lat_base_ns()        const { return ssd_lat_base_ns_.load(std::memory_order_relaxed); }
    double   ssd_lat_cur_ns()         const { return ssd_lat_ema_ns_.load(std::memory_order_relaxed); }
    double   ssd_bw_gbps()            const { return ssd_bw_gbps_.load(std::memory_order_relaxed); }
    uint32_t ssd_pf_cap()             const { return ssd_pf_cap_.load(std::memory_order_relaxed); }
    uint32_t ssd_pf_horizon()         const { return ssd_pf_horizon_.load(std::memory_order_relaxed); }

    size_t   pool_bytes() const { return pool_bytes_; }
    uint32_t num_slots() const { return num_slots_; }
    uint32_t n_pools()   const { return n_pools_; }

    // Persistent host buffers exposed for one-time DMA page-locking at init.
    void*  load_pool_mem()    const { return load_pool_; }
    size_t load_pool_size()   const { return load_pool_ ? load_stride_ * max_in_flight_ : 0; }
    void*  move_bounce_mem()  const { return move_bounce_; }
    size_t move_bounce_size() const { return move_bounce_size_; }
    void*  ram_pool_mem()     const { return pool_base_; }
    size_t ram_pool_size()    const { return pool_base_ ? pool_bytes_ : 0; }
    bool   ram_pool_pinned()  const { return ram_pool_pinned_; }
    void   set_ram_pool_pinned(bool v) { ram_pool_pinned_ = v; }

private:
    uint32_t next_tier_pool(uint32_t group, uint32_t pool) const;
    bool     pool_has_free_slot(uint32_t gidx, uint32_t pool) const;
    int32_t  alloc_free_slot_only(uint32_t layer, uint32_t expert, uint32_t pool);
    void     init_warmup_queue();
    uint32_t pool_slot_count(uint32_t gidx, uint32_t pool) const;
    double   group_expert_mb(uint32_t gidx) const;
    bool   has_replica_in_lower_tier(uint32_t gidx, uint32_t pool, uint32_t layer, uint32_t expert) const;
    bool   has_replica_in_higher_tier(uint32_t gidx, uint32_t pool, uint32_t layer, uint32_t expert) const;
    double eval_slot_evict_value(uint32_t layer, uint32_t expert, uint32_t pool, uint32_t gidx,
                                 uint64_t cur_tok, uint32_t b_eff, double dist_denom,
                                 uint32_t d_mod, double cap_pressure,
                                 double eff_ram_rep_mult, double sole_cost) const;
    bool   should_demote_vram_sole(uint32_t layer, uint32_t expert, uint32_t b_eff,
                                   double cap_pressure, double sole_cost,
                                   double* out_cand_val = nullptr) const;
    int32_t alloc_or_evict(uint32_t layer, uint32_t expert, uint32_t pool,
                           uint32_t protect_layer = UINT32_MAX,
                           double min_cand_val = -1.0,
                           double admit_margin = 1.15,
                           uint32_t b_eff_override = 0);
    // NINE background promotion (scheduler thread only): copy a READY lower-tier
    // replica into `dst_pool` with keep_src=true without blocking demand work.
    bool promote_expert_nine(uint32_t layer, uint32_t expert, uint32_t dst_pool,
                             uint32_t protect_layer, double min_cand_val = -1.0,
                             double admit_margin = 1.15);
    // Reactive hit-driven RAM->VRAM promotion using long-horizon Decayed-LFU.
    void maybe_promote_reactive(uint32_t layer, uint32_t n_t,
                                const uint16_t* experts, uint16_t n_active);
    // Asymmetric cushion-based proactive clean-copy D2H (keep_src=true):
    // backs up cold VRAM sole copies to free RAM slots before eviction needs them.
    // Paused during prefill (n_t >= 16) to avoid D2H contention on PCIe.
    void maybe_clean_copy_vram(uint32_t cur_layer, uint32_t n_t = 1u);
    // Unified capacity pressure in [0, 1] combining static pool headroom and
    // post-fill capacity miss rate EMA.
    double group_capacity_pressure(uint32_t gidx) const;
    // Bandwidth/profile-scaled move_worker async inflight pipeline depth (4..16).
    uint32_t compute_move_pipeline_cap(uint8_t regime = 0u) const;
    // True when active_present_ is actually waiting on device DMA (not SSD-only DIO).
    bool active_waiting_for_dma() const;
    // Proactive cross-layer prefetch (RAM->VRAM promotion + SSD->LLC async DIO)
    // driven by dynamic layer lag T_layer(B) and BBR-style SSD lag-knee control.
    void maybe_prefetch_ahead(uint32_t cur_layer, uint32_t n_t,
                              const uint16_t* cur_experts, uint16_t n_cur);
    void update_prefetch_guardrail();
    void record_ssd_completion(uint64_t dio_ns, uint32_t bytes, bool is_prefetch);
    void update_ssd_prefetch_cap();
    double estimate_layer_ns(uint32_t n_t) const;
    async_load_t* start_async_load(int32_t slot, uint32_t layer, uint32_t expert,
                                   bool is_prefetch = false, bool is_warmup = false);
    void clear_directory(uint32_t layer, uint32_t expert);
    // Settle a load whose DIO reads all completed (pending == 0): mark the
    // slot READY (or FAILED) + dir entry + M5 active accounting, then free
    // the ring element. Shared tail of drain_completions and drain_htod.
    void settle_loaded(async_load_t* t);
    // Enqueue the staging -> device HtoD copies for a load that targeted a
    // non-host-mapped slot (Phase 2): DIO cannot write into device addresses,
    // so the bytes sit in staging until this step moves them. The load's ring
    // element stays allocated until drain_htod settles it. On a missing DMA
    // writer the load fails (settle_loaded with failed set).
    void begin_htod(async_load_t* t);
    async_load_t* load_task(uint32_t idx) {
        return reinterpret_cast<async_load_t*>(load_pool_ + static_cast<size_t>(idx) * load_stride_);
    }
    // ---- M5 active-request helpers (scheduler thread only) ----
    // Register a just-popped exec request as the single active one, triage every
    // B item (READY -> pin now; ABSENT -> alloc + load; LOADING/MOVING -> wait
    // for drain). Closes the register-vs-settle race (§7.4 case 1) by re-scanning
    // current state here, in the same scheduler turn.
    void active_register(const slot_request_t& req);
    // Pin one settled/READY B item for exec (refcount+1, RAII ledger, done bump).
    void active_settle(uint32_t layer, uint32_t expert, uint32_t slot);
    // All-or-nothing failure: release every pinned B slot (RAII), set the exec
    // failed flag, wake the batch word once, clear the active slot.
    void active_fail(const char* why);
    // Success: n_left reached zero (all B pinned). Wake exec exactly once (done
    // already == target from the per-settle bumps) and clear the active slot.
    void active_finish();
    // Clear the active-slot bookkeeping (shared tail of active_finish/active_fail).
    void active_clear_state();
    // True when active_present_ still has ABSENT experts not yet submitted for IO/move.
    bool active_has_unsubmitted_absent() const;
    // Dynamic miss_cost for sole-copy experts priced by measured T_ssd / T_dma ratio.
    double sole_miss_cost() const;
    // Minimum (shard_idx, file_read_start) across an expert's read plan for DIO elevator sorting.
    std::pair<uint32_t, uint64_t> expert_disk_key(uint32_t layer, uint32_t expert) const;

    // ---- exit-time leak check (STREAM_MOE_TENSOR_DUMP / dbg tag only) ----
    // Called from ~expert_scheduler (after stop(), before pool free) to audit
    // every slot's refcount + state. Any slot with refcount > 0 or an abnormal
    // leftover state (EVICTING / IO_INFLIGHT / FAILED) is printed to stdout as
    // "slot <s> L<layer>E<expert> Ref<N> state=<S>" (reverse-mapping (L,E) by
    // scanning the directory); a clean pool prints one confirmation line.
    void debug_dump_exit_slots() const;

    // ---- move worker thread (M4) ----
    void move_worker_main();      // runs on the move worker thread
    std::thread  move_thread_;
    std::mutex   move_mtx_;                    // guards both queues
    std::condition_variable move_cv_;          // submit queue not-empty
    std::deque<move_task_t> move_submit_hi_;   // high-priority demand/demote queue
    std::deque<move_task_t> move_submit_;      // low-priority speculative prefetch queue
    std::deque<move_task_t> move_done_;        // worker -> scheduler (drain_moves)
    std::atomic<bool> move_stop_{false};       // worker exit flag

    const moe_model_topology_t* topo_   = nullptr;
    async_dio_engine*           dio_    = nullptr;
    std::vector<dio_file_t*>    files_;

    size_t   pool_bytes_ = 0;
    uint32_t num_slots_  = 0;
    uint32_t n_pools_    = 1;   // 1 + number of device pools
    uint8_t* pool_base_  = nullptr;
    bool     ram_pool_pinned_ = false;
    std::vector<subpool_t> subpools_;
    // Ordered cache tiers per expert group (fastest device pools first, RAM
    // pool 0 last when it has slots). Last entry in each vector is that
    // group's LLC (evictions drop rather than demote).
    std::vector<std::vector<uint32_t>> group_tiers_;

    // Single-expert host bounce buffer for cross-device moves (e.g. CUDA0 ->
    // Vulkan0) on move_worker_main; preallocated once when n_pools_ > 1.
    uint8_t* move_bounce_ = nullptr;
    size_t   move_bounce_size_ = 0;

    // Per-pool device->host DMA readers (pool 1..MAX_DEVICE_POOLS; index here =
    // pool - 1). Registered by the pool owner (route_b_inject); a null entry
    // makes the move worker fall back to a host memcpy. Multiple backends
    // (vulkan + cuda) coexist as separate entries.
    static constexpr uint32_t MAX_DEVICE_POOLS = 8;
    pool_dma_read_fn  pool_dma_read_[MAX_DEVICE_POOLS] = {};
    pool_dma_write_fn pool_dma_write_[MAX_DEVICE_POOLS] = {};
    pool_dma_wait_fn      pool_dma_wait_[MAX_DEVICE_POOLS] = {};
    pool_dma_poll_fn      pool_dma_poll_[MAX_DEVICE_POOLS] = {};
    pool_dma_d2d_batch_fn pool_dma_d2d_batch_[MAX_DEVICE_POOLS] = {};

    // Async-load ringbuffer pool: preallocated contiguous aligned block, element
    // stride = 4K-aligned header + 4K-aligned staging size. max_in_flight = pool
    // size = the actual concurrency limit (open it up for large prefill, e.g. 64).
    // When the pool is full the scheduler must keep draining completions to free
    // elements (it never blocks on submission); a full pool with no completions
    // is genuine backpressure (IO saturated) - surfaced by the sat report macro.
    uint32_t max_in_flight_ = 64;
    size_t   load_stride_ = 0;
    size_t   load_staging_size_ = 0;   // 0 when layout == V2
    uint8_t* load_pool_ = nullptr;
    std::vector<uint32_t> load_free_;   // free element indices (LIFO)
    std::vector<uint8_t>  load_in_use_;

    // HtoD-pending loads (Phase 2): a load that targeted a non-host-mapped
    // slot (CUDA) has its bytes in staging after DIO completes; the HtoD
    // copies are enqueued by begin_htod and their completion is polled by
    // drain_htod on the scheduler thread. The load's ring element stays
    // allocated (and its slot stays LOADING) until drain_htod settles it.
    struct htod_pending_t {
        async_load_t*   load = nullptr;
        pool_dma_wait_fn wait = nullptr;
        pool_dma_poll_fn poll = nullptr;
        std::vector<pool_dma_token_t> tokens;   // one per enqueued copy
    };
    std::deque<htod_pending_t> htod_pending_;
    uint64_t                   last_htod_poll_tsc_ = 0;

    // Eviction scoring state (scheduler thread owns):
    //   recency = max(0, cur_token - last_used_token)   (dir_ holds last_used)
    //   score   = alpha * 1/(1+recency) + (1-alpha) * freq
    //   alpha   = clamp(1 - hit_rate_ema, 0.1, 0.9)
    std::atomic<uint64_t> token_{0};        // global pin counter (recency source)
    std::atomic<double>   alpha_{0.5};
    double hit_rate_ema_ = 0.0;
    uint64_t hit_rate_init_denom_ = 1;      // initial hit rate = pool bytes / total expert bytes

    std::unique_ptr<slot_meta[]>    slots_;              // std::atomic makes slot_meta non-copyable
    expert_directory*               dir_ = nullptr;
    std::unique_ptr<expert_directory> dir_owned_;

    mpsc_alloc_queue        requests_{4096};
    std::atomic<bool>       running_{false};

    // M5 active request slot (2026-09, docs/EXPERT_MOVE_PIPELINE.md §7.4). The
    // scheduler serves ONE exec request per model at a time: exec submits the
    // whole still-missing bitmap B of a layer; accept_requests registers it here
    // and triages every B item (READY -> pin now, ABSENT -> load, LOADING ->
    // wait for drain). drain_completions is the single settle point: on READY of
    // a B item it pins for exec (refcount +1) and decrements n_left; at zero it
    // wakes exec once. Pinning B here (not by exec rescan) makes exec single-pass
    // and closes the register-vs-settle race (§7.4 acceptance case 1). Owned by
    // the scheduler thread; `batch_ready`/`failed` are the exec-visible atoms.
    bool     active_present_ = false;
    uint32_t active_layer_ = 0;
    uint64_t active_still_need_[BITMAP_WORDS] = { 0 };  // B bitmap (never READY yet)
    uint32_t active_n_left_ = 0;                        // B items not yet READY+pinned
    // RAII ledger of slots the scheduler pinned for exec's B; released on failure.
    std::vector<uint32_t> active_pinned_slots_;
    std::atomic<uint32_t>* active_batch_ready_ = nullptr;   // exec wake word
    std::atomic<bool>*      active_failed_      = nullptr;  // exec all-or-nothing flag
    // Stall bound (2026-09): if the active request makes no progress for
    // STALL_FAIL_MS (no B item settles / no new load starts because the pool is
    // full with no evictable victim), fail the whole active request: release the
    // pinned B slots (RAII), set failed, wake exec - surfaces a hard error
    // instead of spinning / sleeping forever. Ring-full is excluded (DIO
    // backpressure that drain resolves). Wall-clock, scheduler thread only.
    std::chrono::steady_clock::time_point active_stall_since_{};
    bool                                active_stall_armed_ = false;
    static constexpr auto               STALL_FAIL_MS = std::chrono::milliseconds(2000);

    std::atomic<uint64_t>   n_lookups_{0};
    std::atomic<uint64_t>   n_hits_{0};
    std::atomic<uint64_t>   n_misses_{0};
    std::atomic<uint64_t>   n_nine_zero_cost_evicts_{0};
    std::atomic<uint64_t>   n_prefetch_issued_{0};
    std::atomic<uint64_t>   n_prefetch_hits_{0};
    std::atomic<uint64_t>   n_prefetch_wasted_{0};
    std::atomic<uint64_t>   n_pool_hits_[8]{};
    std::atomic<uint64_t>   n_pin_stalls_{0};
    std::atomic<uint64_t>   pin_stall_ns_{0};
    std::atomic<uint64_t>   n_moves_r2v_{0};
    std::atomic<uint64_t>   n_moves_v2r_{0};
    std::atomic<uint64_t>   n_vram_direct_drops_{0};
    std::atomic<uint64_t>   n_alloc_evict_stalls_{0};
    sched_policy_cfg_t      policy_cfg_{};
    struct move_bbr_state_t {
        double   rtt_ema_ns      = 0.0;
        double   rtt_base_ns     = 0.0;
        uint32_t knee_samples    = 0;
        uint32_t max_if          = 2u;
        double   admit_margin    = 1.5;
        double   window_alpha    = 0.45;
        uint64_t last_pin_stalls = 0;
    };
    // Regime-isolated BBR state: [0] = DECODE (B < 16), [1] = PREFILL (B >= 16).
    move_bbr_state_t        bbr_state_[2] = {
        { 0.0, 0.0, 0u, 2u, 1.5,  0.45, 0u },
        { 0.0, 0.0, 0u, 8u, 1.15, 0.65, 0u },
    };
    std::atomic<uint8_t>    last_regime_{0};
    std::atomic<bool>       prefetch_enabled_{true};
    std::atomic<uint32_t>   prefetch_budget_{4};
    uint32_t                prefetch_max_budget_ = 8;
    uint32_t                prefetch_win_hits_ = 0;
    uint32_t                prefetch_win_wasted_ = 0;
    std::atomic<uint32_t>   moves_in_flight_{0};
    std::atomic<uint32_t>   d2h_moves_in_flight_{0};
    std::atomic<uint64_t>   n_vram_clean_copies_{0};
    std::atomic<uint64_t>   n_prefill_scratch_experts_{0};
    uint64_t                alpha_last_lookups_ = 0;
    uint64_t                cap_last_lookups_   = 0;
    uint64_t                cap_last_misses_    = 0;
    double                  cap_miss_ema_       = 0.0;
    bool                    cap_miss_seeded_    = false;
    std::vector<uint8_t>    prefetched_slot_;   // scheduler-thread owned: 1 if slot arrived via prefetch

    // Preallocated lock-free telemetry ring + scheduler-thread scratch state
    telemetry_ring          telemetry_;
    std::vector<uint16_t>   drain_exp_buf_;
    std::vector<double>     lfu_snap_;
    std::vector<uint16_t>   drain_cnt_buf_;
    std::vector<uint16_t>   prev_layer_exp_buf_;
    uint16_t                drain_tok_buf_[TELEMETRY_MARKOV_SLAB_ELEMS]{};
    uint16_t                prev_tok_buf_[TELEMETRY_MARKOV_SLAB_ELEMS]{};
    uint16_t                prev_markov_n_tok_ = 0;
    uint8_t                 prev_markov_k_ = 0;
    bool                    prev_layer_valid_ = false;
    uint32_t                prev_layer_ = 0;
    uint32_t                prev_batch_seq_ = 0;
    uint16_t                prev_layer_n_active_ = 0;
    bool                    has_token_batch_seq_ = false;
    uint32_t                last_token_batch_seq_ = 0;
    std::atomic<uint64_t>   n_telemetry_events_{0};
    std::atomic<double>     decode_compute_ema_ns_{0.0};
    std::atomic<double>     decode_pin_wait_ema_ns_{0.0};
    std::atomic<double>     prefill_compute_ema_ns_{0.0};
    std::atomic<double>     telemetry_lag_ema_ns_{0.0};

    // Unified online T_layer(B) = F_1 + V * (B - 1) compute lag model (scheduler thread)
    double                  t_layer_f1_ns_ = 0.0;
    double                  t_layer_v_ns_  = 0.0;
    double                  t_layer_last_ns_ = 0.0;

    // Dynamic SSD IO profile + BBR-style lag-knee opportunistic concurrency control
    std::atomic<uint32_t>   dio_in_flight_{0};
    uint32_t                dio_prefetch_in_flight_ = 0;

    // Startup .est-ordered background warmup (scheduler-thread owned except warmup_enabled_)
    struct warmup_item_t {
        uint32_t layer;
        uint32_t expert;
        uint32_t pool;
    };
    void signal_warmup_finished();
    std::atomic<bool>          warmup_enabled_{true};
    std::atomic<bool>          warmup_armed_{false};
    std::atomic<bool>          warmup_finished_{false};
    std::mutex                 warmup_cv_mtx_;
    std::condition_variable    warmup_cv_;
    bool                       warmup_initialized_ = false;
    bool                       warmup_done_        = false;
    std::vector<warmup_item_t> warmup_queue_;
    size_t                     warmup_cursor_      = 0;
    uint32_t                   warmup_in_flight_   = 0;
    uint32_t                   warmup_loaded_         = 0;
    uint64_t                   warmup_start_tsc_      = 0;
    bool                       warmup_vram_done_      = false;
    size_t                     warmup_vram_cursor_    = 0;
    uint32_t                   warmup_vram_promoted_  = 0;
    uint64_t                   warmup_vram_start_tsc_ = 0;
    uint64_t                   last_infer_tsc_        = 0;
    std::atomic<double>     ssd_lat_base_ns_{0.0};
    std::atomic<double>     ssd_lat_ema_ns_{0.0};
    std::atomic<double>     dma_lat_ema_ns_{0.0};
    mutable std::mutex      pool_names_mtx_;

    // Synchronous control-plane handoff for prefill tail-slot borrow/release.
    enum borrow_cmd_op_t : uint8_t { BORROW_OP_NONE = 0, BORROW_OP_BORROW = 1, BORROW_OP_RELEASE = 2 };
    enum borrow_phase_t  : uint8_t { BORROW_PHASE_IDLE = 0, BORROW_PHASE_DRAINING = 1 };
    mutable std::mutex      borrow_mtx_;
    std::condition_variable borrow_cv_;
    std::atomic<bool>       borrow_pending_{false};
    borrow_cmd_op_t         borrow_op_ = BORROW_OP_NONE;
    borrow_phase_t          borrow_phase_ = BORROW_PHASE_IDLE;
    std::string             borrow_dev_name_;
    size_t                  borrow_req_sizes_[kBorrowRegionCount]{};
    uint32_t                borrow_req_max_pct_ = 50;
    uint32_t                borrow_req_next_ntok_ = 1;
    double                  borrow_d2h_est_ns_ = 0.0;
    borrowed_region_grant_t borrow_res_grants_[kBorrowRegionCount]{};
    borrow_summary_t        borrow_res_summary_{};
    bool                    borrow_res_ok_ = false;
    bool                    borrow_cmd_done_ = true;
    uint32_t                borrow_target_pool_ = UINT32_MAX;
    std::unordered_map<uint32_t, std::string> pool_dev_names_;
    std::atomic<uint64_t>   hw_probe_counter_{0};
    std::atomic<double>     ssd_bw_gbps_{0.0};
    std::atomic<uint32_t>   ssd_pf_cap_{8};
    uint32_t                ssd_pf_max_cap_ = 32;
    std::atomic<uint32_t>   ssd_pf_horizon_{1};
    uint64_t                ssd_win_start_tsc_ = 0;
    uint64_t                ssd_win_bytes_ = 0;
    uint32_t                ssd_win_done_ = 0;
    uint32_t                ssd_knee_samples_ = 0;
    double                  ssd_pf_min_prob_ = 0.25;
    uint32_t                last_pf_layer_ = 0;
    uint32_t                path_a_moves_this_layer_ = 0;
    uint32_t                last_pf_nt_ = 0;
    uint64_t                last_pf_tel_tsc_ = 0;
    uint64_t                last_pf_refill_tsc_ = 0;
    bool                    has_last_pf_ctx_ = false;

    FILE*                   ids_dump_fp_ = nullptr;
    uint64_t                ids_dump_records_ = 0;

    // Optional periodic profile logging enabled by STREAM_MOE_SCHED_PROFILE (ms; 1 -> 1000ms).
    uint64_t                prof_interval_ns_  = 0;
    uint64_t                prof_start_tsc_    = 0;
    uint64_t                prof_last_tsc_     = 0;
    uint64_t                prof_last_lookups_ = 0;
    uint64_t                prof_last_hits_    = 0;
    uint64_t                prof_last_misses_  = 0;
    uint64_t                prof_last_pf_iss_  = 0;

    expert_stats_tracker    stats_;
};

// ---- global scheduler thread (multi-level cache controller) ----------------
// One process-wide worker drives every registered pool: drains shared-dio
// completions (dispatched to the owning pool via async_load_t::sched), accepts
// alloc requests, and adapts eviction alpha. Pools register on start() and
// unregister on stop(); the worker runs while any pool is registered. Future
// GPU pools and CPU<->GPU migration ride the same controller.
class global_expert_scheduler {
public:
    static global_expert_scheduler& instance();
    ~global_expert_scheduler();

    void register_scheduler(expert_scheduler* s);
    void unregister_scheduler(expert_scheduler* s);
    // Wake the global worker immediately when new work arrives (lock-free).
    void notify_work() {
        wake_epoch_.fetch_add(1, std::memory_order_release);
        slot_wake_all(&wake_epoch_);
    }

private:
    global_expert_scheduler() = default;
    void worker_loop();

    std::mutex mtx_;
    std::vector<expert_scheduler*> schedulers_;
    std::thread worker_;
    std::atomic<bool> running_{false};
    std::atomic<uint32_t> wake_epoch_{0};
};

} // namespace stream_moe
