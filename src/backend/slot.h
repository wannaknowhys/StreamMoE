#pragma once

// Route B control plane: slot_meta 64-bit atomic word + expert directory +
// bounded MPSC alloc-request queue. Cross-platform (Windows / Linux), model-agnostic:
// "expert" is just an opaque (layer, expert) pair; no DeepSeek-specific logic.
// Design source: docs/Backend.md §2/§4.

#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#if defined(_WIN32)
#define _WIN32_WINNT 0x0603
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace stream_moe {

// ---- slot_meta: single 64-bit atomic word -------------------------------
// bit 63........32 | 31........3 | 2 1 0
//     generation   |  refcount   | state
enum slot_state : uint32_t {
    SLOT_EMPTY       = 0,
    SLOT_IO_INFLIGHT = 1,
    SLOT_READY       = 2,
    SLOT_EVICTING    = 3,
    SLOT_FAILED      = 4,
};

static constexpr uint64_t SLOT_STATE_MASK  = 0x7ull;
static constexpr uint64_t SLOT_REFCNT_MASK = 0xFFFFFFF8ull; // bits 3..31
static constexpr uint64_t SLOT_GEN_MASK    = 0xFFFFFFFF00000000ull;

inline uint32_t slot_word_state(uint64_t w)   { return static_cast<uint32_t>(w & SLOT_STATE_MASK); }
inline uint32_t slot_word_refcount(uint64_t w){ return static_cast<uint32_t>((w & SLOT_REFCNT_MASK) >> 3); }
inline uint32_t slot_word_generation(uint64_t w){ return static_cast<uint32_t>(w >> 32); }

inline uint64_t slot_word(uint32_t state, uint32_t refcount, uint32_t generation) {
    return (static_cast<uint64_t>(generation) << 32) |
           (static_cast<uint64_t>(refcount) << 3) |
           (static_cast<uint64_t>(state) & SLOT_STATE_MASK);
}

// Blocking wait/wake helpers on an arbitrary aligned word (uint32 or uint64).
// Windows: WaitOnAddress/WakeByAddressAll (Win8+). Linux: futex on the 32-bit
// word AT `addr` (for 64-bit words this is the low half on little-endian; callers
// re-check the full word after waking). Other: bounded spin+yield fallback.
inline void slot_wait_addr(const void* addr, const void* expected, size_t size) {
#if defined(_WIN32)
    WaitOnAddress(const_cast<void*>(addr), const_cast<void*>(expected), size, INFINITE);
#elif defined(__linux__)
    const int32_t* lo = static_cast<const int32_t*>(addr);
    int32_t expected_lo = *static_cast<const int32_t*>(expected);
    syscall(SYS_futex, const_cast<int32_t*>(lo), FUTEX_WAIT, expected_lo, nullptr, nullptr, 0);
#else
    (void)addr; (void)expected; (void)size;
    std::this_thread::yield();
#endif
}

inline void slot_wake_all(const void* addr) {
#if defined(_WIN32)
    WakeByAddressAll(const_cast<void*>(addr));
#elif defined(__linux__)
    const int32_t* lo = static_cast<const int32_t*>(addr);
    syscall(SYS_futex, const_cast<int32_t*>(lo), FUTEX_WAKE, INT32_MAX, nullptr, nullptr, 0);
#else
    (void)addr;
#endif
}

struct slot_meta {
    std::atomic<uint64_t> word{slot_word(SLOT_EMPTY, 0, 0)};

    uint64_t load() const { return word.load(std::memory_order_acquire); }

    // pin: require READY, refcount++, returns generation on success, -1 if not pin-able
    int64_t try_pin() {
        uint64_t w = word.load(std::memory_order_acquire);
        while (true) {
            if (slot_word_state(w) != SLOT_READY) return -1;
            uint32_t rc = slot_word_refcount(w);
            if (rc >= ((1u << 29) - 1)) return -1;
            uint64_t nw = slot_word(SLOT_READY, rc + 1, slot_word_generation(w));
            if (word.compare_exchange_weak(w, nw, std::memory_order_acq_rel, std::memory_order_acquire)) {
                return static_cast<int64_t>(slot_word_generation(nw));
            }
        }
    }

    void unpin() {
        uint64_t w = word.load(std::memory_order_relaxed);
        while (true) {
            uint32_t rc = slot_word_refcount(w);
            if (rc == 0) return; // defensive: never below zero
            uint64_t nw = slot_word(slot_word_state(w), rc - 1, slot_word_generation(w));
            if (word.compare_exchange_weak(w, nw, std::memory_order_acq_rel, std::memory_order_relaxed)) return;
        }
    }

    // IO_INFLIGHT -> READY (payload arrived); wake all waiters
    void mark_ready() {
        uint64_t w = word.load(std::memory_order_relaxed);
        while (true) {
            uint32_t st = slot_word_state(w);
            if (st == SLOT_READY) break;
            if (st != SLOT_IO_INFLIGHT) return; // only IO_INFLIGHT may transition
            uint64_t nw = slot_word(SLOT_READY, slot_word_refcount(w), slot_word_generation(w));
            if (word.compare_exchange_weak(w, nw, std::memory_order_acq_rel, std::memory_order_relaxed)) break;
        }
        slot_wake_all(&word);
    }

    // READY(ref=0) -> EVICTING(ref=0): atomically reject eviction if any pin
    // raced in after the victim scan, preventing AB-BA deadlock between
    // worker_loop (spinning on refcount) and pin_layer (waiting on demand load).
    bool begin_evict() {
        uint64_t w = word.load(std::memory_order_acquire);
        while (true) {
            if (slot_word_state(w) != SLOT_READY) return false;
            if (slot_word_refcount(w) != 0) return false;
            uint64_t nw = slot_word(SLOT_EVICTING, 0, slot_word_generation(w));
            if (word.compare_exchange_weak(w, nw, std::memory_order_acq_rel, std::memory_order_acquire)) return true;
        }
    }

    // assign (layer, expert) for (re)loading: -> IO_INFLIGHT, generation++
    uint32_t begin_reload() {
        uint64_t w = word.load(std::memory_order_relaxed);
        while (true) {
            uint32_t gen = slot_word_generation(w) + 1;
            uint64_t nw = slot_word(SLOT_IO_INFLIGHT, 0, gen);
            if (word.compare_exchange_weak(w, nw, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                return gen;
            }
        }
    }

    // Return a used slot (EVICTING / IO_INFLIGHT after its content was copied
    // away) to EMPTY so alloc_or_evict can reuse it. generation++ invalidates
    // any stale expert_handle. Used by drain_moves after an async v2r move.
    void release_to_empty() {
        uint64_t w = word.load(std::memory_order_relaxed);
        while (true) {
            uint32_t gen = slot_word_generation(w) + 1;
            uint64_t nw = slot_word(SLOT_EMPTY, 0, gen);
            if (word.compare_exchange_weak(w, nw, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                return;
            }
        }
    }

    void mark_failed() {
        uint64_t w = word.load(std::memory_order_relaxed);
        while (true) {
            uint64_t nw = slot_word(SLOT_FAILED, slot_word_refcount(w), slot_word_generation(w));
            if (word.compare_exchange_weak(w, nw, std::memory_order_acq_rel, std::memory_order_relaxed)) break;
        }
        slot_wake_all(&word);
    }

    // wait until READY (and optionally generation matches) - used by compute threads
    bool wait_ready(uint32_t expect_gen) {
        uint64_t w = word.load(std::memory_order_acquire);
        while (true) {
            uint32_t st = slot_word_state(w);
            if (st == SLOT_READY && slot_word_generation(w) == expect_gen) return true;
            if (st == SLOT_FAILED) return false;
            slot_wait_addr(&word, &w, sizeof(w));
            w = word.load(std::memory_order_acquire);
        }
    }
};

// ---- expert directory -----------------------------------------------------
// Maps (layer, expert) x pool -> expert lifecycle state + slot. The whole
// expert store is a read-only multi-level cache: an expert may hold one copy
// per pool (RAM + VRAM). Two-dimensional: outer (layer, expert), inner pool.
//
// 2026-09 (M1): the directory widens from a residency-only table (slot or
// UNASSIGNED, set only at READY) to a (L,E) x pool lifecycle STATE table, so
// half-way states (LOADING / MOVING_*) are visible to compute scans - an expert
// mid-load otherwise looks identical to an absent one (duplicate-load window).
// Layout A1: two parallel atomics per (L,E,pool): state_[] (u32) + slot_[] (u32).
// version[e] bumps on every transition (any pool) so waiters wake and rescan.
static constexpr uint32_t SLOT_UNASSIGNED = 0xFFFFFFFFu;

enum expert_state : uint32_t {
    EXPERT_ABSENT      = 0,   // not in this pool
    EXPERT_LOADING     = 1,   // reserved, DIO in flight (slot IO_INFLIGHT), not ready
    EXPERT_READY       = 2,   // pin-able
    EXPERT_MOVING_OUT  = 3,   // copy being moved away (v2r/r2v source), not pin-able
    EXPERT_MOVING_IN   = 4,   // copy being moved in (target), not pin-able
    EXPERT_FAILED      = 5,   // load/move failed
};

class expert_directory {
public:
    expert_directory(uint32_t n_layers, uint32_t n_experts, uint32_t n_pools, uint32_t n_slots)
        : n_layers_(n_layers), n_experts_(n_experts), n_pools_(n_pools), n_slots_(n_slots),
          states_(static_cast<size_t>(n_layers) * n_experts * n_pools),
          slots_(static_cast<size_t>(n_layers) * n_experts * n_pools),
          versions_(static_cast<size_t>(n_layers) * n_experts),
          last_used_(static_cast<size_t>(n_layers) * n_experts) {
        for (auto& st : states_) st.store(EXPERT_ABSENT, std::memory_order_relaxed);
        for (auto& sl : slots_)  sl.store(SLOT_UNASSIGNED, std::memory_order_relaxed);
    }

    uint32_t n_pools() const { return n_pools_; }

    // Current state of (layer, expert) in a specific pool.
    expert_state state(uint32_t layer, uint32_t expert, uint32_t pool) const {
        return static_cast<expert_state>(states_[idx(layer, expert, pool)].load(std::memory_order_acquire));
    }
    // Slot id for (layer, expert) in a specific pool (any state), or UNASSIGNED.
    uint32_t slot(uint32_t layer, uint32_t expert, uint32_t pool) const {
        return slots_[idx(layer, expert, pool)].load(std::memory_order_acquire);
    }

    // READY-only lookup: (layer, expert) -> READY slot in a specific pool,
    // or SLOT_UNASSIGNED (not resident / not ready here). Back-compat with the
    // old find().
    uint32_t find(uint32_t layer, uint32_t expert, uint32_t pool) const {
        const size_t i = idx(layer, expert, pool);
        if (states_[i].load(std::memory_order_acquire) != EXPERT_READY) return SLOT_UNASSIGNED;
        return slots_[i].load(std::memory_order_acquire);
    }

    // Scan all pools for (layer, expert) READY copy, preferring device tiers
    // (pool 1..n_pools_-1) before host RAM (pool 0) so hits stay on the
    // fastest tier. Returns global slot and writes owning pool to *out_pool.
    uint32_t scan(uint32_t layer, uint32_t expert, uint32_t* out_pool) const {
        for (uint32_t p = 1; p < n_pools_; ++p) {
            const uint32_t s = find(layer, expert, p);
            if (s != SLOT_UNASSIGNED) {
                if (out_pool) *out_pool = p;
                return s;
            }
        }
        const uint32_t s = find(layer, expert, 0);
        if (s != SLOT_UNASSIGNED) {
            if (out_pool) *out_pool = 0;
            return s;
        }
        return SLOT_UNASSIGNED;
    }

    // Transition (layer, expert) in `pool` to `st` with `slot` (slot may be
    // UNASSIGNED for ABSENT/FAILED). Single-writer: scheduler thread only.
    // Ordering invariant (§3.4): publish the state+slot (seq-cst visibility
    // point) BEFORE touching the physical slot on load/move start; on
    // completion the physical slot is made READY FIRST, then the dir state is
    // flipped to READY.
    void transition(uint32_t layer, uint32_t expert, uint32_t pool,
                    expert_state st, uint32_t slot) {
        const size_t i = idx(layer, expert, pool);
        slots_[i].store(slot, std::memory_order_relaxed);
        states_[i].store(st, std::memory_order_release);
        versions_[idx(layer, expert)].fetch_add(1, std::memory_order_acq_rel);
        slot_wake_all(&versions_[idx(layer, expert)]);
    }

    // Back-compat helpers (semantics preserved from the pre-M1 directory).
    void set(uint32_t layer, uint32_t expert, uint32_t pool, uint32_t slot) {
        transition(layer, expert, pool, EXPERT_READY, slot);
    }
    void clear(uint32_t layer, uint32_t expert, uint32_t pool) {
        transition(layer, expert, pool, EXPERT_ABSENT, SLOT_UNASSIGNED);
    }

    uint32_t version(uint32_t layer, uint32_t expert) const {
        return versions_[idx(layer, expert)].load(std::memory_order_acquire);
    }

    void wait_version(uint32_t layer, uint32_t expert, uint32_t expected) const {
        const auto& v = versions_[idx(layer, expert)];
        uint32_t cur = v.load(std::memory_order_acquire);
        while (cur == expected) {
            slot_wait_addr(&v, &cur, sizeof(cur));
            cur = v.load(std::memory_order_acquire);
        }
    }

    // Cross-pool recency: bumped with the global token counter on every
    // successful pin; eviction scoring reads it (max(0, cur - last_used)).
    void touch_last_used(uint32_t layer, uint32_t expert, uint64_t token) {
        last_used_[idx(layer, expert)].store(token, std::memory_order_relaxed);
    }
    uint64_t last_used(uint32_t layer, uint32_t expert) const {
        return last_used_[idx(layer, expert)].load(std::memory_order_relaxed);
    }

private:
    size_t idx(uint32_t layer, uint32_t expert) const {
        return static_cast<size_t>(layer) * n_experts_ + expert;
    }
    size_t idx(uint32_t layer, uint32_t expert, uint32_t pool) const {
        return (static_cast<size_t>(layer) * n_experts_ + expert) * n_pools_ + pool;
    }
    uint32_t n_layers_, n_experts_, n_pools_, n_slots_;
    std::vector<std::atomic<uint32_t>> states_;
    std::vector<std::atomic<uint32_t>> slots_;
    std::vector<std::atomic<uint32_t>> versions_;
    std::vector<std::atomic<uint64_t>> last_used_;
};

// ---- bounded MPSC alloc-request queue -------------------------------------
// Compute threads push a WHOLE-LAYER request (bitmap of needed experts);
// scheduler thread pops. A request is a fixed POD:
//   header   layer u32 + total_tokens u32 + start_rdtsc u64   (16B)
//   wake     n_load_target (load count) u32 + batch_ready ptr u64      (16B)
//   bitmap   needed[8]                                        (64B)
//            == 96B total (the batch_ready pointer is the wake-once carrier;
//            without it exec would sleep per-expert version word).
// Producer sets n_load_target = number of experts it expects the scheduler to
// load and passes a pointer to its own counter; scheduler bumps + wakes it
// once per completed expert; exec sleeps once until count == n_load_target.
// Ring elements are PLAIN PODs guarded by a per-slot publish generation +
// release/acquire on head/tail - NOT std::atomic<T> (12B was already
// non-lock-free -> hidden lock; 96B would be worse). Multi-producer safe.
static constexpr uint32_t MAX_EXPERTS_PER_LAYER = 512;
static constexpr uint32_t BITMAP_WORDS = MAX_EXPERTS_PER_LAYER / 64;

struct slot_request_t {
    uint32_t layer        = 0;   // layer index this request covers
    uint32_t total_tokens = 0;   // [profile] batch tokens (ids->ne[1])
    uint64_t start_rdtsc  = 0;   // [profile] batch submit time (raw TSC)
    // n_load_target (2026-09): number of experts this request expects the
    // scheduler to load. Compute waits on *batch_ready until it reaches this.
    uint32_t n_load_target = 0;
    // wake-once counter (compute-side batch_await_t::done). A raw pointer keeps
    // slot_request_t trivially copyable for the plain ring.
    std::atomic<uint32_t>* batch_ready = nullptr;
    // All-or-nothing failure flag (M5): the scheduler sets *failed (and wakes
    // the batch word) when any still-need expert hard-fails. Exec wakes, reads
    // failed, and rolls its own pins back instead of scanning a partial B.
    std::atomic<bool>*      failed = nullptr;
    uint64_t needed[BITMAP_WORDS] = { 0 };         // bit e -> expert e needed
};
static_assert(sizeof(slot_request_t) == 104, "slot_request_t layout drifted");

// Convenience for the exec side: the wake-once counter + expected count.
struct batch_await_t {
    std::atomic<uint32_t> done{0};   // scheduler fetch_add per settled expert
    std::atomic<bool>     failed{false};   // scheduler sets on any hard failure
    uint32_t target = 0;             // == slot_request_t::n_load_target
    // Wait until `done` reaches `target` OR `failed` is set (wake-once; the
    // scheduler wakes this word on every settle and on failure).
    void wait() {
        uint32_t cur = done.load(std::memory_order_acquire);
        while (cur < target && !failed.load(std::memory_order_acquire)) {
            slot_wait_addr(&done, &cur, sizeof(cur));
            cur = done.load(std::memory_order_acquire);
        }
    }
    bool is_failed() const { return failed.load(std::memory_order_acquire); }
    void reset() { done.store(0, std::memory_order_relaxed); failed.store(false, std::memory_order_relaxed); target = 0; }
};

class mpsc_alloc_queue {
public:
    explicit mpsc_alloc_queue(uint32_t capacity) : cap_(capacity), ring_(capacity) {
        seqs_.reset(new std::atomic<uint32_t>[capacity]);
        for (uint32_t i = 0; i < capacity; ++i) seqs_[i].store(0, std::memory_order_relaxed);
    }

    void push(slot_request_t r) {
        // reserve a slot by claiming the tail counter (MPSC: fetch_add gives
        // each producer a unique slot index and the reservation's generation)
        uint32_t tail;
        for (;;) {
            const uint32_t head = head_.load(std::memory_order_acquire);
            tail = tail_.load(std::memory_order_relaxed);
            if (tail - head >= cap_) {   // full
                std::this_thread::yield();
                continue;
            }
            uint32_t expected = tail;
            if (tail_.compare_exchange_weak(expected, tail + 1,
                                            std::memory_order_acq_rel,
                                            std::memory_order_relaxed)) {
                break;   // claimed tail
            }
        }
        const uint32_t slot = tail % cap_;
        ring_[slot] = r;   // plain write payload
        // publish: the slot's generation = this reservation (head+1 base).
        // Consumers wait until the generation matches before reading (no ABA).
        seqs_[slot].store(tail + 1, std::memory_order_release);
    }

    bool pop(slot_request_t& out) {
        for (;;) {
            const uint32_t head = head_.load(std::memory_order_relaxed);
            const uint32_t tail = tail_.load(std::memory_order_acquire);
            if (head == tail) return false;   // empty
            const uint32_t slot = head % cap_;
            // wait for this slot's producer to publish (generation == head+1)
            if (seqs_[slot].load(std::memory_order_acquire) != head + 1) {
                std::this_thread::yield();
                continue;
            }
            out = ring_[slot];   // plain read, ordered after the acquire above
            // release the slot (only the consumer owns head)
            uint32_t expected = head;
            if (head_.compare_exchange_weak(expected, head + 1,
                                            std::memory_order_acq_rel,
                                            std::memory_order_relaxed)) {
                // no need to clear seqs_[slot]; the next producer for this
                // physical slot writes a fresh generation (head+1+cap) and the
                // consumer only proceeds when it matches that generation.
                return true;
            }
            // lost head CAS (another consumer); retry with fresh head
        }
    }

private:
    uint32_t cap_;
    std::atomic<uint32_t> head_{0}, tail_{0};
    std::vector<slot_request_t>         ring_;    // plain PODs
    std::unique_ptr<std::atomic<uint32_t>[]> seqs_;   // publish generation per slot
};

// ---- preallocated lock-free telemetry MPSC ring (ids + layer timing) ------
// Carries per-layer full routing ids (TELEMETRY_LAYER_IDS, emitted before
// pin_layer so the scheduler can update EST1/EMA/Markov and kick off d=1
// prefetch early) and per-layer execution timing (TELEMETRY_LAYER_TIMING,
// emitted after unpin for dynamic lag/compute profiling).
//
// Zero runtime heap allocation: headers and flat (experts, counts) slabs are
// preallocated once at init(capacity, n_expert). Non-blocking on overflow:
// drops and counts instead of stalling compute threads.
enum telemetry_kind : uint8_t {
    TELEMETRY_LAYER_IDS    = 1,
    TELEMETRY_LAYER_TIMING = 2,
};

static constexpr uint32_t TELEMETRY_MARKOV_SLAB_ELEMS = 128;

struct telemetry_hdr_t {
    uint8_t  kind         = 0;
    uint8_t  markov_k     = 0;   // experts per token in markov_slab_
    uint16_t n_active     = 0;   // active experts written to slab (0 for TIMING)
    uint16_t markov_n_tok = 0;   // sampled per-token rows in markov_slab_
    uint16_t pad0_        = 0;
    uint32_t layer        = 0;
    uint32_t batch_seq    = 0;   // monotonic ubatch id (groups layers of one pass)
    uint32_t n_t          = 0;   // tokens in this ubatch
    uint32_t n_hit        = 0;   // pin hits (TIMING)
    uint32_t n_miss       = 0;   // pin misses (TIMING)
    uint64_t tsc_a        = 0;   // IDS: ids_ready tsc; TIMING: pin_start tsc
    uint64_t tsc_b        = 0;   // TIMING: pin_done tsc
    uint64_t tsc_c        = 0;   // TIMING: exec_done tsc
};

class telemetry_ring {
public:
    telemetry_ring() = default;

    void init(uint32_t capacity, uint32_t max_experts_per_slot) {
        cap_ = capacity;
        stride_ = max_experts_per_slot;
        head_.store(0, std::memory_order_relaxed);
        tail_.store(0, std::memory_order_relaxed);
        drops_.store(0, std::memory_order_relaxed);
        headers_.assign(cap_, telemetry_hdr_t{});
        experts_slab_.assign(static_cast<size_t>(cap_) * stride_, 0);
        counts_slab_.assign(static_cast<size_t>(cap_) * stride_, 0);
        markov_slab_.assign(static_cast<size_t>(cap_) * TELEMETRY_MARKOV_SLAB_ELEMS, 0);
        seqs_.reset(new std::atomic<uint32_t>[cap_]);
        for (uint32_t i = 0; i < cap_; ++i) seqs_[i].store(0, std::memory_order_relaxed);
    }

    bool try_push_ids(uint32_t layer, uint32_t batch_seq, uint32_t n_t, uint64_t tsc_ids,
                      const uint16_t* experts, const uint16_t* counts, uint16_t n_active,
                      const uint16_t* tok_ids = nullptr, uint16_t markov_n_tok = 0, uint8_t markov_k = 0) {
        if (cap_ == 0) return false;
        uint32_t tail = 0;
        if (!reserve_slot(tail)) return false;
        const uint32_t slot = tail % cap_;
        const uint16_t n = (n_active <= stride_) ? n_active : static_cast<uint16_t>(stride_);
        const uint32_t mk_elems = static_cast<uint32_t>(markov_n_tok) * static_cast<uint32_t>(markov_k);
        const bool has_mk = (tok_ids != nullptr && mk_elems > 0 && mk_elems <= TELEMETRY_MARKOV_SLAB_ELEMS);
        telemetry_hdr_t& h = headers_[slot];
        h.kind         = TELEMETRY_LAYER_IDS;
        h.markov_k     = has_mk ? markov_k : 0;
        h.n_active     = n;
        h.markov_n_tok = has_mk ? markov_n_tok : 0;
        h.layer        = layer;
        h.batch_seq    = batch_seq;
        h.n_t          = n_t;
        h.n_hit        = 0;
        h.n_miss       = 0;
        h.tsc_a        = tsc_ids;
        h.tsc_b        = 0;
        h.tsc_c        = 0;
        if (n > 0 && experts && counts) {
            const size_t base = static_cast<size_t>(slot) * stride_;
            std::memcpy(experts_slab_.data() + base, experts, static_cast<size_t>(n) * sizeof(uint16_t));
            std::memcpy(counts_slab_.data() + base, counts, static_cast<size_t>(n) * sizeof(uint16_t));
        }
        if (has_mk) {
            const size_t mbase = static_cast<size_t>(slot) * TELEMETRY_MARKOV_SLAB_ELEMS;
            std::memcpy(markov_slab_.data() + mbase, tok_ids, static_cast<size_t>(mk_elems) * sizeof(uint16_t));
        }
        seqs_[slot].store(tail + 1, std::memory_order_release);
        return true;
    }

    bool try_push_timing(uint32_t layer, uint32_t batch_seq, uint32_t n_t,
                         uint64_t tsc_pin_start, uint64_t tsc_pin_done, uint64_t tsc_exec_done,
                         uint32_t n_hit, uint32_t n_miss) {
        if (cap_ == 0) return false;
        uint32_t tail = 0;
        if (!reserve_slot(tail)) return false;
        const uint32_t slot = tail % cap_;
        telemetry_hdr_t& h = headers_[slot];
        h.kind      = TELEMETRY_LAYER_TIMING;
        h.n_active  = 0;
        h.layer     = layer;
        h.batch_seq = batch_seq;
        h.n_t       = n_t;
        h.n_hit     = n_hit;
        h.n_miss    = n_miss;
        h.tsc_a     = tsc_pin_start;
        h.tsc_b     = tsc_pin_done;
        h.tsc_c     = tsc_exec_done;
        seqs_[slot].store(tail + 1, std::memory_order_release);
        return true;
    }

    // Single-consumer pop (scheduler thread). Copies sparse (experts, counts)
    // into caller-owned preallocated buffers. Non-blocking if next slot is
    // still being written by a producer.
    bool pop(telemetry_hdr_t& hdr_out, uint16_t* dst_experts, uint16_t* dst_counts, uint32_t dst_cap,
             uint16_t* dst_tok_ids = nullptr, uint32_t dst_tok_cap = 0) {
        if (cap_ == 0) return false;
        const uint32_t head = head_.load(std::memory_order_relaxed);
        const uint32_t tail = tail_.load(std::memory_order_acquire);
        if (head == tail) return false;
        const uint32_t slot = head % cap_;
        if (seqs_[slot].load(std::memory_order_acquire) != head + 1) {
            return false; // producer mid-write; pick up next tick
        }
        hdr_out = headers_[slot];
        const uint32_t n = (hdr_out.n_active <= dst_cap) ? hdr_out.n_active : dst_cap;
        if (n > 0 && dst_experts && dst_counts) {
            const size_t base = static_cast<size_t>(slot) * stride_;
            std::memcpy(dst_experts, experts_slab_.data() + base, static_cast<size_t>(n) * sizeof(uint16_t));
            std::memcpy(dst_counts, counts_slab_.data() + base, static_cast<size_t>(n) * sizeof(uint16_t));
        }
        hdr_out.n_active = static_cast<uint16_t>(n);
        const uint32_t mk_elems = static_cast<uint32_t>(hdr_out.markov_n_tok) * static_cast<uint32_t>(hdr_out.markov_k);
        if (hdr_out.kind == TELEMETRY_LAYER_IDS && mk_elems > 0 && dst_tok_ids && mk_elems <= dst_tok_cap) {
            const size_t mbase = static_cast<size_t>(slot) * TELEMETRY_MARKOV_SLAB_ELEMS;
            std::memcpy(dst_tok_ids, markov_slab_.data() + mbase, static_cast<size_t>(mk_elems) * sizeof(uint16_t));
        } else {
            hdr_out.markov_n_tok = 0;
            hdr_out.markov_k = 0;
        }
        head_.store(head + 1, std::memory_order_release);
        return true;
    }

    uint64_t drops() const { return drops_.load(std::memory_order_relaxed); }

private:
    bool reserve_slot(uint32_t& out_tail) {
        for (;;) {
            const uint32_t head = head_.load(std::memory_order_acquire);
            uint32_t tail = tail_.load(std::memory_order_relaxed);
            if (tail - head >= cap_) {
                drops_.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
            if (tail_.compare_exchange_weak(tail, tail + 1,
                                            std::memory_order_acq_rel,
                                            std::memory_order_relaxed)) {
                out_tail = tail;
                return true;
            }
        }
    }

    uint32_t cap_    = 0;
    uint32_t stride_ = 0;
    std::atomic<uint32_t> head_{0}, tail_{0};
    std::atomic<uint64_t> drops_{0};
    std::vector<telemetry_hdr_t>             headers_;
    std::vector<uint16_t>                    experts_slab_;
    std::vector<uint16_t>                    counts_slab_;
    std::vector<uint16_t>                    markov_slab_;
    std::unique_ptr<std::atomic<uint32_t>[]> seqs_;
};

} // namespace stream_moe
