#include <memory>
#include "backend/route_b_chain.h"
#include "backend/minigraph_exec.h"

#include "backend/alloc.h"
#include "backend/moe_backend.h"
#include "backend/scheduler.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif

namespace stream_moe {

// Best-fit-decreasing interval packing (defined below). Declared here so
// layout_arena (in the anonymous namespace) can use it.
static size_t pack_interval(const std::vector<ggml_tensor*> & nodes,
                            const std::vector<int> & start,
                            const std::vector<int> & end,
                            std::vector<int64_t> & out_off,
                            size_t align = 128,
                            ggml_backend_buffer_type_t buft = nullptr);

namespace {
struct shared_dev_buf_t {
    ggml_backend_buffer_t buf = nullptr;
    size_t                cap = 0;
    uint64_t              gen = 0;
};
static std::unordered_map<std::string, shared_dev_buf_t> g_shared_dev_bufs;

enum region_kind_t : size_t {
    REG_CARRY1   = 0,
    REG_CARRYN   = 1,
    REG_SYNC     = 2,
    REG_SCRATCH  = 3,
    REG_XFER     = 4,
    REG_MOE_EXEC = 5, // ex.result_bytes (base)
    REG_MOE_BUMP = 6, // acc_reserve + pool_bump_bytes
    REG_COUNT    = 7,
};

static void log_borrow_detail(const expert_scheduler::borrowed_region_grant_t grants[REG_COUNT],
                              const expert_scheduler::borrow_summary_t & summary) {
    static const char * kRegNames[REG_COUNT] = {
        "carry1", "carryN", "sync", "scratch", "xfer", "moe_base", "moe_bump"
    };
    const double mib = 1024.0 * 1024.0;
    fprintf(stderr, "[stream_moe]   fragments:");
    uint32_t n_frags = 0;
    for (size_t r = 0; r < REG_COUNT; ++r) {
        if (grants[r].size == 0) continue;
        ++n_frags;
        fprintf(stderr, " %s=%.1fMiB->g%u.c%u",
                kRegNames[r], grants[r].size / mib, grants[r].group_index, grants[r].col_index);
    }
    fprintf(stderr, " (total=%u)\n", n_frags);
    if (summary.n_sp_stats > 0) {
        size_t total_cap = 0;
        fprintf(stderr, "[stream_moe]   subpools:");
        for (uint32_t i = 0; i < summary.n_sp_stats; ++i) {
            const auto & st = summary.sp_stats[i];
            total_cap += st.slot_cap_bytes;
            const double sp_pct = st.n_slots ? (100.0 * st.borrowed_slots / st.n_slots) : 0.0;
            fprintf(stderr, " g%u:%u/%u(%.1f%%,used=%.1fMiB,cap=%.1fMiB)",
                    st.group, st.borrowed_slots, st.n_slots, sp_pct,
                    st.placed_bytes / mib, st.slot_cap_bytes / mib);
        }
        fprintf(stderr, " | sum_used=%.1fMiB sum_cap=%.1fMiB\n",
                summary.total_bytes / mib, total_cap / mib);
    }
}

struct region_slice_t {
    ggml_backend_buffer_t buf      = nullptr;
    char *                base     = nullptr;
    size_t                base_off = 0;
    size_t                size     = 0;
};

struct active_borrow_t {
    bool               active = false;
    expert_scheduler * sched  = nullptr;
    uint64_t           gen    = 0;
    size_t             total_bytes = 0;
    expert_scheduler::borrowed_region_grant_t grants[REG_COUNT]{};
    size_t             logged_hwm_bytes = 0;
    bool               logged_fallback  = false;
};
static std::unordered_map<std::string, active_borrow_t> g_active_borrows;

static bool prefill_borrow_enabled() {
    const char * v = std::getenv("STREAM_MOE_PREFILL_BORROW");
    if (!v || !*v) return true;
    return std::atoi(v) != 0;
}
static int64_t prefill_borrow_resident_ub() {
    const char * v = std::getenv("STREAM_MOE_ARENA_RESIDENT_UB");
    if (!v || !*v) return 8;
    const int64_t n = std::atoll(v);
    return n > 0 ? n : 8;
}
static uint32_t prefill_borrow_max_pct() {
    const char * v = std::getenv("STREAM_MOE_PREFILL_BORROW_PCT");
    if (!v || !*v) return 50;
    const int n = std::atoi(v);
    if (n <= 0) return 0;
    return static_cast<uint32_t>(n > 90 ? 90 : n);
}
static int64_t prefill_borrow_max_ub() {
    const char * v = std::getenv("STREAM_MOE_PREFILL_BORROW_MAX_UB");
    if (!v || !*v) return 0; // 0 = follow -ub
    const int64_t n = std::atoll(v);
    return n > 0 ? n : 0;
}

static void release_device_borrow(const std::string & D, const expert_scheduler * caller_sched = nullptr) {
    auto it = g_active_borrows.find(D);
    if (it == g_active_borrows.end() || !it->second.active) return;
    active_borrow_t & ab = it->second;
    // Only the owning scheduler (or unconditional teardown with caller_sched == nullptr)
    // may release an active prefill borrow; unrelated non-MoE models use g_shared_dev_bufs.
    if (caller_sched != nullptr && ab.sched != nullptr && ab.sched != caller_sched) {
        return;
    }
    if (ggml_backend_t be = route_b_device_backend(D.c_str())) {
        ggml_backend_synchronize(be);
    }
    if (ab.sched) {
        ab.sched->release_device_regions(D.c_str());
    }
    ab.active      = false;
    ab.sched       = nullptr;
    ab.total_bytes = 0;
    for (size_t r = 0; r < REG_COUNT; ++r) ab.grants[r] = expert_scheduler::borrowed_region_grant_t{};
    ++ab.gen;
}

// Flat open-addressing pointer hash map (zero per-entry heap allocations).
template <typename V>
struct flat_ptr_map_t {
    std::vector<const ggml_tensor *> keys;
    std::vector<V> vals;
    size_t mask = 0;
    size_t count = 0;

    static inline size_t hash_ptr(const ggml_tensor * p) {
        uint64_t x = reinterpret_cast<uintptr_t>(p);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return static_cast<size_t>(x);
    }

    void reset(size_t expected) {
        size_t cap = 64;
        const size_t min_cap = expected > 0 ? expected * 2 : 64;
        while (cap < min_cap) cap <<= 1;
        if (keys.size() < cap) {
            keys.assign(cap, nullptr);
            vals.resize(cap);
            mask = cap - 1;
        } else if (count > 0) {
            std::fill(keys.begin(), keys.end(), nullptr);
        }
        count = 0;
    }

    void clear() {
        if (count > 0 && !keys.empty()) {
            std::fill(keys.begin(), keys.end(), nullptr);
        }
        count = 0;
    }

    size_t size() const { return count; }
    bool empty() const { return count == 0; }

    void rehash(size_t new_cap) {
        std::vector<const ggml_tensor *> old_k = std::move(keys);
        std::vector<V> old_v = std::move(vals);
        keys.assign(new_cap, nullptr);
        vals.resize(new_cap);
        mask = new_cap - 1;
        count = 0;
        for (size_t i = 0; i < old_k.size(); ++i) {
            if (old_k[i]) set(old_k[i], old_v[i]);
        }
    }

    inline void set(const ggml_tensor * k, const V & v) {
        if (!k) return;
        if (keys.empty() || (count + 1) * 2 >= keys.size()) {
            rehash(keys.empty() ? 64 : keys.size() * 2);
        }
        size_t i = hash_ptr(k) & mask;
        while (keys[i] && keys[i] != k) i = (i + 1) & mask;
        if (!keys[i]) {
            keys[i] = k;
            ++count;
        }
        vals[i] = v;
    }

    inline const V * find_ptr(const ggml_tensor * k) const {
        if (!k || keys.empty()) return nullptr;
        size_t i = hash_ptr(k) & mask;
        while (keys[i]) {
            if (keys[i] == k) return &vals[i];
            i = (i + 1) & mask;
        }
        return nullptr;
    }

    inline bool contains(const ggml_tensor * k) const {
        return find_ptr(k) != nullptr;
    }

    template <typename Fn>
    void for_each(Fn && fn) const {
        for (size_t i = 0; i < keys.size(); ++i) {
            if (keys[i]) fn(keys[i], vals[i]);
        }
    }
};

struct chain_csr_scratch_t {
    flat_ptr_map_t<int> node_idx;
    std::vector<int> deg;
    std::vector<int> off;
    std::vector<int> cur;
    std::vector<int> edges;
    std::vector<int> q;
    std::vector<char> inq;
    const ggml_cgraph * cached_gf = nullptr;
    int cached_n = -1;
    bool verify_fresh = false;
    std::vector<char> cached_chain;
    std::vector<int> cached_closure;
    std::vector<int> cached_sched_layers;
    int cached_n_anchors = 0;
};

static chain_csr_scratch_t & chain_csr_scratch() {
    static thread_local chain_csr_scratch_t tl;
    return tl;
}

static void build_graph_csr(const ggml_cgraph * gf, chain_csr_scratch_t & sc) {
    const int N = gf ? gf->n_nodes : 0;
    sc.node_idx.reset((size_t) N);
    for (int i = 0; i < N; ++i) {
        sc.node_idx.set(gf->nodes[i], i);
    }
    sc.deg.assign(N, 0);
    int total_edges = 0;
    for (int j = 0; j < N; ++j) {
        const ggml_tensor * nj = gf->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = nj->src[s];
            if (!src) continue;
            if (const int * si = sc.node_idx.find_ptr(src)) {
                sc.deg[*si]++;
                total_edges++;
            }
        }
    }
    sc.off.resize(N + 1);
    sc.off[0] = 0;
    for (int i = 0; i < N; ++i) sc.off[i + 1] = sc.off[i] + sc.deg[i];
    sc.cur.assign(sc.off.begin(), sc.off.begin() + N);
    sc.edges.resize(total_edges);
    for (int j = 0; j < N; ++j) {
        const ggml_tensor * nj = gf->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = nj->src[s];
            if (!src) continue;
            if (const int * si = sc.node_idx.find_ptr(src)) {
                sc.edges[sc.cur[*si]++] = j;
            }
        }
    }
    sc.cached_gf = gf;
    sc.cached_n = N;
}

struct region_plan_t {
    std::string dev;
    ggml_backend_buffer_t buf = nullptr;
    size_t cap = 0;
    uint64_t buf_gen = 0;
    bool owns_buf = true;
    bool uses_borrow = false;
    uint64_t borrow_gen = 0;
    int64_t plan_n_tok = 0;
    region_slice_t regions[REG_COUNT];
    size_t off_carryN = 0, off_sync = 0, off_scratch = 0, off_xfer = 0;
    size_t carry1_size = 0, carryN_size = 0, sync_size = 0, scratch_size = 0, xfer_size = 0, moe_exec_size = 0, moe_bump_size = 0;
    size_t need = 0;
    flat_ptr_map_t<size_t> carry1_off, carryN_off, sync_off, scratch_off, xfer_off;
    std::vector<const ggml_tensor*> cross_device;   // carry a remote consumer reads
};

struct route_b_chain_state_t {
    void * fullalloc_buf = nullptr;
    size_t fullalloc_cap = 0;
    ggml_backend_buffer_t arena = nullptr;
    size_t arena_cap = 0;
    size_t arena_closure_off = 0;
    size_t arena_closure_size = 0;
    int    dump_ubatch = -1;
    int    build_id = 0;
    std::map<std::string, region_plan_t> plans;
    std::map<std::string, ggml_backend_t> dev_backends;
    std::vector<std::string> dev_names = { "" };
    flat_ptr_map_t<uint8_t> node_dev;
    flat_ptr_map_t<ggml_backend_dev_t> node_physical;
    std::vector<route_b_relay_t> relays;
    std::unordered_map<int32_t, std::vector<const route_b_relay_t *>> relays_by_layer;
    bool relays_index_dirty = true;
    std::vector<ggml_tensor*> relay_views;
    ggml_context * relay_ctx = nullptr;
#if defined(STREAM_MOE_ROUTE_B) && defined(STREAM_MOE_TENSOR_DUMP)
    std::vector<const ggml_tensor*> export_retained;
#endif
    std::deque<moe_layer_exec_t> closures;
    std::unordered_map<int, const moe_layer_exec_t *> layer_exec_single;
    std::map<int, std::vector<ggml_tensor*>> layer_nodes;
    std::unordered_map<const ggml_tensor*, int32_t> node_to_layer;
    bool node_to_layer_dirty = true;
    std::map<int, std::vector<ggml_tensor*>> layer_nodes_all;
    flat_ptr_map_t<int> official_layer;
    flat_ptr_map_t<int32_t> use_count;
    std::map<int, moe_layer_plan_t> layer_plan;
};

static const void * g_active_model_key = nullptr;
static const void * g_active_chain_key = nullptr;
static std::unordered_map<const void *, std::vector<std::string>> g_model_expert_pool_devs;
static std::unordered_map<const void *, std::unique_ptr<route_b_chain_state_t>> g_chain_states;
static route_b_chain_state_t & st() {
    auto & ptr = g_chain_states[g_active_chain_key];
    if (!ptr) ptr = std::make_unique<route_b_chain_state_t>();
    return *ptr;
}
static std::vector<std::string> & model_expert_pool_devs() {
    return g_model_expert_pool_devs[g_active_model_key];
}

#define g_fullalloc_buf      (st().fullalloc_buf)
#define g_fullalloc_cap      (st().fullalloc_cap)
#define g_arena              (st().arena)
#define g_arena_cap          (st().arena_cap)
#define g_arena_closure_off  (st().arena_closure_off)
#define g_arena_closure_size (st().arena_closure_size)
#define g_dump_ubatch        (st().dump_ubatch)
#define g_build_id           (st().build_id)
#define g_plans              (st().plans)
#define g_dev_backends       (st().dev_backends)
#define g_node_dev           (st().node_dev)
#define g_node_physical      (st().node_physical)
#define g_relays             (st().relays)
#define g_relay_views        (st().relay_views)
#define g_relay_ctx          (st().relay_ctx)
#define g_export_retained    (st().export_retained)
#define g_closures           (st().closures)
#define g_layer_exec_single  (st().layer_exec_single)
#define g_layer_nodes        (st().layer_nodes)
#define g_layer_nodes_all    (st().layer_nodes_all)
#define g_official_layer     (st().official_layer)
#define g_layer_plan         (st().layer_plan)
#define g_expert_pool_devs   (model_expert_pool_devs())

bool chain_is_alias_op(const ggml_tensor * n);   // defined later in this file
bool chain_is_view_op(const ggml_tensor * n);    // defined later in this file
constexpr size_t kResidentLeafMaxBytes = 1u << 20;   // 1 MiB

// Build the per-layer plan (head / MoE / tail / moe_out) from the captured layer
// list + the MoE closure. Same split rule as the old runtime code in
// exec_layer_burst: tail = forward closure of ffn_moe_out inside the layer;
// head = the rest (minus the MoE closure itself).
void build_layer_plans(const std::vector<uint8_t> * in_closure_nodes = nullptr) {
    g_layer_plan.clear();
    const auto & sc = chain_csr_scratch();
    const int N = sc.cached_n > 0 ? sc.cached_n : 0;
    static thread_local std::vector<int> tl_in_layer_ep;
    static thread_local std::vector<int> tl_down_ep;
    static thread_local int tl_ep = 0;
    if ((int) tl_in_layer_ep.size() < N) {
        tl_in_layer_ep.assign(N, 0);
        tl_down_ep.assign(N, 0);
    }

    // Group closures by graph logical layer (preserving closure_id / graph order).
    std::map<int, std::vector<const moe_layer_exec_t *>> closures_by_layer;
    for (const auto & ex : g_closures) {
        if (ex.layer >= 0 && !ex.compute.empty()) {
            closures_by_layer[ex.layer].push_back(&ex);
        }
    }

    for (auto & kv : g_layer_nodes) {
        const int L = kv.first;
        const std::vector<ggml_tensor*> & lns = kv.second;
        moe_layer_plan_t plan;
        plan.layer = L;
        plan.all = lns;
        auto cit = closures_by_layer.find(L);
        if (cit != closures_by_layer.end()) {
            plan.closures = cit->second;
        }

        if (++tl_ep == 0) {
            std::fill(tl_in_layer_ep.begin(), tl_in_layer_ep.end(), 0);
            std::fill(tl_down_ep.begin(), tl_down_ep.end(), 0);
            tl_ep = 1;
        }
        const int ep = tl_ep;

        std::vector<int> lnode_ids(lns.size(), -1);
        for (size_t i = 0; i < lns.size(); ++i) {
            if (const int * pid = sc.node_idx.find_ptr(lns[i])) {
                lnode_ids[i] = *pid;
                tl_in_layer_ep[*pid] = ep;
            }
        }
        auto in_any_closure = [&](size_t i, const ggml_tensor * t) {
            if (plan.closures.empty()) return false;
            if (in_closure_nodes && lnode_ids[i] >= 0 && lnode_ids[i] < (int) in_closure_nodes->size()) {
                return (*in_closure_nodes)[lnode_ids[i]] != 0;
            }
            for (const auto * c : plan.closures) {
                for (const auto * cn : c->compute) if (cn == t) return true;
            }
            return false;
        };

        if (plan.closures.size() <= 1) {
            const moe_layer_exec_t * ex = plan.closures.empty() ? nullptr : plan.closures[0];
            plan.moe = ex;
            const ggml_tensor * out = ex ? ex->moe_out : nullptr;
            if (!out && ex) {
                for (const auto * cn : ex->compute) {
                    if (route_b_is_moe_exit_node(cn)) { out = cn; break; }
                }
            }
            plan.moe_out = const_cast<ggml_tensor*>(out);

            std::vector<char> down(lns.size(), 0);
            if (out) {
                if (const int * oid = sc.node_idx.find_ptr(out)) {
                    if (tl_in_layer_ep[*oid] == ep) {
                        tl_down_ep[*oid] = ep;
                        for (size_t i = 0; i < lns.size(); ++i) {
                            if (lnode_ids[i] == *oid) { down[i] = 1; break; }
                        }
                    }
                }
            }
            bool changed = true;
            while (changed) {
                changed = false;
                for (size_t i = 0; i < lns.size(); ++i) {
                    if (down[i]) continue;
                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                        const ggml_tensor * src = lns[i]->src[s];
                        if (!src) continue;
                        const int * pid = sc.node_idx.find_ptr(src);
                        if (pid && tl_down_ep[*pid] == ep) {
                            down[i] = 1;
                            if (lnode_ids[i] >= 0) tl_down_ep[lnode_ids[i]] = ep;
                            changed = true;
                            break;
                        }
                    }
                }
            }
            plan.head.reserve(lns.size());
            plan.tail.reserve(lns.size() / 4 + 8);
            for (size_t i = 0; i < lns.size(); ++i) {
                if (in_any_closure(i, lns[i])) continue;
                if (down[i]) plan.tail.push_back(lns[i]);
                else         plan.head.push_back(lns[i]);
            }
#ifdef STREAM_MOE_TENSOR_DUMP
            if (std::getenv("STREAM_MOE_TMP_DENSE_DEBUG")) {
                size_t outside = 0;
                for (const auto * cn : (ex ? ex->compute : std::vector<ggml_tensor*>{})) {
                    const int * pid = sc.node_idx.find_ptr(cn);
                    if (!pid || tl_in_layer_ep[*pid] != ep) ++outside;
                }
                if (outside)
                    fprintf(stderr, "[route_b_verify] L%d closure has %zu node(s) outside layer list (lns=%zu)\n",
                            L, outside, lns.size());
            }
#endif
        } else {
            // Multi-closure layer: partition dense nodes into ordered stages around
            // closures [c_0, c_1, ..., c_{K-1}]. Respect BOTH explicit src[] data
            // dependencies AND graph order after each closure's exit node so
            // implicit in-place buffer orderings (e.g. SET_ROWS into KV cache ->
            // FLASH_ATTN_EXT reading the KV leaf after MoVA Vcur_routed) are
            // strictly preserved.
            const size_t K = plan.closures.size();
            std::vector<int> closure_exit_id(K, -1);
            std::vector<int> node_rank(N, 0);
            std::vector<int> lrank(lns.size(), 0);
            for (size_t k = 0; k < K; ++k) {
                const moe_layer_exec_t * ck = plan.closures[k];
                const int r = static_cast<int>(k) + 1;
                int max_cid = -1;
                for (const auto * cn : ck->compute) {
                    if (const int * pid = sc.node_idx.find_ptr(cn)) {
                        if (tl_in_layer_ep[*pid] == ep) node_rank[*pid] = std::max(node_rank[*pid], r);
                        if (*pid > max_cid) max_cid = *pid;
                    }
                }
                if (ck->moe_out) {
                    if (const int * oid = sc.node_idx.find_ptr(ck->moe_out)) max_cid = *oid;
                }
                closure_exit_id[k] = max_cid;
            }
            for (size_t i = 0; i < lns.size(); ++i) {
                if (in_any_closure(i, lns[i])) continue;
                const int nid = lnode_ids[i];
                if (nid < 0) continue;
                int r = 0;
                for (size_t k = 0; k < K; ++k) {
                    if (closure_exit_id[k] >= 0 && nid > closure_exit_id[k]) {
                        r = static_cast<int>(k) + 1;
                    }
                }
                lrank[i] = r;
                node_rank[nid] = std::max(node_rank[nid], r);
            }
            bool changed = true;
            while (changed) {
                changed = false;
                for (size_t i = 0; i < lns.size(); ++i) {
                    if (in_any_closure(i, lns[i])) continue;
                    int r = lrank[i];
                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                        const ggml_tensor * src = lns[i]->src[s];
                        if (!src) continue;
                        if (const int * pid = sc.node_idx.find_ptr(src)) {
                            if (tl_in_layer_ep[*pid] == ep && node_rank[*pid] > r) {
                                r = node_rank[*pid];
                            }
                        }
                    }
                    if (r > lrank[i]) {
                        lrank[i] = r;
                        if (lnode_ids[i] >= 0) node_rank[lnode_ids[i]] = r;
                        changed = true;
                    }
                }
            }
            std::vector<std::vector<ggml_tensor*>> dense_buckets(K + 1);
            for (size_t i = 0; i < lns.size(); ++i) {
                if (in_any_closure(i, lns[i])) continue;
                dense_buckets[static_cast<size_t>(lrank[i])].push_back(lns[i]);
            }
            for (size_t k = 0; k < K; ++k) {
                if (!dense_buckets[k].empty()) {
                    moe_layer_stage_t stg;
                    stg.is_moe = false;
                    stg.dense  = std::move(dense_buckets[k]);
                    plan.stages.push_back(std::move(stg));
                }
                moe_layer_stage_t mstg;
                mstg.is_moe = true;
                mstg.moe    = plan.closures[k];
                plan.stages.push_back(std::move(mstg));
            }
            if (!dense_buckets[K].empty()) {
                moe_layer_stage_t stg;
                stg.is_moe = false;
                stg.dense  = std::move(dense_buckets[K]);
                plan.stages.push_back(std::move(stg));
            }
        }
        g_layer_plan[L] = std::move(plan);
    }
}

// Consumer check (docs/ROUTE_B_LAYER_OWNERSHIP.md 3.1 Check 1): a layer's
// intermediate must not be consumed outside the layer, except the layer output
// consumed by the next layer. Reports layers with more than one forward
// cross-layer source and any backward edge. Diagnostics only (no hard fail).
void verify_layer_consumers(const ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor*, int> nlayer;
    nlayer.reserve((size_t) gf->n_nodes * 2);
    for (auto & kv : g_layer_nodes_all)
        for (auto * nd : kv.second) nlayer[nd] = kv.first;

    std::map<int, std::set<const ggml_tensor*>> fwd;   // layer -> nodes consumed by a later layer
    int backward = 0;
    for (int i = 0; i < gf->n_nodes; ++i) {
        const ggml_tensor * nd = gf->nodes[i];
        auto it = nlayer.find(nd);
        if (it == nlayer.end()) continue;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = nd->src[s];
            if (!src) continue;
            auto sit = nlayer.find(src);
            if (sit == nlayer.end()) continue;       // external / model I/O
            if (sit->second == it->second) continue;
            if (sit->second < it->second) fwd[sit->second].insert(src);
            else {                        // consumer in an earlier layer
                ++backward;
                if (backward <= 12)
                    fprintf(stderr, "[route_b_verify] backward: consumer L%d '%s' (%s) <- src L%d '%s' (%s)\n",
                            it->second, nd->name ? nd->name : "?", ggml_op_name(nd->op),
                            sit->second, src->name ? src->name : "?", ggml_op_name(src->op));
            }
        }
    }
    for (auto & kv : fwd) {
        if (kv.second.size() > 1) {
            fprintf(stderr, "[route_b_verify] L%d has %zu nodes consumed by later layers:",
                    kv.first, kv.second.size());
            for (auto * t : kv.second) fprintf(stderr, " %s", t->name ? t->name : "?");
            fprintf(stderr, "\n");
        }
    }
    if (backward)
        fprintf(stderr, "[route_b_verify] %d backward cross-layer edge(s)\n", backward);
}

// R3: lay out the whole-layer arena as [carry][compact][closure] and point every
// captured node's buffer/data at it, so the scheduler skips them (no whole-graph
// compute buffer). carry = captured tensor consumed in another layer (fixed,
// first); compact = within-layer temporaries (per-layer bump, reused across
// layers); closure = the MoE closure block (moe_chain_fullalloc_buffer returns
// its base). docs/LAYER_EXECUTOR_DESIGN.md 4.2/4.3.
void layout_arena(ggml_backend_t our_backend, const ggml_cgraph * gf) {
    if (g_layer_nodes.empty()) return;
    ++g_build_id;
    const int N = gf->n_nodes;

    auto & sc = chain_csr_scratch();
    if (sc.cached_gf != gf || sc.cached_n != N || sc.node_idx.empty()) {
        build_graph_csr(gf, sc);
    }
    const auto & node_idx = sc.node_idx;

    // Record official whole-graph consumer counts so Route-B subgraphs can seed
    // visited_hash_set / use_counts for backend fusion passes safely.
    st().use_count.reset(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        const ggml_tensor * nd = gf->nodes[i];
        if (!nd) continue;
        const size_t h = ggml_hash_find(&gf->visited_hash_set, nd);
        if (h != GGML_HASHSET_FULL && ggml_bitset_get(gf->visited_hash_set.used, h)) {
            st().use_count.set(nd, gf->use_counts[h]);
        }
    }

    // Token count of this build (ids ne[1], fallback to inp_tokens/inp_pos ne[0] for dense/draft graphs).
    int64_t n_tok = -1;
    for (int i = 0; i < N; ++i) {
        const ggml_tensor * nd = gf->nodes[i];
        if (nd->op == GGML_OP_MUL_MAT_ID && nd->src[2]) { n_tok = nd->src[2]->ne[1]; break; }
    }
    if (n_tok <= 0) {
        for (int i = 0; i < gf->n_leafs; ++i) {
            const ggml_tensor * lf = gf->leafs[i];
            if (!lf || !lf->name) continue;
            if (std::strcmp(lf->name, "inp_tokens") == 0 || std::strcmp(lf->name, "inp_pos") == 0) {
                n_tok = lf->ne[0];
                break;
            }
        }
    }

    // Intern device names to small integer IDs (0 = host "", 1..K = non-host devices).
    std::vector<std::string> & dev_names = st().dev_names;
    dev_names.clear();
    dev_names.push_back("");
    auto intern_dev_name = [&](const char * name) -> uint8_t {
        if (!name || !name[0]) return 0;
        for (size_t i = 1; i < dev_names.size(); ++i) {
            if (dev_names[i] == name) return static_cast<uint8_t>(i);
        }
        dev_names.emplace_back(name);
        return static_cast<uint8_t>(dev_names.size() - 1);
    };

    ggml_backend_dev_t our_dev = ggml_backend_get_device(our_backend);
    // Tiny pointer cache for ggml_backend_dev_t -> dev_id (at most 2-4 physical devices).
    ggml_backend_dev_t dev_ptr_keys[8]{};
    uint8_t dev_ptr_ids[8]{};
    int dev_ptr_n = 0;
    auto dev_id_of = [&](ggml_backend_dev_t d) -> uint8_t {
        if (!d) return 0;
        for (int k = 0; k < dev_ptr_n; ++k) {
            if (dev_ptr_keys[k] == d) return dev_ptr_ids[k];
        }
        uint8_t id = 0;
        if (d != our_dev && ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            id = intern_dev_name(ggml_backend_dev_name(d));
        }
        if (dev_ptr_n < 8) {
            dev_ptr_keys[dev_ptr_n] = d;
            dev_ptr_ids[dev_ptr_n] = id;
            ++dev_ptr_n;
        }
        return id;
    };

    constexpr uint8_t kDevUnset = 255;
    constexpr uint8_t F_CLOSURE     = 1u << 0;
    constexpr uint8_t F_CARRY       = 1u << 1;
    constexpr uint8_t F_SYNC        = 1u << 2;
    constexpr uint8_t F_CROSS_UNIT  = 1u << 3;
    constexpr uint8_t F_OUTPUT_ROOT = 1u << 4;

    static thread_local std::vector<int>     tl_nlayer;
    static thread_local std::vector<uint8_t> tl_dev_of;
    static thread_local std::vector<uint8_t> tl_flags;
    static thread_local std::vector<int>     tl_max_cons;
    static thread_local std::vector<uint8_t> tl_cons_dev;
    static thread_local std::vector<int>     tl_unit_of;
    static thread_local std::vector<int>     tl_max_unit_cons;
    static thread_local std::vector<int>     tl_stage_of;

    tl_nlayer.assign(N, -1);
    tl_dev_of.assign(N, kDevUnset);
    tl_flags.assign(N, 0);
    tl_max_cons.assign(N, -1);
    tl_cons_dev.assign(N, kDevUnset);
    tl_unit_of.assign(N, -1);
    tl_max_unit_cons.assign(N, -1);
    tl_stage_of.assign(N, ROUTE_B_XFER_LAYER_FRONT);

    for (auto & kv : g_layer_nodes_all) {
        const int L = kv.first;
        for (auto * nd : kv.second) {
            if (const int * id = node_idx.find_ptr(nd)) tl_nlayer[*id] = L;
        }
    }

    for (int i = 0; i < N; ++i) {
        if (tl_nlayer[i] < 0) continue;
        const ggml_tensor * nd = gf->nodes[i];
        auto * physical = route_b_op_physical(nd);
        if (!physical || physical == our_dev) {
            GGML_ABORT("RouteB: unknown physical placement for '%s'", nd->name);
        }
        tl_dev_of[i] = dev_id_of(physical);
    }

    const uint8_t closure_dev_id = intern_dev_name(route_b_closure_device());
    for (auto & ex : g_closures) {
        for (const ggml_tensor * cn : ex.compute) {
            if (const int * id = node_idx.find_ptr(cn)) {
                tl_dev_of[*id] = closure_dev_id;
                tl_flags[*id] |= F_CLOSURE;
                tl_stage_of[*id] = ROUTE_B_XFER_CLOSURE;
            }
        }
    }
    for (auto & kv : g_layer_plan) {
        if (!kv.second.stages.empty()) {
            for (size_t si = 0; si < kv.second.stages.size(); ++si) {
                const auto & stg = kv.second.stages[si];
                const int stg_tag = ROUTE_B_XFER_STAGE_BASE + static_cast<int>(si);
                if (stg.is_moe && stg.moe) {
                    for (const ggml_tensor * cn : stg.moe->compute) {
                        if (const int * id = node_idx.find_ptr(cn)) tl_stage_of[*id] = stg_tag;
                    }
                } else {
                    for (const ggml_tensor * t : stg.dense) {
                        if (const int * id = node_idx.find_ptr(t)) tl_stage_of[*id] = stg_tag;
                    }
                }
            }
        } else {
            for (const ggml_tensor * t : kv.second.tail) {
                if (const int * id = node_idx.find_ptr(t)) {
                    if (tl_stage_of[*id] == ROUTE_B_XFER_LAYER_FRONT) {
                        tl_stage_of[*id] = ROUTE_B_XFER_TAIL;
                    }
                }
            }
        }
    }

    // Propagate closure_dev to pure alias/view nodes whose root is in the MoE closure.
    for (int i = 0; i < N; ++i) {
        const ggml_tensor * nd = gf->nodes[i];
        if (!nd || !chain_is_alias_op(nd) || !nd->view_src) continue;
        const ggml_tensor * root = nd;
        while (root && root->view_src) root = root->view_src;
        if (const int * rid = node_idx.find_ptr(root)) {
            if (tl_flags[*rid] & F_CLOSURE) {
                tl_dev_of[i] = closure_dev_id;
                tl_flags[i] |= F_CLOSURE;
            }
        }
    }

    // Single pass: carry detection + carry distance & max consumer device.
    std::vector<int> carry_ids;
    carry_ids.reserve(256);
    for (int i = 0; i < N; ++i) {
        const int nl = tl_nlayer[i];
        if (nl < 0) continue;
        const ggml_tensor * nd = gf->nodes[i];
        const uint8_t nd_dev = (tl_dev_of[i] != kDevUnset) ? tl_dev_of[i] : 0;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = nd->src[s];
            if (!src) continue;
            while (src->view_src) src = src->view_src;
            const int * sidp = node_idx.find_ptr(src);
            if (!sidp) continue;
            const int sid = *sidp;
            const int sl = tl_nlayer[sid];
            if (sl < 0 || sl == nl) continue;
            if (!(tl_flags[sid] & F_CARRY)) {
                tl_flags[sid] |= F_CARRY;
                carry_ids.push_back(sid);
            }
            if (tl_max_cons[sid] < nl) {
                tl_max_cons[sid] = nl;
                tl_cons_dev[sid] = nd_dev;
            }
        }
    }

#ifdef STREAM_MOE_TENSOR_DUMP
    if (std::getenv("STREAM_MOE_TMP_DENSE_DEBUG")) {
        size_t c1_b = 0, cN_b = 0, c1_max = 0;
        int c1_n = 0, cN_n = 0;
        for (int sid : carry_ids) {
            const ggml_tensor * nd = gf->nodes[sid];
            if (nd->view_src || tl_nlayer[sid] < 0 || tl_max_cons[sid] < 0) continue;
            const size_t nb = ggml_nbytes(nd);
            if (tl_max_cons[sid] - tl_nlayer[sid] <= 1) { ++c1_n; c1_b += nb; if (nb > c1_max) c1_max = nb; }
            else                                        { ++cN_n; cN_b += nb; }
        }
        fprintf(stderr, "[route_b_verify] carry: cross-1 n=%d bytes=%zu (max=%zu) | cross-N n=%d bytes=%zu\n",
                c1_n, c1_b, c1_max, cN_n, cN_b);
        for (int sid : carry_ids) {
            const ggml_tensor * nd = gf->nodes[sid];
            if (nd->view_src || tl_nlayer[sid] < 0 || tl_max_cons[sid] < 0) continue;
            if (tl_max_cons[sid] - tl_nlayer[sid] > 1)
                fprintf(stderr, "[route_b_verify]   cross-N '%s' L%d -> L%d sz=%zu\n",
                        nd->name ? nd->name : "?", tl_nlayer[sid], tl_max_cons[sid], ggml_nbytes(nd));
        }
    }
#endif

    // ---- carry split: cross-1 (double-buffered pipeline) + cross-N (retained)
    std::vector<int> c1_ids, cN_ids;
    c1_ids.reserve(carry_ids.size());
    for (int sid : carry_ids) {
        const ggml_tensor * nd = gf->nodes[sid];
        if (nd->view_src || tl_nlayer[sid] < 0 || tl_max_cons[sid] < 0) continue;
        if (tl_max_cons[sid] - tl_nlayer[sid] <= 1) c1_ids.push_back(sid);
        else                                        cN_ids.push_back(sid);
    }
#if defined(STREAM_MOE_ROUTE_B) && defined(STREAM_MOE_TENSOR_DUMP)
    for (const ggml_tensor * t : g_export_retained) {
        const int * idp = node_idx.find_ptr(t);
        if (!idp || tl_nlayer[*idp] < 0) continue;
        const int id = *idp;
        if (!(tl_flags[id] & F_CARRY)) {
            tl_flags[id] |= F_CARRY;
            carry_ids.push_back(id);
        }
        c1_ids.erase(std::remove(c1_ids.begin(), c1_ids.end(), id), c1_ids.end());
        if (std::find(cN_ids.begin(), cN_ids.end(), id) == cN_ids.end()) cN_ids.push_back(id);
    }
#endif

    // ---- submission units + sync-boundary set (docs/DEVICE_FOLD_HEAD_FUSION.md B0b)
    struct unit_t { std::vector<ggml_tensor*> nodes; int closure_id = -1; int layer = -1; };
    std::vector<unit_t> units;
    units.reserve(g_layer_nodes.size() + 4);
    {
        std::vector<int> lys;
        lys.reserve(g_layer_nodes.size());
        for (auto & kv : g_layer_nodes) lys.push_back(kv.first);
        const int nL = (int) lys.size();
        std::vector<char> head_taken((size_t) nL, 0);
        auto add_unit = [&](unit_t && u) {
            const int uid = (int) units.size();
            for (auto * nd : u.nodes) {
                if (const int * idp = node_idx.find_ptr(nd)) tl_unit_of[*idp] = uid;
            }
            units.push_back(std::move(u));
        };
        for (int i = 0; i < nL; ++i) {
            const int L = lys[(size_t) i];
            const moe_layer_plan_t * lp = moe_chain_layer_plan(L);
            if (lp && !lp->stages.empty()) {
                for (const auto & stg : lp->stages) {
                    unit_t u;
                    u.layer = L;
                    if (stg.is_moe && stg.moe) {
                        u.closure_id = stg.moe->closure_id;
                        u.nodes = stg.moe->compute;
                    } else {
                        u.nodes = stg.dense;
                    }
                    add_unit(std::move(u));
                }
                continue;
            }
            const moe_layer_exec_t * ex = moe_chain_layer_exec(L);
            if (!head_taken[(size_t) i] && lp && !lp->head.empty()) {
                unit_t u;
                u.layer = L;
                u.nodes = lp->head;
                add_unit(std::move(u));
            }
            unit_t u;
            u.layer = L;
            u.closure_id = ex ? ex->closure_id : -1;
            size_t est = (ex ? ex->compute.size() : 0) + (lp ? lp->tail.size() : 0);
            const moe_layer_plan_t * lpn = (i + 1 < nL && !head_taken[(size_t) i + 1])
                ? moe_chain_layer_plan(lys[(size_t) i + 1]) : nullptr;
            if (lpn && lpn->stages.empty() && !lpn->head.empty()) est += lpn->head.size();
            u.nodes.reserve(est);
            if (ex) u.nodes.insert(u.nodes.end(), ex->compute.begin(), ex->compute.end());
            if (lp) u.nodes.insert(u.nodes.end(), lp->tail.begin(), lp->tail.end());
            if (lpn && lpn->stages.empty() && !lpn->head.empty()) {
                u.nodes.insert(u.nodes.end(), lpn->head.begin(), lpn->head.end());
                head_taken[(size_t) i + 1] = 1;
            }
            add_unit(std::move(u));
        }
        // Defensive: every captured node still belongs to exactly one unit.
        std::vector<int> layer_to_unit;
        for (int k = 0; k < (int) units.size(); ++k) {
            const int cl = units[(size_t) k].layer;
            if (cl >= 0) {
                if (cl >= (int) layer_to_unit.size()) layer_to_unit.resize((size_t) cl + 1, -1);
                layer_to_unit[(size_t) cl] = k;
            }
        }
        for (auto & kv : g_layer_nodes) {
            const int ui = (kv.first >= 0 && kv.first < (int) layer_to_unit.size()) ? layer_to_unit[(size_t) kv.first] : -1;
            if (ui < 0) continue;
            for (auto * nd : kv.second) {
                if (const int * idp = node_idx.find_ptr(nd)) {
                    if (tl_unit_of[*idp] < 0) tl_unit_of[*idp] = ui;
                }
            }
        }
    }

    // Mark cross-unit consumers in O(E) with zero heap allocations (replaces map<tensor*, set<int>>).
    for (int i = 0; i < N; ++i) {
        const ggml_tensor * nd = gf->nodes[i];
        if (chain_is_alias_op(nd)) continue;
        const int cu = tl_unit_of[i];
        if (cu < 0) continue;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = nd->src[s];
            if (!src) continue;
            // Only unwrap true views (view_src != nullptr); GGML_OP_CONT allocates its
            // own buffer and must be marked F_SYNC when crossing a submission unit boundary.
            while (src && src->view_src) src = src->view_src;
            if (!src) continue;
            if (const int * sidp = node_idx.find_ptr(src)) {
                const int su = tl_unit_of[*sidp];
                if (su >= 0 && su != cu) {
                    tl_flags[*sidp] |= F_CROSS_UNIT;
                    if (cu > tl_max_unit_cons[*sidp]) tl_max_unit_cons[*sidp] = cu;
                }
            }
        }
    }
    std::vector<int> sync_ids;
    sync_ids.reserve(256);
    for (int i = 0; i < N; ++i) {
        if (tl_unit_of[i] < 0) continue;
        const ggml_tensor * nd = gf->nodes[i];
        if (!nd || nd->view_src || (tl_flags[i] & F_CARRY)) continue;
        if (tl_flags[i] & F_CROSS_UNIT) {
            tl_flags[i] |= F_SYNC;
            sync_ids.push_back(i);
        }
    }

    // Mark graph output roots once (hoisted out of per-device loop).
    for (int gi = 0; gi < N; ++gi) {
        const ggml_tensor * gnd = gf->nodes[gi];
        if (!gnd || !(gnd->flags & GGML_TENSOR_FLAG_OUTPUT)) continue;
        const ggml_tensor * root = gnd;
        while (root && root->view_src) root = root->view_src;
        if (const int * ridp = node_idx.find_ptr(root)) {
            tl_flags[*ridp] |= F_OUTPUT_ROOT;
        }
    }

    // ---- generic cross-device transfers (docs/PER_DEVICE_ARENA.md 3/SS8.3) ----
    g_relays.clear();
    st().relays_by_layer.clear();
    st().relays_index_dirty = true;
    g_relay_views.clear();
    if (g_relay_ctx) { ggml_free(g_relay_ctx); g_relay_ctx = nullptr; }
    {
        ggml_init_params ip = { 2u * 1024u * 1024u, nullptr, /*no_alloc=*/true };
        g_relay_ctx = ggml_init(ip);
    }
    struct shell_key_t { const ggml_tensor * p; uint8_t dev_id; int stage; bool persistent; };
    std::vector<shell_key_t> shell_keys;
    std::vector<ggml_tensor*> shell_dsts;
    std::vector<int>          shell_layers;
    std::vector<size_t>       shell_relay_idx;
    flat_ptr_map_t<uint8_t>   extra_dev;
    auto is_persistent_input_leaf = [&](const ggml_tensor * r) -> bool {
        return r && r->op == GGML_OP_NONE && r->view_src == nullptr &&
               (r->flags & GGML_TENSOR_FLAG_INPUT) && !(r->flags & GGML_TENSOR_FLAG_OUTPUT) &&
               !node_idx.find_ptr(r);
    };
    auto shell_for = [&](const ggml_tensor * p, uint8_t dev_id, int stage,
                         int layer, bool & is_new) -> ggml_tensor * {
        const bool persist = is_persistent_input_leaf(p);
        for (size_t i = 0; i < shell_keys.size(); ++i) {
            if (shell_keys[i].p == p && shell_keys[i].dev_id == dev_id &&
                shell_keys[i].persistent == persist) {
                if (persist) {
                    // Graph-invariant read-only input: reuse one persistent xfer slot across all layers.
                    // If an earlier consumer in the same first layer had TAIL stage and this one needs
                    // LAYER_FRONT, hoist the single relay to LAYER_FRONT so it runs before both.
                    if (shell_layers[i] == layer && shell_keys[i].stage == ROUTE_B_XFER_TAIL &&
                        stage == ROUTE_B_XFER_LAYER_FRONT) {
                        shell_keys[i].stage = stage;
                        if (shell_relay_idx[i] < g_relays.size()) {
                            g_relays[shell_relay_idx[i]].stage = stage;
                        }
                    }
                    is_new = false;
                    return shell_dsts[i];
                }
                if (shell_keys[i].stage == stage && shell_layers[i] == layer) {
                    is_new = false;
                    return shell_dsts[i];
                }
            }
        }
        ggml_tensor * dst = g_relay_ctx
            ? ggml_new_tensor_4d(g_relay_ctx, p->type, p->ne[0], p->ne[1], p->ne[2], p->ne[3])
            : nullptr;
        if (!dst) {
            is_new = false;
            return nullptr;
        }
        is_new = true;
        shell_keys.push_back({ p, dev_id, stage, persist });
        shell_dsts.push_back(dst);
        shell_layers.push_back(layer);
        shell_relay_idx.push_back(g_relays.size());
        extra_dev.set(dst, dev_id);
        return dst;
    };
    for (auto & kv : g_layer_nodes) {
        const int L = kv.first;
        for (ggml_tensor * c : kv.second) {
            if (!c || chain_is_alias_op(c)) continue;
            const int * cidp = node_idx.find_ptr(c);
            const int cid = cidp ? *cidp : -1;
            if (cid >= 0 && (tl_flags[cid] & F_CLOSURE)) continue;
            const uint8_t cdev_id = (cid >= 0 && tl_dev_of[cid] != kDevUnset) ? tl_dev_of[cid] : 0;
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                ggml_tensor * p = c->src[s];
                if (!p) continue;
                if (c->op == GGML_OP_MUL_MAT_ID && s == 0) continue;
                ggml_tensor * root = p;
                int64_t view_off = 0;
                while (root && root->view_src) {
                    view_off += root->view_offs;
                    root = root->view_src;
                }
                if (!root) continue;
                uint8_t pdev_id = 0;
                if (const int * ridp = node_idx.find_ptr(root)) {
                    if (tl_dev_of[*ridp] != kDevUnset) pdev_id = tl_dev_of[*ridp];
                } else if (const uint8_t * ed = extra_dev.find_ptr(root)) {
                    pdev_id = *ed;
                } else if (root->buffer && root->buffer->buft) {
                    ggml_backend_dev_t d = ggml_backend_buft_get_device(root->buffer->buft);
                    if (d) pdev_id = dev_id_of(d);
                }
                if (pdev_id == cdev_id) continue;
                const int stage = (cid >= 0) ? (int) tl_stage_of[cid] : ROUTE_B_XFER_LAYER_FRONT;
                bool is_new = false;
                ggml_tensor * dst = shell_for(root, cdev_id, stage, L, is_new);
                if (!dst) continue;
                if (is_new) {
                    g_relays.push_back({ root, dst, L, stage });
                    st().relays_index_dirty = true;
                }
                if (p == root) {
                    c->src[s] = dst;
                } else {
                    ggml_tensor * v = g_relay_ctx ? ggml_dup_tensor(g_relay_ctx, p) : nullptr;
                    if (!v) continue;
                    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
                        v->nb[d] = p->nb[d];
                    }
                    v->op = p->op;
                    std::memcpy(v->op_params, p->op_params, sizeof(v->op_params));
                    v->view_src = dst;
                    v->view_offs = view_off;
                    extra_dev.set(v, cdev_id);
                    g_relay_views.push_back(v);
                    c->src[s] = v;
                }
            }
        }
    }

    // ---- per-device plans (docs/PER_DEVICE_ARENA.md 3) --------------------
    std::vector<uint8_t> dev_present(dev_names.size(), 0);
    for (int i = 0; i < N; ++i) {
        if (tl_dev_of[i] != kDevUnset) dev_present[tl_dev_of[i]] = 1;
    }
    extra_dev.for_each([&](const ggml_tensor *, uint8_t did) {
        if (did < dev_present.size()) dev_present[did] = 1;
    });

    std::map<std::string, region_plan_t> plans;
    for (size_t di = 0; di < dev_names.size(); ++di) {
        if (dev_present[di]) plans[dev_names[di]];
    }
    for (auto & pkv : plans) {
        auto git = g_plans.find(pkv.first);
        if (git != g_plans.end()) {
            pkv.second.buf      = git->second.buf;
            pkv.second.cap      = git->second.cap;
            pkv.second.buf_gen  = git->second.buf_gen;
            pkv.second.owns_buf = git->second.owns_buf;
            git->second.buf = nullptr;
            git->second.cap = 0;
        }
    }
    for (auto & gkv : g_plans) {
        if (gkv.second.buf) {
            if (gkv.second.owns_buf) ggml_backend_buffer_free(gkv.second.buf);
            gkv.second.buf = nullptr;
            gkv.second.cap = 0;
        }
    }

    // Hoist relay_dst_to_src outside per-device loop.
    flat_ptr_map_t<const ggml_tensor*> relay_dst_to_src;
    if (!g_relays.empty()) {
        relay_dst_to_src.reset(g_relays.size());
        for (const route_b_relay_t & r : g_relays) {
            if (r.dst && r.src) relay_dst_to_src.set(r.dst, r.src);
        }
    }

    // Hoist epoch-stamped etime / last_etime flat arrays (zero per-unit hash allocations).
    static thread_local std::vector<int> tl_etime_val, tl_etime_ep;
    static thread_local std::vector<int> tl_last_val,  tl_last_ep;
    static thread_local int tl_u_epoch = 0;
    if ((int) tl_etime_val.size() < N) {
        tl_etime_val.assign(N, 0);
        tl_etime_ep.assign(N, 0);
        tl_last_val.assign(N, 0);
        tl_last_ep.assign(N, 0);
    }
#ifdef STREAM_MOE_TENSOR_DUMP
    const char * cp_env = std::getenv("STREAM_MOE_TMP_COMPACT_PACK");
    const bool use_compact_pack = !(cp_env && cp_env[0] == '0');
#else
    const bool use_compact_pack = true;
#endif
#ifdef STREAM_MOE_TENSOR_DUMP
    const bool compact_debug = std::getenv("STREAM_MOE_TMP_COMPACT_DEBUG") != nullptr;
#endif
    std::vector<ggml_tensor*> cns;
    std::vector<int> cstart, cend, unit_node_ids;
    std::vector<int64_t> pack_offs;

    for (auto & pkv : plans) {
        const std::string & D = pkv.first;
        const uint8_t D_id = intern_dev_name(D.c_str());
        region_plan_t & plan = pkv.second;
        plan.dev = D;

        ggml_backend_buffer_type_t plan_buft = nullptr;
        if (D.empty()) {
            plan_buft = ggml_backend_get_default_buffer_type(our_backend);
        } else if (ggml_backend_dev_t d = ggml_backend_dev_by_name(D.c_str())) {
            plan_buft = ggml_backend_dev_buffer_type(d);
        }
        const size_t align = std::max<size_t>(128u, plan_buft ? ggml_backend_buft_get_alignment(plan_buft) : 128u);
        auto align_up = [align](size_t sz) -> size_t {
            return (sz + align - 1u) & ~(align - 1u);
        };
        auto alloc_sz = [&](const ggml_tensor * t) -> size_t {
            if (!t) return 0;
            const size_t raw = plan_buft ? ggml_backend_buft_get_alloc_size(plan_buft, t) : ggml_nbytes(t);
            return align_up(raw);
        };

        // --- carry1: cross-1 boundary tensors produced on D
        {
            std::map<int, size_t> layer_bytes;
            size_t c1_cnt = 0;
            for (int sid : c1_ids) {
                if (tl_dev_of[sid] == D_id) {
                    layer_bytes[tl_nlayer[sid]] += alloc_sz(gf->nodes[sid]);
                    ++c1_cnt;
                }
            }
            size_t buf = 0;
            for (auto & kv : layer_bytes) buf = std::max(buf, kv.second);
            buf = align_up(buf);
            plan.carry1_size = 2 * buf;
            plan.carry1_off.reset(c1_cnt);
            std::map<int, size_t> cur;
            for (int sid : c1_ids) {
                if (tl_dev_of[sid] != D_id) continue;
                const int L = tl_nlayer[sid];
                size_t & off = cur[L];
                off = align_up(off);
                plan.carry1_off.set(gf->nodes[sid], (L % 2 ? buf : 0) + off);
                off += alloc_sz(gf->nodes[sid]);
            }
        }

        // --- carryN: retained
        {
            std::vector<ggml_tensor*> cn;
            for (int sid : cN_ids) if (tl_dev_of[sid] == D_id) cn.push_back(gf->nodes[sid]);
            if (!cn.empty()) {
                std::vector<int> s(cn.size()), e(cn.size());
                for (size_t i = 0; i < cn.size(); ++i) { s[i] = (int) i; e[i] = (int) cn.size(); }
                std::vector<int64_t> o;
                plan.carryN_size = align_up(pack_interval(cn, s, e, o, align, plan_buft));
                plan.carryN_off.reset(cn.size());
                for (size_t i = 0; i < cn.size(); ++i) plan.carryN_off.set(cn[i], (size_t) o[i]);
            }
        }

        // --- cross_device: carry tensor produced on D, read by another device
        for (int sid : carry_ids) {
            if (tl_dev_of[sid] != D_id) continue;
            if (tl_cons_dev[sid] != kDevUnset && tl_cons_dev[sid] != D_id) {
                plan.cross_device.push_back(gf->nodes[sid]);
            }
        }

        // --- sync: same-layer tensors crossing a unit boundary.
        // Interval-pack by unit lifetime [producer_unit, max_consumer_unit] so
        // multi-stage layers (e.g. MoVA attn_v + ffn) never alias live tensors
        // from earlier stages with outputs of intermediate stages.
        {
            std::vector<ggml_tensor*> snodes;
            std::vector<int> sstart, send;
            for (int sid : sync_ids) {
                if (tl_dev_of[sid] != D_id) continue;
                const int u = tl_unit_of[sid];
                if (u < 0 || u >= (int) units.size()) continue;
                const int u_end = std::max(u, tl_max_unit_cons[sid]);
                snodes.push_back(gf->nodes[sid]);
                sstart.push_back(u);
                send.push_back(u_end);
            }
            if (!snodes.empty()) {
                std::vector<int64_t> soffs;
                plan.sync_size = align_up(pack_interval(snodes, sstart, send, soffs, align, plan_buft));
                plan.sync_off.reset(snodes.size());
                for (size_t i = 0; i < snodes.size(); ++i) {
                    plan.sync_off.set(snodes[i], static_cast<size_t>(soffs[i]));
                }
            } else {
                plan.sync_size = 0;
                plan.sync_off.reset(0);
            }
        }

        // Pre-size scratch_off once for this device.
        plan.scratch_off.reset(static_cast<size_t>(N));

        // --- scratch: one window per submission unit, reused across units.
        for (const unit_t & unit : units) {
            const moe_layer_exec_t * ex = (unit.closure_id >= 0) ? moe_chain_closure_exec(unit.closure_id) : nullptr;
            if (++tl_u_epoch == 0) {
                std::fill(tl_etime_ep.begin(), tl_etime_ep.end(), 0);
                std::fill(tl_last_ep.begin(), tl_last_ep.end(), 0);
                tl_u_epoch = 1;
            }
            const int ep = tl_u_epoch;

            const size_t n_un = unit.nodes.size();
            unit_node_ids.resize(n_un);
            int T = 0;
            for (size_t ui = 0; ui < n_un; ++ui) {
                ggml_tensor * nd = unit.nodes[ui];
                const int * idp = nd ? node_idx.find_ptr(nd) : nullptr;
                const int id = idp ? *idp : -1;
                unit_node_ids[ui] = id;
                if (id >= 0 && tl_etime_ep[id] != ep) {
                    tl_etime_ep[id] = ep;
                    tl_etime_val[id] = T++;
                }
            }

            auto record_last_use = [&](const ggml_tensor * node, int end_t) {
                if (!node) return;
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    const ggml_tensor * src = node->src[s];
                    if (!src) continue;
                    while (src && src->view_src) src = src->view_src;
                    if (!relay_dst_to_src.empty() && src) {
                        if (const ggml_tensor * const * orig = relay_dst_to_src.find_ptr(src)) {
                            src = *orig;
                            while (src && src->view_src) src = src->view_src;
                        }
                    }
                    if (!src) continue;
                    if (const int * sidp = node_idx.find_ptr(src)) {
                        const int sid = *sidp;
                        if (tl_last_ep[sid] != ep || tl_last_val[sid] < end_t) {
                            tl_last_ep[sid] = ep;
                            tl_last_val[sid] = end_t;
                        }
                    }
                }
            };

            for (size_t ui = 0; ui < n_un; ++ui) {
                const int id = unit_node_ids[ui];
                if (id >= 0 && tl_etime_ep[id] == ep) {
                    record_last_use(unit.nodes[ui], tl_etime_val[id]);
                }
            }

            // Extend input lifetimes across fusible op chains.
            {
                auto op_at = [&](size_t idx) -> enum ggml_op {
                    return (idx < n_un && unit.nodes[idx]) ? unit.nodes[idx]->op : GGML_OP_NONE;
                };
                for (size_t ui = 0; ui < n_un; ++ui) {
                    const ggml_tensor * n0 = unit.nodes[ui];
                    if (!n0) continue;
                    size_t fuse_end = ui;
                    switch (n0->op) {
                        case GGML_OP_SSM_CONV:
                            if (op_at(ui + 1) == GGML_OP_UNARY) fuse_end = ui + 1;
                            else if (op_at(ui + 1) == GGML_OP_ADD && op_at(ui + 2) == GGML_OP_UNARY) fuse_end = ui + 2;
                            break;
                        case GGML_OP_RMS_NORM:
                            if (op_at(ui + 1) == GGML_OP_MUL) {
                                fuse_end = ui + 1;
                                if (op_at(ui + 2) == GGML_OP_ADD) fuse_end = ui + 2;
                                else if (op_at(ui + 2) == GGML_OP_ROPE) {
                                    fuse_end = ui + 2;
                                    if (op_at(ui + 3) == GGML_OP_VIEW && op_at(ui + 4) == GGML_OP_SET_ROWS) fuse_end = ui + 4;
                                }
                            } else if (op_at(ui + 1) == GGML_OP_SCALE) {
                                fuse_end = ui + 1;
                            }
                            break;
                        case GGML_OP_NORM:
                            if (op_at(ui + 1) == GGML_OP_MUL) {
                                fuse_end = (op_at(ui + 2) == GGML_OP_ADD) ? ui + 2 : ui + 1;
                            }
                            break;
                        case GGML_OP_UNARY:
                            if (op_at(ui + 1) == GGML_OP_MUL || op_at(ui + 1) == GGML_OP_SQR) {
                                fuse_end = ui + 1;
                            } else if (op_at(ui + 1) == GGML_OP_SCALE && op_at(ui + 2) == GGML_OP_DSV4_HC_POST) {
                                fuse_end = ui + 2;
                            } else if (op_at(ui + 1) == GGML_OP_RESHAPE || op_at(ui + 1) == GGML_OP_SQRT) {
                                for (size_t k = ui + 2; k < std::min(n_un, ui + 14); ++k) {
                                    if (op_at(k) == GGML_OP_GET_ROWS) {
                                        fuse_end = k;
                                        if (op_at(k + 1) == GGML_OP_RESHAPE && op_at(k + 2) == GGML_OP_SUM_ROWS &&
                                            op_at(k + 4) == GGML_OP_DIV && op_at(k + 5) == GGML_OP_RESHAPE) {
                                            fuse_end = (op_at(k + 6) == GGML_OP_SCALE) ? k + 6 : k + 5;
                                        } else if (op_at(k + 1) == GGML_OP_SCALE) {
                                            fuse_end = k + 1;
                                        }
                                        break;
                                    }
                                }
                            }
                            break;
                        case GGML_OP_SOFT_MAX:
                            if (op_at(ui + 1) == GGML_OP_RESHAPE) {
                                for (size_t k = ui + 2; k < std::min(n_un, ui + 14); ++k) {
                                    if (op_at(k) == GGML_OP_GET_ROWS) {
                                        fuse_end = k;
                                        if (op_at(k + 1) == GGML_OP_RESHAPE && op_at(k + 2) == GGML_OP_SUM_ROWS &&
                                            op_at(k + 4) == GGML_OP_DIV && op_at(k + 5) == GGML_OP_RESHAPE) {
                                            fuse_end = (op_at(k + 6) == GGML_OP_SCALE) ? k + 6 : k + 5;
                                        } else if (op_at(k + 1) == GGML_OP_SCALE) {
                                            fuse_end = k + 1;
                                        }
                                        break;
                                    }
                                }
                            }
                            break;
                        case GGML_OP_SCALE:
                            if (op_at(ui + 1) == GGML_OP_UNARY && op_at(ui + 2) == GGML_OP_SCALE) {
                                fuse_end = (op_at(ui + 3) == GGML_OP_DSV4_HC_POST) ? ui + 3 : ui + 2;
                            }
                            break;
                        case GGML_OP_ROPE:
                            if (op_at(ui + 1) == GGML_OP_VIEW && op_at(ui + 2) == GGML_OP_SET_ROWS) {
                                fuse_end = ui + 2;
                            }
                            break;
                        case GGML_OP_MUL_MAT:
                        case GGML_OP_MUL_MAT_ID:
                            if (op_at(ui + 1) == n0->op && op_at(ui + 2) == GGML_OP_GLU) {
                                fuse_end = ui + 2;
                            }
                            break;
                        default:
                            break;
                    }
                    if (fuse_end > ui) {
                        const int fid = unit_node_ids[fuse_end];
                        if (fid >= 0 && tl_etime_ep[fid] == ep) {
                            const int end_t = tl_etime_val[fid];
                            for (size_t k = ui; k < fuse_end; ++k) {
                                record_last_use(unit.nodes[k], end_t);
                            }
                        }
                    }
                }
            }

            cns.clear();
            cstart.clear();
            cend.clear();
            for (size_t ui = 0; ui < n_un; ++ui) {
                ggml_tensor * nd = unit.nodes[ui];
                const int id = unit_node_ids[ui];
                if (id < 0 || nd->view_src || (tl_flags[id] & (F_CARRY | F_SYNC))) continue;
                if (tl_dev_of[id] != D_id) continue;
                if (tl_etime_ep[id] != ep) continue;
                const int st_t = tl_etime_val[id];
                cns.push_back(nd);
                cstart.push_back(st_t);
                if (tl_flags[id] & F_OUTPUT_ROOT) {
                    cend.push_back(T);
                } else if (tl_last_ep[id] == ep) {
                    cend.push_back(std::max(tl_last_val[id], st_t));
                } else {
                    cend.push_back(T);
                }
            }
            if (cns.empty()) continue;

            size_t lb;
            if (use_compact_pack) {
                lb = align_up(pack_interval(cns, cstart, cend, pack_offs, align, plan_buft));
            } else {
                size_t off = 0;
                pack_offs.resize(cns.size());
                for (size_t k = 0; k < cns.size(); ++k) { off = align_up(off); pack_offs[k] = (int64_t) off; off += alloc_sz(cns[k]); }
                lb = align_up(off);
            }
            plan.scratch_size = std::max(plan.scratch_size, lb);
            for (size_t k = 0; k < cns.size(); ++k) plan.scratch_off.set(cns[k], (size_t) pack_offs[k]);
            if (ex && !ex->compute.empty() && D_id == closure_dev_id) {
                moe_layer_exec_t * mut = const_cast<moe_layer_exec_t*>(ex);
                for (size_t i = 0; i < ex->compute.size(); ++i) {
                    if (const size_t * oit = plan.scratch_off.find_ptr(ex->compute[i])) {
                        mut->out_off[i] = (int64_t) *oit;
                    }
                }
                mut->result_bytes = lb;
                mut->layout_ok = true;
            }
#ifdef STREAM_MOE_TENSOR_DUMP
            if (compact_debug && unit.layer == 0) {
                for (size_t k = 0; k < cns.size(); ++k)
                    fprintf(stderr, "[cpack] b%d L0 %-24s start=%d end=%d off=%lld sz=%zu ptr=%p\n",
                            g_build_id, cns[k]->name ? cns[k]->name : "?", cstart[k], cend[k], (long long) pack_offs[k], ggml_nbytes(cns[k]), (const void *) cns[k]);
            }
#endif
        }

        // --- xfer: consumer-side copies of cross-device producers
        // Layout: [slot 0: per-layer TAIL] [slot 1: per-layer FRONT/CLOSURE] [slot 2: graph-persistent read-only inputs]
        {
            std::map<int, size_t> slot_layer_bytes[2];
            size_t persist_bytes = 0;
            size_t xfer_cnt = 0;
            for (size_t i = 0; i < shell_keys.size(); ++i) {
                if (shell_keys[i].dev_id != D_id) continue;
                if (shell_keys[i].persistent) {
                    persist_bytes = align_up(persist_bytes) + alloc_sz(shell_dsts[i]);
                } else {
                    const int slot = (shell_keys[i].stage == ROUTE_B_XFER_TAIL) ? 0 : 1;
                    slot_layer_bytes[slot][shell_layers[i]] += alloc_sz(shell_dsts[i]);
                }
                ++xfer_cnt;
            }
            size_t stride[2] = { 0, 0 };
            for (int s = 0; s < 2; ++s) {
                size_t m = 0;
                for (auto & kv : slot_layer_bytes[s]) m = std::max(m, kv.second);
                stride[s] = align_up(m);
            }
            const size_t persist_base = stride[0] + stride[1];
            plan.xfer_size = persist_base + align_up(persist_bytes);
            plan.xfer_off.reset(xfer_cnt);
            std::map<int, size_t> cur[2];
            size_t cur_persist = 0;
            for (size_t i = 0; i < shell_keys.size(); ++i) {
                if (shell_keys[i].dev_id != D_id) continue;
                if (shell_keys[i].persistent) {
                    cur_persist = align_up(cur_persist);
                    plan.xfer_off.set(shell_dsts[i], persist_base + cur_persist);
                    cur_persist += alloc_sz(shell_dsts[i]);
                } else {
                    const int slot = (shell_keys[i].stage == ROUTE_B_XFER_TAIL) ? 0 : 1;
                    size_t & off = cur[slot][shell_layers[i]];
                    off = align_up(off);
                    plan.xfer_off.set(shell_dsts[i], (slot ? stride[0] : 0) + off);
                    off += alloc_sz(shell_dsts[i]);
                }
            }
        }

        // --- device buffer: resident small arena (n_tok <= resident_ub) or multi-subpool prefill tail borrow
        plan.off_carryN  = plan.carry1_size;
        plan.off_sync    = plan.carry1_size + plan.carryN_size;
        plan.off_scratch = plan.off_sync + plan.sync_size;
        plan.off_xfer    = plan.off_scratch + plan.scratch_size;
        plan.need        = plan.off_xfer + plan.xfer_size + 4096;
        plan.plan_n_tok  = n_tok;
        plan.uses_borrow = false;
        plan.borrow_gen  = 0;
        for (size_t r = 0; r < REG_COUNT; ++r) plan.regions[r] = region_slice_t{};

        plan.moe_exec_size = 0;
        plan.moe_bump_size = 0;
        if (!D.empty()) {
            plan.owns_buf = false;
            const int64_t res_ub = prefill_borrow_resident_ub();
            const int64_t max_ub = prefill_borrow_max_ub();
            const uint32_t max_pct = prefill_borrow_max_pct();
            expert_scheduler * bsched = stream_moe_backend_scheduler_for_key(g_active_model_key);
            const bool want_borrow = prefill_borrow_enabled() && bsched != nullptr &&
                                     max_pct > 0 && n_tok > res_ub &&
                                     (max_ub == 0 || n_tok <= max_ub);

            if (want_borrow && !g_closures.empty()) {
                bool is_expert_dev = false;
                auto ed_it = g_model_expert_pool_devs.find(g_active_model_key);
                if (ed_it != g_model_expert_pool_devs.end()) {
                    for (const auto & ed : ed_it->second) {
                        if (ed == D) { is_expert_dev = true; break; }
                    }
                }
                if (is_expert_dev) {
                    auto align128 = [](size_t x) { return (x + 127u) & ~size_t(127u); };
                    size_t max_moe_base = 0;
                    size_t max_moe_bump = 0;
                    for (const auto & ex : g_closures) {
                        size_t d_in = 0, d_out = 0, n_k = 0, n_t = 0;
                        for (const ggml_tensor * cn : ex.compute) {
                            if (!cn || cn->op != GGML_OP_MUL_MAT_ID) continue;
                            if (d_in == 0 && cn->src[1]) d_in = static_cast<size_t>(cn->src[1]->ne[0]);
                            if (n_k == 0 && cn->src[2]) {
                                n_k = static_cast<size_t>(cn->src[2]->ne[0]);
                                n_t = static_cast<size_t>(cn->src[2]->ne[1]);
                            }
                            d_out = static_cast<size_t>(cn->ne[0]);
                        }
                        if (!ex.compute.empty() && ex.compute.back()) {
                            d_out = std::max(d_out, static_cast<size_t>(ex.compute.back()->ne[0]));
                        }
                        if (d_in == 0 || d_out == 0 || n_k == 0 || n_t == 0) continue;
                        const size_t base = ex.layout_ok ? align128(ex.result_bytes) : 0;
                        const size_t acc_reserve = align128(d_out * n_t * sizeof(float));
                        const size_t cells = n_k * n_t;
                        size_t bump = 0;
                        if (n_k > 1) {
                            bump += align128(cells * d_out * sizeof(float))
                                  + align128(d_out * n_t * sizeof(float))
                                  + align128(d_out * n_t * sizeof(float));
                        }
                        bump += align128(d_out * n_t * sizeof(float))
                              + align128(d_in  * n_t * sizeof(float))
                              + 4u * align128(cells * sizeof(float));
                        if (base > 0) max_moe_base = std::max(max_moe_base, align_up(base));
                        max_moe_bump = std::max(max_moe_bump, align_up(acc_reserve + bump));
                    }
                    plan.moe_exec_size = max_moe_base;
                    plan.moe_bump_size = max_moe_bump;
                }
            }

            const size_t reg_sizes[REG_COUNT] = {
                plan.carry1_size, plan.carryN_size, plan.sync_size, plan.scratch_size, plan.xfer_size,
                plan.moe_exec_size, plan.moe_bump_size
            };

            bool borrowed_ok = false;
            if (want_borrow) {
                auto & ab = g_active_borrows[D];
                size_t req_sum = 0;
                for (size_t r = 0; r < REG_COUNT; ++r) req_sum += reg_sizes[r];
                // Fast-path reuse across consecutive prefill ubatches (including Main + self-MTP Draft
                // sharing the same scheduler sequentially) whenever existing grants cover all regions.
                // Avoid mid-prefill sync/shrink/evict; the full borrow is released on decode entry.
                bool can_reuse = ab.active && ab.sched == bsched && req_sum > 0;
                if (can_reuse) {
                    for (size_t r = 0; r < REG_COUNT; ++r) {
                        if (reg_sizes[r] > ab.grants[r].size) { can_reuse = false; break; }
                    }
                }
                if (can_reuse) {
                    borrowed_ok = true;
                } else {
                    if (ab.active) {
                        if (ggml_backend_t be = route_b_device_backend(D.c_str())) {
                            ggml_backend_synchronize(be);
                        }
                    }
                    // Take monotonic element-wise union with existing grants on the same scheduler
                    // (with modest growth headroom on expanding regions) so Main and Draft MTP do not
                    // ping-pong by shrinking each other's regions on every prefill ubatch.
                    size_t req_union[REG_COUNT];
                    bool use_union = (ab.active && ab.sched == bsched);
                    for (size_t r = 0; r < REG_COUNT; ++r) {
                        size_t sz = reg_sizes[r];
                        if (use_union) {
                            if (ab.grants[r].size > 0 && sz > ab.grants[r].size) {
                                const size_t pad = std::max<size_t>(sz >> 3, size_t(32u) << 20);
                                sz = align_up(sz + pad);
                            }
                            if (ab.grants[r].size > sz) sz = ab.grants[r].size;
                        }
                        req_union[r] = sz;
                    }
                    expert_scheduler::borrowed_region_grant_t grants[REG_COUNT]{};
                    expert_scheduler::borrow_summary_t summary{};
                    const uint32_t next_ub = static_cast<uint32_t>(std::max<int64_t>(1, n_tok));
                    bool got_borrow = bsched->borrow_device_regions(D.c_str(), req_union, max_pct, next_ub, grants, &summary);
                    if (!got_borrow && use_union) {
                        got_borrow = bsched->borrow_device_regions(D.c_str(), reg_sizes, max_pct, next_ub, grants, &summary);
                    }
                    if (got_borrow) {
                        ab.active      = true;
                        ab.sched       = bsched;
                        ab.total_bytes = summary.total_bytes;
                        for (size_t r = 0; r < REG_COUNT; ++r) ab.grants[r] = grants[r];
                        ++ab.gen;
                        borrowed_ok = true;
                        if (summary.total_bytes > ab.logged_hwm_bytes ||
                            summary.d2d_compacted > 0 || summary.d2h_demoted > 0 || summary.direct_dropped > 0) {
                            if (summary.total_bytes > ab.logged_hwm_bytes) {
                                ab.logged_hwm_bytes = summary.total_bytes;
                            }
                            const double mib = 1024.0 * 1024.0;
                            const double pct = summary.total_pool_slots
                                ? (100.0 * summary.borrowed_slots / summary.total_pool_slots) : 0.0;
                            const bool is_new_hwm = (summary.total_bytes >= ab.logged_hwm_bytes);
                            fprintf(stderr,
                                    "[stream_moe] prefill borrow on %s (n_tok=%lld): %.1f MiB across %u subpool(s) "
                                    "(%u/%u slots, %.1f%%, d2d=%u d2h=%u drop=%u)\n",
                                    D.c_str(), (long long) n_tok, summary.total_bytes / mib,
                                    summary.subpools_used, summary.borrowed_slots,
                                    summary.total_pool_slots, pct,
                                    summary.d2d_compacted, summary.d2h_demoted, summary.direct_dropped);
                            if (is_new_hwm) {
                                log_borrow_detail(grants, summary);
                            }
                        }
                    } else {
                        release_device_borrow(D, bsched);
                        if (!ab.logged_fallback) {
                            ab.logged_fallback = true;
                            const double mib = 1024.0 * 1024.0;
                            fprintf(stderr,
                                    "[stream_moe] prefill borrow declined on %s (n_tok=%lld, need=%.1f MiB, cap=%u%%); "
                                    "falling back to shared arena\n",
                                    D.c_str(), (long long) n_tok, plan.need / mib, max_pct);
                        }
                    }
                }
                if (borrowed_ok) {
                    auto & ab = g_active_borrows[D];
                    plan.uses_borrow = true;
                    plan.borrow_gen  = ab.gen;
                    plan.buf         = nullptr;
                    plan.cap         = ab.total_bytes;
                    plan.buf_gen     = ab.gen;
                    for (size_t r = 0; r < REG_COUNT; ++r) {
                        if (ab.grants[r].dev_buf && ab.grants[r].size > 0) {
                            // Use ggml_backend_buffer_get_base(buf) + base_off rather than grant.base_ptr:
                            // on host-mapped Vulkan (ReBAR) subpools, sp.base is the CPU host-map pointer,
                            // whereas ggml-vulkan computes tensor offsets relative to vk_ptr_base.
                            ggml_backend_buffer_t rbuf = static_cast<ggml_backend_buffer_t>(ab.grants[r].dev_buf);
                            char * rbase = static_cast<char *>(ggml_backend_buffer_get_base(rbuf));
                            plan.regions[r].buf      = rbuf;
                            plan.regions[r].base     = rbase ? (rbase + ab.grants[r].base_off) : nullptr;
                            plan.regions[r].base_off = ab.grants[r].base_off;
                            plan.regions[r].size     = ab.grants[r].size;
                            if (!plan.buf) plan.buf = plan.regions[r].buf;
                        }
                    }
                }
            } else {
                // Returning to small/decode ubatch (n_tok <= resident_ub): immediately return
                // borrowed expert slots owned by this scheduler (ignore unrelated models).
                if (bsched != nullptr) {
                    release_device_borrow(D, bsched);
                }
            }

            if (!borrowed_ok) {
                // Share one grow-only device scratch buffer across all contexts
                // (e.g. Main + Draft MTP) on the same physical device.
                auto & sb = g_shared_dev_bufs[D];
                if (plan.need > sb.cap) {
                    if (sb.buf) ggml_backend_buffer_free(sb.buf);
                    sb.buf = plan_buft ? ggml_backend_buft_alloc_buffer(plan_buft, plan.need) : nullptr;
                    sb.cap = sb.buf ? plan.need : 0;
                    ++sb.gen;
                }
                plan.buf     = sb.buf;
                plan.cap     = sb.cap;
                plan.buf_gen = sb.gen;
                if (!plan.buf && plan.need > 0) {
                    const char * dname = D.c_str();
                    const char * bname = plan_buft ? ggml_backend_buft_name(plan_buft) : "null";
                    const double mib = 1024.0 * 1024.0;
                    fprintf(stderr,
                            "[stream_moe] ERROR: shared arena allocation failed on %s (buft=%s, n_tok=%lld): "
                            "need=%.1f MiB (carry1=%.1f, carryN=%.1f, sync=%.1f, scratch=%.1f, xfer=%.1f MiB)\n",
                            dname, bname, (long long) n_tok,
                            plan.need / mib, plan.carry1_size / mib, plan.carryN_size / mib,
                            plan.sync_size / mib, plan.scratch_size / mib, plan.xfer_size / mib);
                    GGML_ABORT("RouteB: arena allocation failed on %s (need=%.1f MiB); "
                               "reduce -ub, -c, or expert pool size to fit device memory",
                               dname, plan.need / mib);
                }
                if (plan.buf) {
                    char * sbase = static_cast<char *>(ggml_backend_buffer_get_base(plan.buf));
                    const size_t offs[REG_COUNT] = { 0, plan.off_carryN, plan.off_sync, plan.off_scratch, plan.off_xfer, 0, 0 };
                    for (size_t r = 0; r < REG_MOE_EXEC; ++r) {
                        plan.regions[r].buf      = plan.buf;
                        plan.regions[r].base     = sbase + offs[r];
                        plan.regions[r].base_off = offs[r];
                        plan.regions[r].size     = reg_sizes[r];
                    }
                    plan.regions[REG_MOE_EXEC] = region_slice_t{};
                    plan.regions[REG_MOE_BUMP] = region_slice_t{};
                }
            }
        } else if (plan.need > plan.cap) {
            plan.owns_buf = true;
            if (plan.buf) ggml_backend_buffer_free(plan.buf);
            plan.buf = plan_buft ? ggml_backend_buft_alloc_buffer(plan_buft, plan.need) : nullptr;
            plan.cap = plan.buf ? plan.need : 0;
            if (!plan.buf && plan.need > 0) {
                const char * dname = D.empty() ? "CPU(host)" : D.c_str();
                const char * bname = plan_buft ? ggml_backend_buft_name(plan_buft) : "null";
                const double mib = 1024.0 * 1024.0;
                fprintf(stderr,
                        "[stream_moe] ERROR: arena allocation failed on %s (buft=%s, n_tok=%lld): "
                        "need=%.1f MiB (carry1=%.1f, carryN=%.1f, sync=%.1f, scratch=%.1f, xfer=%.1f MiB)\n",
                        dname, bname, (long long) n_tok,
                        plan.need / mib, plan.carry1_size / mib, plan.carryN_size / mib,
                        plan.sync_size / mib, plan.scratch_size / mib, plan.xfer_size / mib);
                GGML_ABORT("RouteB: arena allocation failed on %s (need=%.1f MiB); "
                           "reduce -ub, -c, or expert pool size to fit device memory",
                           dname, plan.need / mib);
            }
        }
    }

    // Ensure host plan regions[] are populated too.
    for (auto & pkv : plans) {
        if (!pkv.first.empty()) continue;
        region_plan_t & plan = pkv.second;
        if (!plan.buf) continue;
        char * hbase = static_cast<char *>(ggml_backend_buffer_get_base(plan.buf));
        const size_t offs[REG_COUNT]  = { 0, plan.off_carryN, plan.off_sync, plan.off_scratch, plan.off_xfer, 0, 0 };
        const size_t sizes[REG_COUNT] = { plan.carry1_size, plan.carryN_size, plan.sync_size, plan.scratch_size, plan.xfer_size, 0, 0 };
        for (size_t r = 0; r < REG_MOE_EXEC; ++r) {
            plan.regions[r].buf      = plan.buf;
            plan.regions[r].base     = hbase + offs[r];
            plan.regions[r].base_off = offs[r];
            plan.regions[r].size     = sizes[r];
        }
        plan.regions[REG_MOE_EXEC] = region_slice_t{};
        plan.regions[REG_MOE_BUMP] = region_slice_t{};
    }

    // Build fast dev_id -> plan* table for O(1) binding & audit.
    std::vector<region_plan_t*> plan_by_dev(dev_names.size(), nullptr);
    for (auto & pkv : plans) {
        const uint8_t did = intern_dev_name(pkv.first.c_str());
        if (did < plan_by_dev.size()) plan_by_dev[did] = &pkv.second;
    }

    // Assign every captured node to its device's buffer/region (supports multi-subpool partitioned regions).
    for (auto & kv : g_layer_nodes) {
        for (auto * nd : kv.second) {
            if (nd->view_src) continue;   // view/in-place: data follows view_src
            const int * idp = node_idx.find_ptr(nd);
            const uint8_t did = (idp && tl_dev_of[*idp] != kDevUnset) ? tl_dev_of[*idp] : 0;
            region_plan_t * planp = (did < plan_by_dev.size()) ? plan_by_dev[did] : nullptr;
            if (!planp || !planp->buf) continue;
            region_plan_t & plan = *planp;
            if (const size_t * c1i = plan.carry1_off.find_ptr(nd)) {
                if (plan.regions[REG_CARRY1].buf) {
                    nd->buffer = plan.regions[REG_CARRY1].buf;
                    nd->data   = plan.regions[REG_CARRY1].base + *c1i;
                    continue;
                }
            }
            if (const size_t * cNi = plan.carryN_off.find_ptr(nd)) {
                if (plan.regions[REG_CARRYN].buf) {
                    nd->buffer = plan.regions[REG_CARRYN].buf;
                    nd->data   = plan.regions[REG_CARRYN].base + *cNi;
                    continue;
                }
            }
            if (const size_t * si = plan.sync_off.find_ptr(nd)) {
                if (plan.regions[REG_SYNC].buf) {
                    nd->buffer = plan.regions[REG_SYNC].buf;
                    nd->data   = plan.regions[REG_SYNC].base + *si;
                    continue;
                }
            }
            if (const size_t * mit = plan.scratch_off.find_ptr(nd)) {
                if (plan.regions[REG_SCRATCH].buf) {
                    nd->buffer = plan.regions[REG_SCRATCH].buf;
                    nd->data   = plan.regions[REG_SCRATCH].base + *mit;
                    continue;
                }
            }
        }
    }
    // Transfer copies are shells (not captured nodes): bind them to the consumer device's xfer slot.
    for (const route_b_relay_t & r : g_relays) {
        const uint8_t * didp = extra_dev.find_ptr(r.dst);
        const uint8_t did = didp ? *didp : 0;
        region_plan_t * planp = (did < plan_by_dev.size()) ? plan_by_dev[did] : nullptr;
        if (!planp || !planp->regions[REG_XFER].buf) continue;
        region_plan_t & plan = *planp;
        r.dst->buffer = plan.regions[REG_XFER].buf;
        if (const size_t * xi = plan.xfer_off.find_ptr(r.dst)) {
            r.dst->data = plan.regions[REG_XFER].base + *xi;
        }
    }
    for (ggml_tensor * v : g_relay_views) {
        if (!v || !v->view_src) continue;
        v->buffer = v->view_src->buffer;
        if (v->view_src->data || v->view_src->buffer) {
            v->data = static_cast<char*>(v->view_src->data) + v->view_offs;
        }
    }

    // ---- strict cross-device audit (docs/PER_DEVICE_ARENA.md SS8.3) ----------
    {
        struct prob_t { const ggml_tensor * node; std::string msg; };
        std::vector<prob_t> problems;
        auto tensor_dev_id = [&](const ggml_tensor * t, uint8_t & out_id) -> bool {
            if (const int * idp = node_idx.find_ptr(t)) {
                if (tl_dev_of[*idp] != kDevUnset) { out_id = tl_dev_of[*idp]; return true; }
            }
            if (const uint8_t * ed = extra_dev.find_ptr(t)) { out_id = *ed; return true; }
            return false;
        };
        for (auto & kv : g_layer_nodes) {
            for (const ggml_tensor * nd : kv.second) {
                if (!nd || chain_is_alias_op(nd)) continue;
                const int * idp = node_idx.find_ptr(nd);
                if (idp && (tl_flags[*idp] & F_CLOSURE)) continue;
                const uint8_t node_did = (idp && tl_dev_of[*idp] != kDevUnset) ? tl_dev_of[*idp] : 0;
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    const ggml_tensor * src = nd->src[s];
                    if (!src) continue;
                    if (nd->op == GGML_OP_MUL_MAT_ID && s == 0) continue;
                    const ggml_tensor * sroot = src;
                    while (sroot->view_src) sroot = sroot->view_src;
                    uint8_t sdid = 0;
                    if (!tensor_dev_id(sroot, sdid) && sroot->buffer && sroot->buffer->buft) {
                        ggml_backend_dev_t d = ggml_backend_buft_get_device(sroot->buffer->buft);
                        if (d) sdid = dev_id_of(d);
                    }
                    if (sdid != node_did) {
                        const std::string & sdev = dev_names[sdid];
                        const std::string & node_dev = dev_names[node_did];
                        char m[256];
                        std::snprintf(m, sizeof(m), "src[%d] '%s' on %s != node dev %s", s,
                                      src->name ? src->name : "?", sdev.empty() ? "CPU(host)" : sdev.c_str(),
                                      node_dev.empty() ? "CPU(host)" : node_dev.c_str());
                        problems.push_back({ nd, m });
                    }
                }
            }
        }
        if (!problems.empty()) {
            std::fprintf(stderr, "[route_b_audit] %zu cross-device operand(s) with no transfer:\n", problems.size());
            for (const auto & p : problems)
                std::fprintf(stderr, "  node '%s' op=%s: %s\n",
                             p.node->name ? p.node->name : "?", ggml_op_name(p.node->op), p.msg.c_str());
            std::fprintf(stderr, "[route_b_audit] ---- full graph (%d nodes) ----\n", N);
            for (int i = 0; i < N; ++i) {
                const ggml_tensor * nd = gf->nodes[i];
                const char * dstr = "-";
                if (tl_dev_of[i] != kDevUnset) {
                    dstr = dev_names[tl_dev_of[i]].empty() ? "CPU(host)" : dev_names[tl_dev_of[i]].c_str();
                }
                std::fprintf(stderr, "  [%4d] %-34s %-14s dev=%s\n", i,
                             nd->name ? nd->name : "?", ggml_op_name(nd->op), dstr);
            }
            std::fflush(stderr);
#ifdef STREAM_MOE_TENSOR_DUMP
            if (std::getenv("STREAM_MOE_TMP_AUDIT_CONTINUE")) {
                std::fprintf(stderr, "[route_b_audit] (continuing: STREAM_MOE_TMP_AUDIT_CONTINUE)\n");
            } else
#endif
            {
                std::exit(1);
            }
        }
    }

    g_plans = std::move(plans);   // expose to moe_chain_fullalloc_buffer / route_b_in_arena
    // Expose node -> dev_id to executor (zero std::string copies per node).
    g_node_dev.reset((size_t) N + extra_dev.size());
    for (int i = 0; i < N; ++i) {
        if (tl_dev_of[i] != kDevUnset) g_node_dev.set(gf->nodes[i], tl_dev_of[i]);
    }
    extra_dev.for_each([&](const ggml_tensor * t, uint8_t did) {
        g_node_dev.set(t, did);
    });

#ifdef STREAM_MOE_TENSOR_DUMP
    if (std::getenv("STREAM_MOE_TMP_DUMP_PLAN")) {
        fprintf(stderr, "==== per-device plan (%zu device(s), %zu unit(s)) ====\n", g_plans.size(), units.size());
        for (auto & kv : g_plans) {
            const region_plan_t & p = kv.second;
            fprintf(stderr, "  dev=%-12s nodes=%-5zu carry1=%-9zu carryN=%-9zu sync=%-9zu scratch=%-9zu cross_dev=%-4zu cap=%zu\n",
                    kv.first.empty() ? "CPU(host)" : kv.first.c_str(),
                    p.carry1_off.size() + p.carryN_off.size() + p.sync_off.size() + p.scratch_off.size(),
                    p.carry1_size, p.carryN_size, p.sync_size, p.scratch_size, p.cross_device.size(), p.cap);
            fprintf(stderr, "  dev=%-12s off: carryN=%zu sync=%zu scratch=%zu xfer=%zu need=%zu\n",
                    kv.first.empty() ? "CPU(host)" : kv.first.c_str(),
                    p.off_carryN, p.off_sync, p.off_scratch, p.off_xfer, p.need);
            p.sync_off.for_each([&](const ggml_tensor * t, size_t off) {
                fprintf(stderr, "    sync[%zu] %-28s L%-3d sz=%zu\n", off,
                        t->name ? t->name : "(anon)",
                        route_b_official_layer(t), ggml_nbytes(t));
            });
        }
        fprintf(stderr, "  ---- relays (%zu total, showing >= 1 MiB) ----\n", g_relays.size());
        for (const auto & r : g_relays) {
            const size_t nb = r.src ? ggml_nbytes(r.src) : 0;
            if (nb < (1u << 20)) continue;
            const uint8_t * didp = extra_dev.find_ptr(r.dst);
            const char * ddev = (didp && *didp < dev_names.size() && !dev_names[*didp].empty())
                ? dev_names[*didp].c_str() : "CPU(host)";
            fprintf(stderr, "    relay -> %-9s L%-3d stg=%d sz=%-10zu (%.1f MiB) src=%-28s op=%s\n",
                    ddev, r.layer, r.stage, nb, (double) nb / (1024.0 * 1024.0),
                    (r.src && r.src->name) ? r.src->name : "(anon)",
                    r.src ? ggml_op_name(r.src->op) : "?");
        }
    }
#endif
    // second pass: nodes whose output aliases another tensor (view/in-place)
    for (auto & kv : g_layer_nodes) {
        for (auto * nd : kv.second) {
            if (!nd->view_src) continue;
            const ggml_tensor * t = nd;
            int64_t off = 0;
            while (t && t->view_src) {
                off += t->view_offs;
                t = t->view_src;
            }
            if (t && t->data) nd->data = static_cast<char*>(t->data) + off;
            if (t && t->buffer) nd->buffer = t->buffer;
        }
    }
    // Pin relay producers and prefill-export retained tensors so backend fusion
    // never elides their materialized outputs as internal subgraph intermediates.
    {
        constexpr int32_t kPinnedUseCount = 1 << 20;
        for (const route_b_relay_t & r : g_relays) {
            if (r.src) st().use_count.set(r.src, kPinnedUseCount);
        }
#if defined(STREAM_MOE_ROUTE_B) && defined(STREAM_MOE_TENSOR_DUMP)
        for (const ggml_tensor * t : g_export_retained) {
            if (t) st().use_count.set(t, kPinnedUseCount);
        }
#endif
    }
    // Host plan drives the debug/report paths and the CPU executor.
    region_plan_t & hostp = g_plans[""];
    g_arena = hostp.buf;
    g_arena_cap = hostp.cap;
    g_arena_closure_off  = hostp.carry1_size + hostp.carryN_size;
    g_arena_closure_size = hostp.scratch_size;
    if (!g_arena) return;
    char * base = static_cast<char*>(ggml_backend_buffer_get_base(g_arena));
#ifdef STREAM_MOE_TENSOR_DUMP
    if (std::getenv("STREAM_MOE_TMP_DENSE_DEBUG")) {
        for (auto & kv : g_layer_nodes)
            for (auto * nd : kv.second) {
                if (nd->view_src) continue;
                if (!hostp.carry1_off.contains(nd) && !hostp.carryN_off.contains(nd) && !hostp.scratch_off.contains(nd)) {
                    const uint8_t * didp = g_node_dev.find_ptr(nd);
                    const char * ds = (didp && *didp < dev_names.size()) ? dev_names[*didp].c_str() : "";
                    fprintf(stderr, "[route_b_cap] UNASSIGNED '%s' op=%s dev=%s\n",
                            nd->name ? nd->name : "?", ggml_op_name(nd->op), ds);
                }
                if (nd->buffer != g_arena || !nd->data) continue;
                const char * p = (const char*) nd->data;
                if (p < base || p + ggml_nbytes(nd) > base + hostp.cap)
                    fprintf(stderr, "[route_b_cap] OOB '%s' off=%zu sz=%zu need=%zu\n",
                            nd->name ? nd->name : "?", (size_t)(p - base), ggml_nbytes(nd), hostp.cap);
            }
    }
#endif
#ifdef STREAM_MOE_TENSOR_DUMP
    if (std::getenv("STREAM_MOE_TMP_DUMP_PLAN")) {
        fprintf(stderr, "==== arena plan (host): carry1=%zu carryN=%zu scratch=%zu total=%zu ====\n",
                hostp.carry1_size, hostp.carryN_size, hostp.scratch_size, g_arena_cap);
        fprintf(stderr, "---- cross-1 (carry1) %zu nodes ----\n", hostp.carry1_off.size());
        hostp.carry1_off.for_each([](const ggml_tensor * t, size_t off) {
            fprintf(stderr, "  %-30s L%-3d off=%zu sz=%zu\n", t->name ? t->name : "(anon)",
                    route_b_official_layer(t), off, ggml_nbytes(t));
        });
        fprintf(stderr, "---- cross-N (carryN) %zu nodes ----\n", hostp.carryN_off.size());
        hostp.carryN_off.for_each([](const ggml_tensor * t, size_t off) {
            fprintf(stderr, "  %-30s L%-3d off=%zu sz=%zu\n", t->name ? t->name : "(anon)",
                    route_b_official_layer(t), off, ggml_nbytes(t));
        });
        fprintf(stderr, "---- compute graph (%d nodes) ----\n", N);
        for (int i = 0; i < N; ++i) {
            const ggml_tensor * nd = gf->nodes[i];
            const char * region = "-"; size_t off = 0;
            if (const size_t * a = hostp.carry1_off.find_ptr(nd)) { region = "carry1"; off = *a; }
            else if (const size_t * b = hostp.carryN_off.find_ptr(nd)) { region = "carryN"; off = hostp.carry1_size + *b; }
            else if (const size_t * m = hostp.scratch_off.find_ptr(nd)) { region = "scratch"; off = hostp.carry1_size + hostp.carryN_size + *m; }
            const char * dstr = "?";
            if (tl_dev_of[i] != kDevUnset) {
                dstr = dev_names[tl_dev_of[i]].empty() ? "CPU(host)" : dev_names[tl_dev_of[i]].c_str();
            }
            fprintf(stderr, "  [%4d] %-30s %-14s L%-3d %-8s off=%-8zu dev=%s\n", i,
                    nd->name ? nd->name : "(anon)", ggml_op_name(nd->op),
                    route_b_official_layer(nd), region, off, dstr);
        }
        fprintf(stderr, "---- MoE plan ----\n");
        for (const auto & ex : g_closures) {
            fprintf(stderr, "  C%d(L%d,sched=%d): %zu nodes result_bytes=%zu layout_ok=%d\n",
                    ex.closure_id, ex.layer, ex.sched_layer, ex.compute.size(), ex.result_bytes, (int) ex.layout_ok);
            for (size_t i = 0; i < ex.compute.size(); ++i)
                fprintf(stderr, "    c[%zu] %-26s %-12s out_off=%lld\n", i,
                        ex.compute[i]->name ? ex.compute[i]->name : "(anon)",
                        ggml_op_name(ex.compute[i]->op),
                        (long long) (i < ex.out_off.size() ? ex.out_off[i] : -1));
        }
        fflush(stderr);
    }
#endif
#ifdef STREAM_MOE_TENSOR_DUMP
    if (std::getenv("STREAM_MOE_TMP_DENSE_DEBUG"))
        fprintf(stderr, "[route_b_verify] arena: n_tok=%lld carry1=%zu carryN=%zu scratch=%zu need=%zu cap=%zu bytes (carry=%zu nodes)\n",
                (long long) n_tok, hostp.carry1_size, hostp.carryN_size, hostp.scratch_size,
                hostp.need, g_arena_cap, carry_ids.size());
#endif
}
}

void moe_chain_set_full_alloc(size_t layer_sum_bytes) {
    if (layer_sum_bytes > g_fullalloc_cap) {
        aligned_free_ptr(g_fullalloc_buf);
        g_fullalloc_buf = aligned_alloc_ptr(layer_sum_bytes, 64);
        g_fullalloc_cap = g_fullalloc_buf ? layer_sum_bytes : 0;
    }
}

void * moe_chain_fullalloc_buffer(size_t need_bytes) {
    // Called only on the CPU path of the bucket engine (a device round binds its
    // twins to the device arena directly in bind_fresh). A CPU round must land in
    // HOST memory, so use the dedicated host full-alloc block - never a per-device
    // plan buffer (which may be a device buffer under mixed RAM+device pools). It
    // is sized by moe_chain_set_full_alloc(ex->result_bytes), which layout_arena
    // leaves at the (final, per-device) closure layout, so the twins' out_off fits.
    if (need_bytes > g_fullalloc_cap) {
        size_t new_cap = (g_fullalloc_cap == 0) ? need_bytes : std::max(need_bytes, g_fullalloc_cap * 2);
        aligned_free_ptr(g_fullalloc_buf);
        g_fullalloc_buf = aligned_alloc_ptr(new_cap, 128);
        g_fullalloc_cap = g_fullalloc_buf ? new_cap : 0;
        if (!g_fullalloc_buf) {
            fprintf(stderr, "[route_b_cap] ERROR: full-alloc alloc failed need=%zu\n", need_bytes);
            return nullptr;
        }
    }
    return g_fullalloc_buf;
}

void route_b_activate_state(const void * model_key, const void * ctx_key) {
    g_active_model_key = model_key;
    g_active_chain_key = ctx_key ? ctx_key : model_key;
}
const void * route_b_active_key() { return g_active_model_key; }
void route_b_release_chain_state(const void * ctx_key) {
    if (!ctx_key) return;
    moe_exec_invalidate_chain_cache(ctx_key);
    auto it = g_chain_states.find(ctx_key);
    if (it != g_chain_states.end() && it->second) {
        auto & s = *it->second;
        if (s.relay_ctx) { ggml_free(s.relay_ctx); s.relay_ctx = nullptr; }
        for (auto & kv : s.plans) {
            if (kv.second.buf) {
                if (kv.second.owns_buf) ggml_backend_buffer_free(kv.second.buf);
                kv.second.buf = nullptr;
            }
        }
        s.arena = nullptr;
        if (s.fullalloc_buf) {
            aligned_free_ptr(s.fullalloc_buf);
            s.fullalloc_buf = nullptr;
        }
        g_chain_states.erase(it);
        if (g_chain_states.empty()) {
            std::vector<std::string> bdevs;
            for (const auto & bkv : g_active_borrows) {
                if (bkv.second.active) bdevs.push_back(bkv.first);
            }
            for (const auto & bd : bdevs) release_device_borrow(bd);
            g_active_borrows.clear();
            for (auto & skv : g_shared_dev_bufs) {
                if (skv.second.buf) {
                    ggml_backend_buffer_free(skv.second.buf);
                    skv.second.buf = nullptr;
                    skv.second.cap = 0;
                }
            }
            g_shared_dev_bufs.clear();
        }
    }
    if (g_active_chain_key == ctx_key) {
        g_active_chain_key = g_active_model_key;
    }
}

void route_b_begin_graph() {
    g_official_layer.clear();
    g_node_physical.clear();
    chain_csr_scratch().verify_fresh = false;
}

void route_b_on_node(const ggml_tensor * node, int il, ggml_backend_dev_t physical) {
    if (!node) return;
    g_official_layer.set(node, il);
    if (physical && std::strcmp(ggml_backend_dev_name(physical), "STREAMMOE") != 0) {
        g_node_physical.set(node, physical);
    }
}

int route_b_official_layer(const ggml_tensor * node) {
    const int * p = g_official_layer.find_ptr(node);
    return p ? *p : -1;
}

ggml_backend_dev_t route_b_op_physical(const ggml_tensor * node) {
    const ggml_backend_dev_t * p = g_node_physical.find_ptr(node);
    return p ? *p : nullptr;
}

// Expert pool devices, in creation order (empty = host/RAM). Recorded by
// route_b_setup. The MoE closure runs where the experts live, so these place it
// (docs/PER_DEVICE_ARENA.md 3): a single non-host device -> the closure goes
// there; none or several -> the host plan.

void route_b_add_expert_pool_device(const char * dev) {
    g_expert_pool_devs.push_back(dev ? dev : "");
}

const char * route_b_closure_device() {
    const std::string * one = nullptr;
    for (const std::string & d : g_expert_pool_devs) {
        if (d.empty()) continue;
        if (one && *one != d) return "";   // pools span devices -> host plan
        one = &d;
    }
    return one ? one->c_str() : "";
}

void route_b_add_device_backend(const char * dev, ggml_backend_t be) {
    if (!dev || !*dev || !be) return;
    g_dev_backends[dev] = be;
    stream_moe_backend_attach_device_backend(be);
}

ggml_backend_t route_b_device_backend(const char * dev) {
    if (!dev || !*dev) return nullptr;
    auto it = g_dev_backends.find(dev);
    return it == g_dev_backends.end() ? nullptr : it->second;
}

const char * route_b_node_device(const ggml_tensor * node) {
    if (!node) return nullptr;
    const uint8_t * did = g_node_dev.find_ptr(node);
    if (!did || *did >= st().dev_names.size()) return nullptr;
    return st().dev_names[*did].c_str();
}

const std::vector<route_b_relay_t> & route_b_relays() { return g_relays; }

const std::vector<const route_b_relay_t *> & route_b_relays_for_layer(int32_t layer) {
    static const std::vector<const route_b_relay_t *> k_empty;
    auto & state = st();
    if (state.relays_index_dirty) {
        state.relays_by_layer.clear();
        for (const auto & r : state.relays) {
            state.relays_by_layer[r.layer].push_back(&r);
        }
        state.relays_index_dirty = false;
    }
    auto it = state.relays_by_layer.find(layer);
    return it == state.relays_by_layer.end() ? k_empty : it->second;
}

bool route_b_in_arena(const void * p) {
    if (!p) return false;
    const char * q = static_cast<const char*>(p);
    for (auto & kv : g_plans) {
        const region_plan_t & plan = kv.second;
        if (!plan.buf) continue;
        const char * base = static_cast<const char*>(ggml_backend_buffer_get_base(plan.buf));
        if (q >= base && q < base + plan.cap) return true;
    }
    return false;
}

int route_b_build_id() { return g_build_id; }
const void * route_b_active_chain_key() { return g_active_chain_key; }

int32_t route_b_global_use_count(const ggml_tensor * t) {
    if (!t) return -1;
    const int32_t * p = st().use_count.find_ptr(t);
    return p ? *p : -1;
}

#if defined(STREAM_MOE_ROUTE_B) && defined(STREAM_MOE_TENSOR_DUMP)
void route_b_set_export_retained(const std::vector<const ggml_tensor*> & ts) {
    g_export_retained.clear();
    for (const ggml_tensor * t : ts) {
        // A view aliases its root's slot; retain the root (that is what would be
        // reused). layout_arena's view pass then gives the view the right data.
        while (t && t->view_src) t = t->view_src;
        if (t) g_export_retained.push_back(t);
    }
}
#endif

static void route_b_ensure_plan_bindings() {
    bool any_rebound = false;
    for (auto & kv : g_plans) {
        const std::string & D = kv.first;
        region_plan_t & plan = kv.second;
        if (D.empty() || plan.owns_buf) continue;
        if (plan.uses_borrow) {
            auto & ab = g_active_borrows[D];
            if (ab.active && plan.borrow_gen == ab.gen) continue;
            // Cached borrowed plan replayed after a decode released the borrow: re-acquire now.
            expert_scheduler * bsched = stream_moe_backend_scheduler_for_key(g_active_model_key);
            const size_t reg_sizes[REG_COUNT] = {
                plan.carry1_size, plan.carryN_size, plan.sync_size, plan.scratch_size, plan.xfer_size,
                plan.moe_exec_size, plan.moe_bump_size
            };
            expert_scheduler::borrowed_region_grant_t grants[REG_COUNT]{};
            expert_scheduler::borrow_summary_t summary{};
            const uint32_t next_ub = static_cast<uint32_t>(std::max<int64_t>(1, plan.plan_n_tok));
            if (bsched && bsched->borrow_device_regions(D.c_str(), reg_sizes, prefill_borrow_max_pct(), next_ub, grants, &summary)) {
                ab.active      = true;
                ab.sched       = bsched;
                ab.total_bytes = summary.total_bytes;
                for (size_t r = 0; r < REG_COUNT; ++r) ab.grants[r] = grants[r];
                ++ab.gen;
                plan.borrow_gen = ab.gen;
                plan.buf_gen    = ab.gen;
                plan.cap        = ab.total_bytes;
                plan.buf        = nullptr;
                for (size_t r = 0; r < REG_COUNT; ++r) {
                    if (ab.grants[r].dev_buf && ab.grants[r].size > 0) {
                        // Use ggml_backend_buffer_get_base(buf) + base_off (see borrow binding above).
                        ggml_backend_buffer_t rbuf = static_cast<ggml_backend_buffer_t>(ab.grants[r].dev_buf);
                        char * rbase = static_cast<char *>(ggml_backend_buffer_get_base(rbuf));
                        plan.regions[r].buf      = rbuf;
                        plan.regions[r].base     = rbase ? (rbase + ab.grants[r].base_off) : nullptr;
                        plan.regions[r].base_off = ab.grants[r].base_off;
                        plan.regions[r].size     = ab.grants[r].size;
                        if (!plan.buf) plan.buf = plan.regions[r].buf;
                    } else {
                        plan.regions[r] = region_slice_t{};
                    }
                }
                if (summary.total_bytes > ab.logged_hwm_bytes ||
                    summary.d2d_compacted > 0 || summary.d2h_demoted > 0 || summary.direct_dropped > 0) {
                    if (summary.total_bytes > ab.logged_hwm_bytes) {
                        ab.logged_hwm_bytes = summary.total_bytes;
                    }
                    const double mib = 1024.0 * 1024.0;
                    const double pct = summary.total_pool_slots
                        ? (100.0 * summary.borrowed_slots / summary.total_pool_slots) : 0.0;
                    fprintf(stderr,
                            "[stream_moe] prefill borrow on %s (n_tok=%lld, reacquire): %.1f MiB across %u subpool(s) "
                            "(%u/%u slots, %.1f%%, d2d=%u d2h=%u drop=%u)\n",
                            D.c_str(), (long long) plan.plan_n_tok, summary.total_bytes / mib,
                            summary.subpools_used, summary.borrowed_slots,
                            summary.total_pool_slots, pct,
                            summary.d2d_compacted, summary.d2h_demoted, summary.direct_dropped);
                }
                any_rebound = true;
            }
            continue;
        }
        // Resident plan executing: release any active prefill borrow owned by this scheduler.
        if (expert_scheduler * bsched = stream_moe_backend_scheduler_for_key(g_active_model_key)) {
            release_device_borrow(D, bsched);
        }
        auto sit = g_shared_dev_bufs.find(D);
        if (sit == g_shared_dev_bufs.end() || !sit->second.buf) continue;
        const shared_dev_buf_t & sb = sit->second;
        if (plan.buf == sb.buf && plan.buf_gen == sb.gen) continue;
        plan.buf     = sb.buf;
        plan.cap     = sb.cap;
        plan.buf_gen = sb.gen;
        char * sbase = static_cast<char *>(ggml_backend_buffer_get_base(plan.buf));
        const size_t offs[REG_COUNT]  = { 0, plan.off_carryN, plan.off_sync, plan.off_scratch, plan.off_xfer, 0, 0 };
        const size_t sizes[REG_COUNT] = { plan.carry1_size, plan.carryN_size, plan.sync_size, plan.scratch_size, plan.xfer_size, 0, 0 };
        for (size_t r = 0; r < REG_MOE_EXEC; ++r) {
            plan.regions[r].buf      = plan.buf;
            plan.regions[r].base     = sbase + offs[r];
            plan.regions[r].base_off = offs[r];
            plan.regions[r].size     = sizes[r];
        }
        plan.regions[REG_MOE_EXEC] = region_slice_t{};
        plan.regions[REG_MOE_BUMP] = region_slice_t{};
        any_rebound  = true;
    }
    if (!any_rebound) return;

    // Rebind captured nodes, views, and relay shells to their current region slices.
    for (auto & kv : g_layer_nodes) {
        for (ggml_tensor * nd : kv.second) {
            if (!nd) continue;
            if (nd->view_src) {
                if (nd->view_src->buffer) {
                    nd->buffer = nd->view_src->buffer;
                    nd->data   = static_cast<char *>(nd->view_src->data) + nd->view_offs;
                }
                continue;
            }
            const uint8_t * didp = g_node_dev.find_ptr(nd);
            if (!didp || *didp == 0 || *didp >= st().dev_names.size()) continue;
            auto pit = g_plans.find(st().dev_names[*didp]);
            if (pit == g_plans.end() || !pit->second.buf) continue;
            region_plan_t & plan = pit->second;
            if (const size_t * c1i = plan.carry1_off.find_ptr(nd)) {
                if (plan.regions[REG_CARRY1].buf) {
                    nd->buffer = plan.regions[REG_CARRY1].buf;
                    nd->data   = plan.regions[REG_CARRY1].base + *c1i;
                    continue;
                }
            }
            if (const size_t * cNi = plan.carryN_off.find_ptr(nd)) {
                if (plan.regions[REG_CARRYN].buf) {
                    nd->buffer = plan.regions[REG_CARRYN].buf;
                    nd->data   = plan.regions[REG_CARRYN].base + *cNi;
                    continue;
                }
            }
            if (const size_t * si = plan.sync_off.find_ptr(nd)) {
                if (plan.regions[REG_SYNC].buf) {
                    nd->buffer = plan.regions[REG_SYNC].buf;
                    nd->data   = plan.regions[REG_SYNC].base + *si;
                    continue;
                }
            }
            if (const size_t * mit = plan.scratch_off.find_ptr(nd)) {
                if (plan.regions[REG_SCRATCH].buf) {
                    nd->buffer = plan.regions[REG_SCRATCH].buf;
                    nd->data   = plan.regions[REG_SCRATCH].base + *mit;
                    continue;
                }
            }
        }
    }
    for (const route_b_relay_t & r : g_relays) {
        const uint8_t * didp = g_node_dev.find_ptr(r.dst);
        if (!didp || *didp == 0 || *didp >= st().dev_names.size()) continue;
        auto pit = g_plans.find(st().dev_names[*didp]);
        if (pit == g_plans.end() || !pit->second.regions[REG_XFER].buf) continue;
        region_plan_t & plan = pit->second;
        r.dst->buffer = plan.regions[REG_XFER].buf;
        if (const size_t * xi = plan.xfer_off.find_ptr(r.dst)) {
            r.dst->data = plan.regions[REG_XFER].base + *xi;
        }
    }
    for (ggml_tensor * v : g_relay_views) {
        if (!v || !v->view_src) continue;
        v->buffer = v->view_src->buffer;
        if (v->view_src->data || v->view_src->buffer) {
            v->data = static_cast<char *>(v->view_src->data) + v->view_offs;
        }
    }
}

bool route_b_device_scratch_window(const char * dev_name,
                                   ggml_backend_buffer_t * out_buf,
                                   size_t * out_off_scratch,
                                   size_t * out_scratch_size) {
    if (!dev_name || !*dev_name) return false;
    auto pit = g_plans.find(dev_name);
    if (pit == g_plans.end() || !pit->second.regions[REG_SCRATCH].buf) return false;
    const region_plan_t & plan = pit->second;
    if (out_buf)          *out_buf          = plan.regions[REG_SCRATCH].buf;
    if (out_off_scratch)  *out_off_scratch  = plan.regions[REG_SCRATCH].base_off;
    if (out_scratch_size) *out_scratch_size = plan.scratch_size;
    return true;
}

bool route_b_device_moe_arena_window(const char * dev_name,
                                     ggml_backend_buffer_t * out_buf,
                                     size_t * out_off,
                                     size_t * out_size) {
    if (!dev_name || !*dev_name) return false;
    auto pit = g_plans.find(dev_name);
    if (pit == g_plans.end() || !pit->second.regions[REG_MOE_EXEC].buf ||
        pit->second.regions[REG_MOE_EXEC].size == 0) {
        return false;
    }
    const region_slice_t & reg = pit->second.regions[REG_MOE_EXEC];
    if (out_buf)  *out_buf  = reg.buf;
    if (out_off)  *out_off  = reg.base_off;
    if (out_size) *out_size = reg.size;
    return true;
}

bool route_b_device_moe_bump_window(const char * dev_name,
                                    ggml_backend_buffer_t * out_buf,
                                    size_t * out_off,
                                    size_t * out_size) {
    if (!dev_name || !*dev_name) return false;
    auto pit = g_plans.find(dev_name);
    if (pit == g_plans.end() || !pit->second.regions[REG_MOE_BUMP].buf ||
        pit->second.regions[REG_MOE_BUMP].size == 0) {
        return false;
    }
    const region_slice_t & reg = pit->second.regions[REG_MOE_BUMP];
    if (out_buf)  *out_buf  = reg.buf;
    if (out_off)  *out_off  = reg.base_off;
    if (out_size) *out_size = reg.size;
    return true;
}

void route_b_prepare_compute() {
    route_b_ensure_plan_bindings();
}

void route_b_begin_ubatch() {
    route_b_ensure_plan_bindings();
#ifdef STREAM_MOE_TENSOR_DUMP
    ++g_dump_ubatch;
#endif
}

void route_b_dump_node_bin(int layer, const char * name, const char * op,
                           int type, int64_t ne0, int64_t ne1, const void * data, size_t nb) {
#ifndef STREAM_MOE_TENSOR_DUMP
    (void)layer; (void)name; (void)op; (void)type; (void)ne0; (void)ne1; (void)data; (void)nb;
    return;
#else
    const char * dir = std::getenv("STREAM_MOE_TMP_BIN_DIR");
    if (!dir || !*dir || !name || !data || nb == 0) return;
    std::string nm = name;
    for (char & c : nm) if (c == '/' || c == '\\' || c == ':' || c == ' ' || c == '*') c = '_';
    char sub[64];
    std::snprintf(sub, sizeof(sub), "ub%d", g_dump_ubatch);
    std::string udir = std::string(dir) + "/" + sub;
#ifdef _WIN32
    _mkdir(udir.c_str());
#else
    mkdir(udir.c_str(), 0755);
#endif
    std::string base = udir + "/" + nm;
    FILE * f = std::fopen((base + ".bin").c_str(), "wb");
    if (f) { std::fwrite(data, 1, nb, f); std::fclose(f); }
    FILE * m = std::fopen((base + ".meta").c_str(), "w");
    if (m) {
        std::fprintf(m, "layer=%d name=%s op=%s type=%d ne0=%lld ne1=%lld nb=%zu\n",
                     layer, name, op ? op : "?", type, (long long) ne0, (long long) ne1, nb);
        std::fclose(m);
    }
#endif
}

namespace {
// Forward declarations (definitions live further down the file).
bool is_routed_mm(const ggml_tensor * n);
int  mm_layer(const ggml_tensor * n);
bool chain_is_view_op(const ggml_tensor * n);
bool chain_is_alias_op(const ggml_tensor * n);
bool is_fused_op(enum ggml_op op);
static void collect_chain(const ggml_cgraph * gf, std::vector<char>& chain,
                   std::vector<int>& closure_of_node, std::vector<int>& closure_sched_layers,
                   int& n_anchors);
static void collect_layer_nodes(const ggml_cgraph * gf,
                         std::map<int, std::vector<ggml_tensor*>> & out);
} // namespace

// Best-fit-decreasing interval packing. nodes[i]'s output is live over the
// integer interval [start[i], end[i]] (end = last reader, or the list size when
// never read). Blocks are placed by size descending, each at the lowest offset
// whose bytes do not collide with an already-placed block whose live interval
// overlaps. Fills out_off[i] and returns the total block size. Used by the MoE
// closure result layout, the compact region and the carry region.
static size_t pack_interval(const std::vector<ggml_tensor*> & nodes,
                            const std::vector<int> & start,
                            const std::vector<int> & end,
                            std::vector<int64_t> & out_off,
                            size_t align,
                            ggml_backend_buffer_type_t buft) {
    const size_t C = nodes.size();
    out_off.assign(C, -1);
    if (C == 0) return 0;
    const size_t a = std::max<size_t>(1u, align);
    struct blk_t { int64_t off; size_t size; int start, end, ni; };
    static thread_local std::vector<size_t> tl_sizes;
    static thread_local std::vector<int>    tl_order;
    static thread_local std::vector<blk_t>  tl_placed;
    tl_sizes.assign(C, 0);
    for (size_t i = 0; i < C; ++i) {
        if (!nodes[i]) continue;
        const size_t raw = buft ? ggml_backend_buft_get_alloc_size(buft, nodes[i]) : ggml_nbytes(nodes[i]);
        tl_sizes[i] = (raw + a - 1u) & ~(a - 1u);
    }
    tl_order.resize(C);
    for (size_t i = 0; i < C; ++i) tl_order[i] = (int) i;
    auto & sizes = tl_sizes;
    auto & order = tl_order;
    std::sort(order.begin(), order.end(), [&](int x, int y) {
        if (sizes[x] != sizes[y]) return sizes[x] > sizes[y];
        return x < y;
    });
    tl_placed.clear();
    if (tl_placed.capacity() < C) tl_placed.reserve(C);
    auto & placed = tl_placed;
    int64_t arena = 0;
    for (const int ni : order) {
        const size_t nb = sizes[ni];
        const int s = start[ni], e = end[ni];
        int64_t off = 0;
        for (;;) {
            int64_t furthest = -1;
            for (const auto & p : placed) {
                if (e < p.start || p.end < s) continue;
                if (off < (int64_t)(p.off + (int64_t) p.size) && (int64_t) p.off < off + (int64_t) nb)
                    furthest = std::max(furthest, p.off + (int64_t) p.size);
            }
            if (furthest < 0) break;
            off = furthest;
        }
        placed.push_back({ off, nb, s, e, ni });
        arena = std::max(arena, off + (int64_t) nb);
    }
    for (const auto & p : placed) out_off[p.ni] = p.off;
    return (size_t) arena;
}

bool moe_chain_assign_backend(ggml_cgraph * gf, ggml_backend_sched_t sched, ggml_backend_t our_backend,
                              const std::vector<ggml_backend_dev_t> & physical_layers, bool probe) {
    if (!gf || !sched || !our_backend) return false;
    stream_moe_backend_bind_graph_context(our_backend, gf);
    // Privatise the WHOLE chain closure (BFS from routed mm anchors, shared
    // with verify): routed mm + named hidden intermediates + output end + the
    // anonymous per-topk convergence adds. View/layout nodes are left to the
    // scheduler (pass4 follows view_src). The same traversal fills the
    // whole-layer burst capture (exec order per layer).
    auto & sc = chain_csr_scratch();
    const int N = gf->n_nodes;
    if (sc.verify_fresh && sc.cached_gf == gf && sc.cached_n == N) {
        sc.verify_fresh = false;
    } else {
        collect_chain(gf, sc.cached_chain, sc.cached_closure, sc.cached_sched_layers, sc.cached_n_anchors);
        sc.verify_fresh = false;
    }
    const auto & chain = sc.cached_chain;
    const auto & closure_of_node = sc.cached_closure;
    const auto & closure_sched_layers = sc.cached_sched_layers;
    const int n_anchors = sc.cached_n_anchors;
    (void) n_anchors;
    const auto & node_idx = sc.node_idx;

    static thread_local std::vector<uint8_t> tl_in_closure;
    tl_in_closure.assign(N, 0);

    g_closures.clear();
    g_layer_exec_single.clear();
    st().node_to_layer_dirty = true;
    const size_t n_closures = closure_sched_layers.size();
    g_closures.resize(n_closures);
    for (size_t cid = 0; cid < n_closures; ++cid) {
        g_closures[cid].closure_id  = static_cast<int32_t>(cid);
        g_closures[cid].sched_layer = static_cast<int32_t>(closure_sched_layers[cid]);
        g_closures[cid].layer       = g_closures[cid].sched_layer;
    }
    for (int i = 0; i < N; ++i) {
        if (!chain[i]) continue;
        ggml_tensor * nd = gf->nodes[i];
        if (chain_is_view_op(nd)) continue;
        const int cid = closure_of_node[i];
        if (cid >= 0 && static_cast<size_t>(cid) < g_closures.size()) {
            g_closures[static_cast<size_t>(cid)].compute.push_back(nd);
            tl_in_closure[i] = 1;
        }
    }

    // ---- input-producer closure -------------------------------------------
    auto is_gating_nm = [](const char * nm) -> bool {
        if (!nm) return false;
        return strstr(nm, "ffn_moe_logits") != nullptr || strstr(nm, "ffn_moe_probs") != nullptr ||
               strstr(nm, "ffn_moe_argsort") != nullptr || strstr(nm, "ffn_moe_topk") != nullptr ||
               strstr(nm, "ffn_moe_group") != nullptr || strstr(nm, "ffn_moe_weights") != nullptr ||
               strstr(nm, "v_moe_logits") != nullptr || strstr(nm, "v_moe_probs") != nullptr ||
               strstr(nm, "v_moe_argsort") != nullptr || strstr(nm, "v_moe_topk") != nullptr ||
               strstr(nm, "v_moe_weights") != nullptr;
    };
    auto has_external_consumer = [&](int start_id) -> bool {
        if (start_id < 0 || start_id >= N) return true;
        std::vector<int> stack;
        stack.push_back(start_id);
        while (!stack.empty()) {
            const int u = stack.back();
            stack.pop_back();
            const int e0 = sc.off[u];
            const int e1 = sc.off[u + 1];
            for (int e = e0; e < e1; ++e) {
                const int v = sc.edges[e];
                if (v < 0 || v >= N) continue;
                const ggml_tensor * nv = gf->nodes[v];
                if (nv && chain_is_view_op(nv)) {
                    stack.push_back(v);
                } else if (!tl_in_closure[v]) {
                    return true;
                }
            }
        }
        return false;
    };
    bool changed = true;
    std::vector<ggml_tensor*> add;
    while (changed) {
        changed = false;
        for (auto & ex : g_closures) {
            add.clear();
            for (const auto * cn : ex.compute) {
                // Never pull pre-MoE activation producers (e.g. Llama 4 weight_before_ffn
                // ffn_moe_weighted -> repeated -> ffn_norm) backwards across MUL_MAT_ID.
                // Post-GLU/down MUL_MAT_ID inputs are already in ex.compute via forward BFS.
                if (!cn || cn->op == GGML_OP_MUL_MAT_ID) continue;
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    const ggml_tensor * t = cn->src[s];
                    if (!t) continue;
                    // Check gating names BEFORE unwrapping views: e.g. SOFTMAX_WEIGHT names
                    // the RESHAPE_3D view "ffn_moe_weights_softmax" over an anonymous SOFT_MAX.
                    bool hit_gating = false;
                    while (t && chain_is_view_op(t)) {
                        if (is_gating_nm(t->name)) { hit_gating = true; break; }
                        t = t->src[0];
                    }
                    if (hit_gating || !t || t->op == GGML_OP_NONE) continue;
                    if (t->op == GGML_OP_MUL_MAT_ID) continue;
                    const char * nm = t->name;
                    const bool anonymous = !nm || !nm[0] ||
                        strncmp(nm, "node_", 5) == 0 || strncmp(nm, "STREAMMOE#", 10) == 0;
                    const bool moe_named = nm &&
                        ((strncmp(nm, "ffn_moe_", 8) == 0) || (strncmp(nm, "v_moe_", 6) == 0)) &&
                        !is_gating_nm(nm);
                    if (!anonymous && !moe_named) continue;
                    const int * tid = node_idx.find_ptr(t);
                    if (tid) {
                        if (tl_in_closure[*tid]) continue;
                        if (has_external_consumer(*tid)) continue;
                        tl_in_closure[*tid] = 1;
                    } else {
                        bool dup = false;
                        for (const auto * x : ex.compute) if (x == t) { dup = true; break; }
                        if (!dup) for (const auto * x : add) if (x == t) { dup = true; break; }
                        if (dup) continue;
                    }
                    add.push_back(const_cast<ggml_tensor*>(t));
                }
            }
            if (add.empty()) continue;
            changed = true;
            for (auto * nd : add) ex.compute.push_back(nd);
            std::stable_sort(ex.compute.begin(), ex.compute.end(),
                             [&](const ggml_tensor * a, const ggml_tensor * b) {
                const int * ia = node_idx.find_ptr(a);
                const int * ib = node_idx.find_ptr(b);
                return ia && ib ? *ia < *ib : (ia != nullptr);
            });
        }
    }

    // Privatise the whole per-layer compute closure (named + anonymous
    // convergence adds + input producers). Their later llama splits are served
    // as no-ops by the burst executor.
    int n = 0;
    size_t tot_bytes = 0;
    for (auto & ex : g_closures) {
        for (auto * nd : ex.compute) {
            ggml_backend_sched_set_tensor_backend(sched, nd, our_backend);
            tot_bytes += ggml_nbytes(nd);
            n++;
        }
    }

    // Whole-layer ownership (docs/ROUTE_B_LAYER_OWNERSHIP.md): capture every
    // compute node of each layer (dense + MoE + anonymous) and assign it to our
    // backend, so the whole graph is ONE split and all activations stay under our
    // control. The executor runs the dense head/tail around the MoE burst, each
    // on the node's placement device (docs/PER_DEVICE_ARENA.md SS8.5) - device
    // dense is captured too (phase 3); cross-device edges move through the
    // stage-tagged xfer mechanism.
    collect_layer_nodes(gf, g_layer_nodes_all);
    // Seed physical placement for in-place ops (e.g. SET_ROWS into DFlash
    // layer_inp_dev / h_nextn_dev) that write into a pre-allocated buffer via
    // view_src without a layer tag, so the backward pass propagates to their inputs.
    {
        ggml_backend_dev_t our_dev = ggml_backend_get_device(our_backend);
        for (int i = 0; i < gf->n_nodes; ++i) {
            const auto * nd = gf->nodes[i];
            if (route_b_op_physical(nd) || !nd->view_src) continue;
            const ggml_tensor * v = nd->view_src;
            while (v && v->view_src) v = v->view_src;
            if (v && v->buffer && v->buffer->buft) {
                ggml_backend_dev_t vdev = ggml_backend_buft_get_device(v->buffer->buft);
                if (!vdev) vdev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                if (vdev && vdev != our_dev) {
                    g_node_physical.set(nd, vdev);
                }
            }
        }
    }
    for (int i = 0; i < N; ++i) {
        const auto * nd = gf->nodes[i];
        if (stream_moe_is_ple_node(nd)) {
            if (auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
                g_node_physical.set(nd, cpu_dev);
            }
        }
    }
    for (int i = N - 1; i >= 0; --i) {
        const auto * nd = gf->nodes[i];
        auto * physical = route_b_op_physical(nd);
        if (!physical) continue;
        for (const auto * src : nd->src) {
            if (src && node_idx.contains(src) && !route_b_op_physical(src)) {
                g_node_physical.set(src, physical);
            }
        }
    }
#ifdef STREAM_MOE_TENSOR_DUMP
    if (std::getenv("STREAM_MOE_TMP_DENSE_DEBUG")) verify_layer_consumers(gf);
#endif
    {
        std::map<int, std::vector<ggml_tensor*>> & all = g_layer_nodes_all;
        static thread_local std::vector<int> tl_all_layer;
        tl_all_layer.assign(N, -1);
        for (auto & kv : all) {
            for (auto * nd : kv.second) {
                if (const int * idp = node_idx.find_ptr(nd)) tl_all_layer[*idp] = kv.first;
            }
        }
        // Resolve each closure's graph logical layer (from monotonic collect_layer_nodes)
        // and its moe_out anchor, then index single-closure layers for O(1) lookup.
        {
            std::unordered_map<int, int> layer_closure_count;
            for (auto & ex : g_closures) {
                int best_l = -1;
                ex.moe_out = nullptr;
                for (auto * cn : ex.compute) {
                    if (!ex.moe_out && route_b_is_moe_exit_node(cn)) ex.moe_out = cn;
                    if (const int * idp = node_idx.find_ptr(cn)) {
                        if (tl_all_layer[*idp] >= 0) best_l = std::max(best_l, tl_all_layer[*idp]);
                    }
                }
                if (best_l >= 0) ex.layer = best_l;
                if (ex.layer >= 0 && !ex.compute.empty()) {
                    layer_closure_count[ex.layer]++;
                }
            }
            g_layer_exec_single.clear();
            for (const auto & ex : g_closures) {
                if (ex.layer >= 0 && !ex.compute.empty() && layer_closure_count[ex.layer] == 1) {
                    g_layer_exec_single[ex.layer] = &ex;
                }
            }
        }
        g_layer_nodes.clear();
        st().node_to_layer_dirty = true;
        static thread_local std::vector<uint8_t> tl_kv_gather;
        tl_kv_gather.assign(N, 0);
        for (auto & kv : all) {
            for (auto * nd : kv.second) {
                const int * nd_idp = node_idx.find_ptr(nd);
                const int nd_id = nd_idp ? *nd_idp : -1;
                auto * physical = route_b_op_physical(nd);
                if (!physical && kv.first >= 0 && size_t(kv.first) < physical_layers.size()) {
                    physical = physical_layers[kv.first];
                    g_node_physical.set(nd, physical);
                }
                if (kv.first >= 0 && size_t(kv.first) < physical_layers.size() &&
                    route_b_official_layer(nd) < 0 && !chain_is_alias_op(nd) && nd->op != GGML_OP_NONE) {
                    auto * layer_dev = physical_layers[kv.first];
                    if (layer_dev && physical != layer_dev && ggml_backend_dev_supports_op(layer_dev, nd)) {
                        const bool layer_is_cpu = (ggml_backend_dev_type(layer_dev) == GGML_BACKEND_DEVICE_TYPE_CPU);
                        bool has_pinned_other = false;
                        bool has_layer_src = false;
                        for (int s = 0; s < GGML_MAX_SRC; ++s) {
                            const ggml_tensor * src = nd->src[s];
                            if (!src) continue;
                            if (src->op == GGML_OP_NONE && src->buffer && src->buffer->buft) {
                                auto * sd = ggml_backend_buft_get_device(src->buffer->buft);
                                const bool src_is_cpu = (!sd || ggml_backend_dev_type(sd) == GGML_BACKEND_DEVICE_TYPE_CPU);
                                if (src_is_cpu ? !layer_is_cpu : (sd != layer_dev)) has_pinned_other = true;
                            } else if (route_b_op_physical(src) == layer_dev) {
                                has_layer_src = true;
                            }
                        }
                        bool has_layer_consumer = false;
                        if (!has_pinned_other && has_layer_src && nd_id >= 0) {
                            const int e0 = sc.off[nd_id];
                            const int e1 = sc.off[nd_id + 1];
                            for (int e = e0; e < e1; ++e) {
                                const int cj = sc.edges[e];
                                if (cj == nd_id || tl_all_layer[cj] != kv.first) continue;
                                if (route_b_op_physical(gf->nodes[cj]) == layer_dev) {
                                    has_layer_consumer = true;
                                    break;
                                }
                            }
                        }
                        if (!has_pinned_other && has_layer_src && has_layer_consumer) {
                            physical = layer_dev;
                            g_node_physical.set(nd, physical);
                        }
                    }
                }
                const bool closure = (nd_id >= 0 && tl_in_closure[nd_id] != 0);
                if (!closure && !chain_is_alias_op(nd) && nd->op != GGML_OP_NONE) {
                    // Re-anchor weight-bound ops (MUL_MAT / GET_ROWS) to the device that actually
                    // owns their weight leaf (src[0]). In draft models (e.g. DSpark), shared main-model
                    // weights like tok_embd.weight and output.weight live on the main GPU (e.g. CUDA0)
                    // even when draft C2 is placed on RAM or Vulkan0; running the op where the weight
                    // lives relays only the small activation tensor instead of allocating and copying
                    // a ~1 GiB weight xfer shell on every draft step.
                    auto try_reanchor_to_leaf = [&](const ggml_tensor * leaf) {
                        while (leaf && leaf->view_src) leaf = leaf->view_src;
                        if (!leaf || leaf->op != GGML_OP_NONE || !leaf->buffer || !leaf->buffer->buft) return;
                        ggml_backend_dev_t ldev = ggml_backend_buft_get_device(leaf->buffer->buft);
                        if (!ldev) ldev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                        if (ldev && ldev != physical && ldev != ggml_backend_get_device(our_backend)) {
                            const bool l_is_cpu = (ggml_backend_dev_type(ldev) == GGML_BACKEND_DEVICE_TYPE_CPU);
                            const char * lname = ggml_backend_dev_name(ldev);
                            if ((l_is_cpu || (lname && route_b_device_backend(lname))) &&
                                ggml_backend_dev_supports_op(ldev, nd)) {
                                physical = ldev;
                                g_node_physical.set(nd, ldev);
                            }
                        }
                    };
                    auto try_reanchor_to_dev = [&](ggml_backend_dev_t ldev) {
                        if (ldev && ldev != physical && ldev != ggml_backend_get_device(our_backend)) {
                            const bool l_is_cpu = (ggml_backend_dev_type(ldev) == GGML_BACKEND_DEVICE_TYPE_CPU);
                            const char * lname = ggml_backend_dev_name(ldev);
                            if ((l_is_cpu || (lname && route_b_device_backend(lname))) &&
                                ggml_backend_dev_supports_op(ldev, nd)) {
                                physical = ldev;
                                g_node_physical.set(nd, ldev);
                            }
                        }
                    };
                    auto leaf_dev_of = [&](const ggml_tensor * leaf) -> ggml_backend_dev_t {
                        while (leaf && leaf->view_src) leaf = leaf->view_src;
                        if (!leaf || leaf->op != GGML_OP_NONE || !leaf->buffer || !leaf->buffer->buft) return nullptr;
                        ggml_backend_dev_t ldev = ggml_backend_buft_get_device(leaf->buffer->buft);
                        return ldev ? ldev : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                    };
                    auto unwrap_src = [&](const ggml_tensor * t) -> const ggml_tensor * {
                        while (t && t->view_src) t = t->view_src;
                        return t;
                    };

                    if ((nd->op == GGML_OP_MUL_MAT || nd->op == GGML_OP_GET_ROWS) && !stream_moe_is_ple_node(nd)) {
                        try_reanchor_to_leaf(nd->src[0]);
                        if (nd->op == GGML_OP_GET_ROWS) {
                            const ggml_tensor * leaf = unwrap_src(nd->src[0]);
                            if (leaf && leaf->op == GGML_OP_NONE && leaf->buffer &&
                                ggml_backend_buffer_get_usage(leaf->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                                if (nd_id >= 0) tl_kv_gather[nd_id] = 1;
                            }
                        }
                        // Unfused MHA: MUL_MAT reading CONCAT/CONT KV-anchored tensors
                        if (nd->op == GGML_OP_MUL_MAT) {
                            const ggml_tensor * s0 = unwrap_src(nd->src[0]);
                            if (s0 && (s0->op == GGML_OP_CONCAT || s0->op == GGML_OP_CONT)) {
                                if (auto * sdev = route_b_op_physical(s0)) {
                                    try_reanchor_to_dev(sdev);
                                }
                            }
                        }
                    }
                    // Re-anchor in-place buffer writes (e.g. SET_ROWS/CPY into a RAM KV cache)
                    // and KV-consuming ops (FLASH_ATTN_EXT, LIGHTNING_INDEXER, CONCAT, unfused MHA)
                    // to the KV buffer's owning device so C1:GPU + KV:RAM relays only small activations.
                    if (nd->view_src) {
                        try_reanchor_to_leaf(nd->view_src);
                    } else if (nd->op == GGML_OP_CPY) {
                        try_reanchor_to_leaf(nd->src[1]);
                    } else if (nd->op == GGML_OP_LIGHTNING_INDEXER) {
                        try_reanchor_to_leaf(nd->src[1]);
                        // Qwen4 QSA: pooled indexer_k is produced by a KV-anchored GET_ROWS
                        // (not a raw KV leaf), so follow its producer's physical device.
                        const ggml_tensor * s1 = unwrap_src(nd->src[1]);
                        if (s1 && s1->op != GGML_OP_NONE) {
                            if (auto * sdev = route_b_op_physical(s1)) {
                                try_reanchor_to_dev(sdev);
                            }
                        }
                    } else if (nd->op == GGML_OP_TOP_K) {
                        const ggml_tensor * s0 = unwrap_src(nd->src[0]);
                        if (s0 && s0->op == GGML_OP_LIGHTNING_INDEXER) {
                            if (auto * sdev = route_b_op_physical(s0)) {
                                try_reanchor_to_dev(sdev);
                            }
                        }
                    } else if (nd->op == GGML_OP_TOP_K_MASK) {
                        // Keep fused sparse-attention mask generation on the same device as
                        // TOP_K / LIGHTNING_INDEXER so the [n_kv, ub] mask does not bounce
                        // through GPU VRAM when KV is on RAM.
                        const ggml_tensor * s1 = unwrap_src(nd->src[1]);
                        if (s1 && s1->op == GGML_OP_TOP_K) {
                            if (auto * sdev = route_b_op_physical(s1)) {
                                try_reanchor_to_dev(sdev);
                            }
                        }
                    } else if (nd->op == GGML_OP_CONT || nd->op == GGML_OP_ADD || nd->op == GGML_OP_SCALE ||
                               nd->op == GGML_OP_RMS_NORM || nd->op == GGML_OP_MUL || nd->op == GGML_OP_ROPE ||
                               nd->op == GGML_OP_SOFT_MAX || nd->op == GGML_OP_SUM_ROWS) {
                        const ggml_tensor * s0 = unwrap_src(nd->src[0]);
                        const int * s0_idp = s0 ? node_idx.find_ptr(s0) : nullptr;
                        if (s0_idp && tl_kv_gather[*s0_idp]) {
                            // Keep KV-cache pooling chains (e.g. QSA kpool_cache.gather_key_gate ->
                            // CONT/ADD/SCALE/RMS_NORM/MUL/ROPE -> scatter_pooled) on the KV device
                            // instead of relaying a ~1 GiB reserve-time gather tensor to GPU.
                            if (auto * sdev = route_b_op_physical(s0)) {
                                try_reanchor_to_dev(sdev);
                                if (physical == sdev && nd_id >= 0) tl_kv_gather[nd_id] = 1;
                            }
                        } else if (nd->op == GGML_OP_CONT) {
                            if (auto * ldev = leaf_dev_of(nd->src[0])) {
                                try_reanchor_to_dev(ldev);
                            } else if (s0 && s0->op == GGML_OP_TOP_K) {
                                if (auto * sdev = route_b_op_physical(s0)) {
                                    try_reanchor_to_dev(sdev);
                                }
                            }
                        }
                    } else if (nd->op == GGML_OP_CONCAT) {
                        // Move CONCAT to the KV device when an operand is a pre-allocated KV leaf
                        // (e.g. deepseek4 raw_k + csa_k/hca_k). Computed small gathers (e.g. deepseek41
                        // gather=true) have op != NONE and remain on C1.
                        ggml_backend_dev_t d0 = leaf_dev_of(nd->src[0]);
                        ggml_backend_dev_t d1 = leaf_dev_of(nd->src[1]);
                        if (d1 && d1 != physical) {
                            if (!d0 || d0 == physical || ggml_nbytes(nd->src[1]) >= ggml_nbytes(nd->src[0])) {
                                try_reanchor_to_dev(d1);
                            }
                        } else if (d0 && d0 != physical && (!d1 || ggml_nbytes(nd->src[0]) > ggml_nbytes(nd->src[1]))) {
                            try_reanchor_to_dev(d0);
                        }
                    } else if (nd->op == GGML_OP_FLASH_ATTN_EXT) {
                        try_reanchor_to_leaf(nd->src[1]);
                        if (physical == (kv.first >= 0 && size_t(kv.first) < physical_layers.size() ? physical_layers[kv.first] : physical)) {
                            const ggml_tensor * s1 = unwrap_src(nd->src[1]);
                            if (s1 && s1->op == GGML_OP_CONCAT) {
                                if (auto * sdev = route_b_op_physical(s1)) {
                                    try_reanchor_to_dev(sdev);
                                }
                            }
                        }
                    } else if (nd->op == GGML_OP_SOFT_MAX) {
                        // Unfused MHA: keep SOFT_MAX on the KV device when consuming a KV-anchored Q*K matmul
                        const ggml_tensor * s0 = unwrap_src(nd->src[0]);
                        if (s0 && s0->op == GGML_OP_MUL_MAT) {
                            if (auto * sdev = route_b_op_physical(s0)) {
                                try_reanchor_to_dev(sdev);
                            }
                        }
                    }
                    if (!physical || physical == ggml_backend_get_device(our_backend)) {
                        GGML_ABORT("RouteB: unknown physical device for '%s' (%s)", nd->name, ggml_op_name(nd->op));
                    }
                    if (!ggml_backend_dev_supports_op(physical, nd)) {
                        if (probe) continue;
                        GGML_ABORT("RouteB: device %s does not support '%s' (%s); no CPU fallback",
                                   ggml_backend_dev_name(physical), nd->name, ggml_op_name(nd->op));
                    }
                }
                g_layer_nodes[kv.first].push_back(nd);
                if (!chain_is_alias_op(nd)) ggml_backend_sched_set_tensor_backend(sched, nd, our_backend);
            }
        }
        if (probe) return true;
    }
    // Build the per-layer plans (head/tail/moe) from the capture.
    build_layer_plans(&tl_in_closure);
#ifdef STREAM_MOE_TENSOR_DUMP
    if (std::getenv("STREAM_MOE_TMP_DENSE_DEBUG"))
        fprintf(stderr, "[route_b_verify] official layer recorded for %zu/%d nodes\n",
                g_official_layer.size(), gf->n_nodes);
#endif
#ifdef STREAM_MOE_CHAIN_DEBUG
    fprintf(stderr, "[route_b_verify] chain closure: anchors=%d, %d compute nodes assigned (%zu MB)\n",
            n_anchors, n, tot_bytes / (1024 * 1024));
    for (const auto & ex : g_closures) {
        fprintf(stderr, "  C%d(L%d,sched=%d): %zu compute nodes, %zu view aliases\n",
                ex.closure_id, ex.layer, ex.sched_layer, ex.compute.size(), ex.view_aliases.size());
    }
#endif

    // Chain views over hidden producers (the burst executor refreshes their
    // data pointer whenever the producer output is hidden/recomputed). Resolve
    // each view through nested layout ops to its producer + cumulative offset.
    for (int i = 0; i < N; ++i) {
        if (!chain[i]) continue;
        ggml_tensor * nd = gf->nodes[i];
        if (!chain_is_view_op(nd)) continue;
        const int cid = closure_of_node[i];
        if (cid < 0 || static_cast<size_t>(cid) >= g_closures.size()) continue;
        ggml_tensor * t = nd;
        int64_t off = 0;
        while (t && chain_is_view_op(t)) {
            off += t->view_offs;
            t = t->src[0];
        }
        if (!t) continue;
        const int * tid = node_idx.find_ptr(t);
        if (tid && tl_in_closure[*tid]) {
            moe_layer_exec_t & ex = g_closures[static_cast<size_t>(cid)];
            if (closure_of_node[*tid] == cid) {
                ex.view_aliases.push_back({ nd, t, off });
            } else {
                for (const auto * cn : ex.compute) {
                    if (cn == t) { ex.view_aliases.push_back({ nd, t, off }); break; }
                }
            }
        }
    }

    // Input-side layout tensors that feed the privatised compute (e.g. the
    // reshaped expert-scale views of the down path). Their producer is a
    // weight/leaf or llama-side tensor, so the burst executor must fix their
    // data pointer (view -> src data + offset) before running the layer.
    for (auto & ex : g_closures) {
        auto push_layout = [&](ggml_tensor * lt) {
            for (const auto * x : ex.input_layouts) if (x == lt) return;
            ex.input_layouts.push_back(lt);
        };
        for (const auto * cn : ex.compute) {
            if (!cn) continue;
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                ggml_tensor * t = cn->src[s];
                while (t && chain_is_view_op(t)) {
                    push_layout(t);
                    t = t->src[0];
                }
            }
        }
    }

    // ---- result-buffer layout (best-fit decreasing, node-level) ----------
    // Runs after the closure is complete (g_closures holds every closure's
    // compute sequence, views excluded). For each closure: resolve every
    // chain-internal edge (consumer reads producer; views alias to the
    // producer) and take each result's LAST reader index (last_use); a result
    // stays live until last_use executes. Pack compute outputs into one
    // per-layer result block by BEST-FIT DECREASING: place nodes by size
    // descending, each at the lowest offset whose bytes do not collide with an
    // already-placed result whose live interval overlaps. Large blocks land
    // first so small ones fill their gaps (reaches the peak-simultaneous-live
    // lower bound; gemma ~180KB/layer, deepseek ~197KB/layer at 1 token, vs
    // full-alloc 417/524KB). Validated in diagnostics/layout_sim. Output:
    //   ex.out_off[i]   = byte offset of compute[i]'s output in the layer block
    //   ex.result_bytes = the layer block size (reused across layers by exec)
    //   ex.layout_ok    = false -> exec falls back to per-node bump (defensive)
    for (auto & ex : g_closures) {
        const auto & comp = ex.compute;
        const size_t C = comp.size();
        ex.out_off.assign(C, -1);
        ex.result_bytes = 0;
        ex.layout_ok = false;
        if (C == 0) { ex.layout_ok = true; continue; }
        // producer identity: tensor (possibly a view) -> compute index
        auto prod_of = [&](const ggml_tensor * t) -> int {
            const ggml_tensor * p = t;
            while (p && chain_is_view_op(p)) p = p->src[0];
            if (!p) return -1;
            for (size_t i = 0; i < C; ++i) if (comp[i] == p) return (int) i;
            return -1;
        };
        // last reader index per producer (result live until that reader runs)
        std::vector<int> last_use(C, -1);
        for (int c = (int) C - 1; c >= 0; --c) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const int p = prod_of(comp[c] ? comp[c]->src[s] : nullptr);
                if (p >= 0 && p < c && last_use[p] < 0) last_use[p] = c;
            }
        }
        // Result-buffer layout by best-fit decreasing interval packing
        // (pack_interval; docs layout_sim sim.js): reaches the peak
        // simultaneous-live lower bound on gemma/deepseek.
        std::vector<int> pstart(C), pend(C);
        for (size_t i = 0; i < C; ++i) {
            pstart[i] = (int) i;
            pend[i] = last_use[i] < 0 ? (int) C : last_use[i];
        }
        ex.result_bytes = pack_interval(comp, pstart, pend, ex.out_off);
        // ---- layout self-check (always): results whose live intervals overlap
        // in exec time must not share byte ranges. Violation -> per-node bump.
        ex.layout_ok = true;
        for (size_t a = 0; a < C && ex.layout_ok; ++a) {
            for (size_t b = a + 1; b < C; ++b) {
                const int la = last_use[a] < 0 ? (int) C : last_use[a];
                const int lb = last_use[b] < 0 ? (int) C : last_use[b];
                if (!(!((int) a > lb || (int) b > la))) continue;   // time-disjoint: ok
                const int64_t oa = ex.out_off[a], ob = ex.out_off[b];
                const size_t sa = comp[a] ? ggml_nbytes(comp[a]) : 0;
                const size_t sb = comp[b] ? ggml_nbytes(comp[b]) : 0;
                const bool space_overlap = !((int64_t)(oa + (int64_t) sa) <= ob ||
                                             (int64_t)(ob + (int64_t) sb) <= oa);
                if (space_overlap) {
                    fprintf(stderr,
                        "[route_b_cap] LAYOUT CLASH: C%d(L%d) node a=%zu(last %d,off %lld,sz %zu) "
                        "overlaps b=%zu(last %d,off %lld,sz %zu)\n",
                        ex.closure_id, ex.layer, a, la, (long long) oa, sa, b, lb, (long long) ob, sb);
                    ex.layout_ok = false;
                }
            }
        }

        // ---- external-leaf (input-side) analysis (SS7.6.5) -------------------
        // Every src of a closure compute node whose producer (views unwrapped)
        // is NOT a node of this layer's compute sequence is an external leaf:
        // a llama-side tensor the closure consumes. The per-device graph must
        // upload or reference these as leaf inputs. Classify by the consuming
        // op / src slot for the offline dump (no executor change).
        ex.external_leaves.clear();
        auto in_compute = [&](const ggml_tensor * p) -> bool {
            for (const auto * cn : ex.compute) if (cn == p) return true;
            return false;
        };
        for (const auto * cn : ex.compute) {
            if (!cn) continue;
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * t = cn->src[s];
                if (!t) continue;
                // unwrap view/layout chain to the producer root
                const ggml_tensor * p = t;
                while (p && chain_is_view_op(p)) p = p->src[0];
                if (!p) continue;
                if (in_compute(p)) continue;   // chain-internal (or leaf of chain)
                // external leaf - dedupe by tensor pointer
                bool seen = false;
                for (const auto & el : ex.external_leaves)
                    if (el.tensor == const_cast<ggml_tensor*>(p)) { seen = true; break; }
                if (seen) continue;
                const char * role = "other";
                if (cn->op == GGML_OP_MUL_MAT_ID) {
                    if (s == 0) role = "w";       // expert weight (pool-shell base)
                    else if (s == 1) role = "cur"; // activation (norm output)
                    else if (s == 2) role = "ids"; // routing ids
                } else if (cn->op == GGML_OP_MUL || cn->op == GGML_OP_GET_ROWS ||
                           cn->op == GGML_OP_REPEAT) {
                    role = "scale";               // per-expert scale sources
                }
                moe_layer_exec_t::ext_leaf_t el;
                el.tensor = const_cast<ggml_tensor*>(p);
                el.role   = role;
                el.user   = cn->name ? cn->name : ggml_op_name(cn->op);
                ex.external_leaves.push_back(el);
            }
        }
        // C4 replication (docs/STREAMMOE_GGUF_FORMAT.md SS3.1): a closure-used
        // leaf that is not per-expert and is small (per-expert scale table) is
        // copied once into every device pool. Idempotent per tensor.
        for (const auto & el : ex.external_leaves) {
            const ggml_tensor * t = el.tensor;
            if (!t || t->op != GGML_OP_NONE || !t->name) continue;
            if (strstr(t->name, "_exps") == nullptr || strstr(t->name, ".weight") != nullptr) continue;
            if (ggml_nbytes(t) > kResidentLeafMaxBytes) continue;
            stream_moe_backend_replicate_leaf(t);
        }
    }

    // [carry][compact][closure] arena: assign every captured node its buffer/
    // data. Runs after the closure result layout so the packed closure size is
    // used. docs/PER_DEVICE_ARENA.md.
    layout_arena(our_backend, gf);
    for (const auto & r : g_relays) {
        if (r.dst) ggml_backend_sched_set_tensor_backend(sched, r.dst, our_backend);
    }
    for (auto * v : g_relay_views) {
        if (v) ggml_backend_sched_set_tensor_backend(sched, v, our_backend);
    }
#ifdef STREAM_MOE_TENSOR_DUMP
    if (getenv("STREAM_MOE_CAP_DUMP")) {
        fprintf(stderr, "\n=== [cap-dump] result-buffer layout (interval, node-level) ===\n");
        size_t gmax = 0;
        for (const auto & ex : g_closures) {
            size_t sum_all = 0;   // full-alloc reference (every node its own block)
            for (const auto * nd : ex.compute) sum_all += nd ? ggml_nbytes(nd) : 0;
            fprintf(stderr, "  C%d(L%d,sched=%d): %zu compute, layout=%zuB  full-alloc(ref)=%zuB  (interval saves %.0f%%)\n",
                    ex.closure_id, ex.layer, ex.sched_layer, ex.compute.size(), ex.result_bytes, sum_all,
                    sum_all ? 100.0 * (1.0 - (double) ex.result_bytes / (double) sum_all) : 0.0);
            // group nodes by out_off (== same reuse slot), print each slot's
            // occupants and their individual bytes to expose per-slot waste
            // (slot is sized to its largest occupant; smaller reusees overlap).
            std::map<int64_t, std::vector<size_t>> by_off;
            for (size_t i = 0; i < ex.compute.size(); ++i) {
                if (i < ex.out_off.size()) by_off[ex.out_off[i]].push_back(i);
            }
            size_t slot_n = 0;
            for (const auto & b : by_off) {
                fprintf(stderr, "    slot#%zu @ off=%-8lld size=%zu occupants=",
                        slot_n++, (long long) b.first,
                        [&] { size_t m = 0; for (auto i : b.second) m = std::max(m, ggml_nbytes(ex.compute[i])); return m; }());
                for (size_t k = 0; k < b.second.size(); ++k) {
                    const size_t i = b.second[k];
                    const ggml_tensor * nd = ex.compute[i];
                    fprintf(stderr, "%s%s(%zuB)", k ? "," : "", nd && nd->name ? nd->name : "?", ggml_nbytes(nd));
                }
                fprintf(stderr, "\n");
            }
            if (ex.result_bytes > gmax) gmax = ex.result_bytes;
            // external leaves consumed by this layer's closure (SS7.6.5)
            if (!ex.external_leaves.empty()) {
                fprintf(stderr, "    external leaves (%zu):\n", ex.external_leaves.size());
                for (const auto & el : ex.external_leaves) {
                    fprintf(stderr, "      [%s] %-5s used by %-30s ne=[%lld,%lld,%lld] nb=%zu\n",
                            el.tensor && el.tensor->name ? el.tensor->name : "?",
                            el.role ? el.role : "?",
                            el.user ? el.user : "?",
                            (long long)(el.tensor ? el.tensor->ne[0] : 0),
                            (long long)(el.tensor ? el.tensor->ne[1] : 0),
                            (long long)(el.tensor ? el.tensor->ne[2] : 0),
                            el.tensor ? ggml_nbytes(el.tensor) : 0);
                }
            }
        }
        fprintf(stderr, "[cap-dump] max layer result block = %zu bytes\n", gmax);
        fflush(stderr);
    }
    // Machine-readable export for the offline layout simulator
    // (diagnostics/layout_sim): one row per compute node.
    //   layer,exec_idx,name,op,bytes,last_use
    // last_use = index of the LAST node that reads this result (-1 if never read
    // inside the layer = live to the end). Interval is [exec_idx, last_use].
    if (getenv("STREAM_MOE_CAP_CSV")) {
        fprintf(stdout, "#layer,exec_idx,name,op,bytes,last_use\n");
        for (const auto & ex : g_closures) {
            const auto & comp = ex.compute;
            const size_t C = comp.size();
            if (C == 0) continue;
            auto prod_of = [&](const ggml_tensor * t) -> int {
                const ggml_tensor * p = t;
                while (p && chain_is_view_op(p)) p = p->src[0];
                if (!p) return -1;
                for (size_t i = 0; i < C; ++i) if (comp[i] == p) return (int) i;
                return -1;
            };
            std::vector<int> last_use(C, -1);
            for (int c = (int) C - 1; c >= 0; --c)
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    const int p = prod_of(comp[c] ? comp[c]->src[s] : nullptr);
                    if (p >= 0 && p < c && last_use[p] < 0) last_use[p] = c;
                }
            for (size_t i = 0; i < C; ++i) {
                const ggml_tensor * nd = comp[i];
                fprintf(stdout, "%d,%zu,%s,%s,%zu,%d\n",
                        ex.layer, i,
                        nd && nd->name ? nd->name : "(anon)",
                        nd ? ggml_op_name(nd->op) : "?",
                        nd ? ggml_nbytes(nd) : 0,
                        last_use[i]);
            }
        }
        fflush(stdout);
    }
#endif

    st().node_to_layer_dirty = true;
    // Consumed; clear so the next graph build starts from a clean side channel.
    g_official_layer.clear();
    return true;
}

int32_t moe_chain_layer_of_node(const ggml_tensor * node) {
    if (!node) return -1;
    auto & s = st();
    if (s.node_to_layer_dirty) {
        s.node_to_layer.clear();
        for (const auto & ex : s.closures) {
            if (ex.layer < 0) continue;
            for (const auto * cn : ex.compute) {
                if (cn) s.node_to_layer.emplace(cn, ex.layer);
            }
        }
        for (const auto & kv : s.layer_nodes) {
            for (const auto * cn : kv.second) {
                if (cn) s.node_to_layer.emplace(cn, kv.first);
            }
        }
        s.node_to_layer_dirty = false;
    }
    auto it = s.node_to_layer.find(node);
    return it == s.node_to_layer.end() ? -1 : it->second;
}

const moe_layer_exec_t * moe_chain_layer_exec(int32_t layer) {
    auto it = g_layer_exec_single.find(layer);
    return it == g_layer_exec_single.end() ? nullptr : it->second;
}

const moe_layer_exec_t * moe_chain_closure_exec(int32_t closure_id) {
    if (closure_id < 0 || static_cast<size_t>(closure_id) >= g_closures.size()) return nullptr;
    return &g_closures[static_cast<size_t>(closure_id)];
}

const std::vector<ggml_tensor*> * moe_chain_layer_nodes(int32_t layer) {
    auto it = g_layer_nodes.find(layer);
    return it == g_layer_nodes.end() ? nullptr : &it->second;
}

const std::vector<ggml_tensor*> * moe_chain_layer_nodes_all(int32_t layer) {
    auto it = g_layer_nodes_all.find(layer);
    return it == g_layer_nodes_all.end() ? nullptr : &it->second;
}

const moe_layer_plan_t * moe_chain_layer_plan(int32_t layer) {
    auto it = g_layer_plan.find(layer);
    return it == g_layer_plan.end() ? nullptr : &it->second;
}

int32_t moe_chain_layer_index(int32_t layer, const ggml_tensor * node) {
    const auto * ex = moe_chain_layer_exec(layer);
    if (!ex || !node) return -1;
    for (size_t k = 0; k < ex->compute.size(); ++k) {
        if (ex->compute[k] == node) return static_cast<int32_t>(k);
    }
    return -1;
}

namespace {

bool has(const char * hay, const char * needle) {
    return hay && needle && strstr(hay, needle) != nullptr;
}

// Gating-segment nodes stay on the dense side (never hidden, not chain).
bool is_gating_name(const char * n) {
    return has(n, "ffn_moe_logits")
        || has(n, "ffn_moe_probs")
        || has(n, "ffn_moe_argsort")
        || has(n, "ffn_moe_topk")
        || has(n, "ffn_moe_group")
        || has(n, "ffn_moe_weights")   // get_rows/softmax/sum/clamp/norm/scaled
        || has(n, "v_moe_logits")
        || has(n, "v_moe_probs")
        || has(n, "v_moe_argsort")
        || has(n, "v_moe_topk")
        || has(n, "v_moe_weights");
}

// The chain output end: written to the main dst (residual reads it), NOT hidden.
bool is_output_name(const char * n) {
    return has(n, "ffn_moe_out") || has(n, "Vcur_routed");
}

// Layer-output node where the dense MLP branch and the MoE branch are summed
// (gemma4: "ffn_moe_combined"); executed on the dense side, consumed by the next
// layer's norm - NOT a hidden chain intermediate.
bool is_combined_name(const char * n) {
    return has(n, "ffn_moe_combined");
}

// Any named MoE-domain node (gate_up / gate / up / swiglu / geglu / down /
// weighted / ... ) - the candidate intermediate set before gating/output filters.
bool is_moe_name(const char * n) {
    return has(n, "ffn_moe_") || has(n, "v_moe_");
}

// A privatisable (hidden) MoE-chain intermediate.
bool is_hidden_name(const char * n) {
    return is_moe_name(n) && !is_gating_name(n) && !is_output_name(n) && !is_combined_name(n);
}

// Routed expert MUL_MAT_ID anchor: weight carries "_exps", not shared "_shexp".
bool is_routed_mm(const ggml_tensor * n) {
    if (!n || n->op != GGML_OP_MUL_MAT_ID || !n->src[0] || !n->src[0]->name) return false;
    return has(n->src[0]->name, "_exps") && !has(n->src[0]->name, "_shexp");
}

// Scheduler layer index from the anchor's weight name "blk.<N>....".
// Uses the active scheduler topology when available so MoVA attn_v_exps resolves
// to its virtual sched_layer (n_phys_layer + phys_l).
int mm_layer(const ggml_tensor * n) {
    const ggml_tensor * w = n->src[0];
    if (!w || !w->name || strncmp(w->name, "blk.", 4) != 0) return -1;
    if (expert_scheduler * bsched = stream_moe_backend_scheduler_for_key(g_active_model_key)) {
        const int32_t sl = bsched->topology().sched_layer_for_tensor(w->name);
        if (sl >= 0) return sl;
    }
    const char * d = strchr(w->name + 4, '.');
    if (!d) return -1;
    const size_t k = (size_t)(d - (w->name + 4));
    char buf[16];
    if (k >= sizeof(buf)) return -1;
    memcpy(buf, w->name + 4, k);
    buf[k] = 0;
    return atoi(buf);
}

bool chain_is_view_op(const ggml_tensor * n) {
    return n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_TRANSPOSE ||
           n->op == GGML_OP_PERMUTE || n->op == GGML_OP_CONT;
}

// Pure aliases only (see minigraph_exec.cpp): CONT is a real copy, not a view,
// so whole-layer ownership must assign it like any other compute node.
[[maybe_unused]] bool chain_is_alias_op(const ggml_tensor * n) {
    return n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE ||
           n->op == GGML_OP_TRANSPOSE || n->op == GGML_OP_PERMUTE;
}

// Fused ops that llama_context::resolve probes against the layer's device: if
// such a node is force-claimed to a backend different from the layer's device,
// resolve disables the fused path and the model silently decomposes to primitive
// ops (e.g. deepseek4 DSV4_HC_*). Whole-layer must leave these to llama.
bool is_fused_op(enum ggml_op op) {
    switch (op) {
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_LIGHTNING_INDEXER:
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
        case GGML_OP_DSV4_HC_COMB:
            return true;
        default:
            return false;
    }
}

// Layer suffix of a llama node name ("ffn_norm-3", "Qcur-3 (reshaped)" -> 3).
// -1 when the name has no trailing "-<digits>" (anonymous node_*, leaves).
static int name_layer_suffix(const char * name) {
    if (!name || !name[0]) return -1;
    size_t len = std::strlen(name);
    if (len > 0 && name[len - 1] == ')') {
        for (size_t i = len - 1; i >= 2; --i) {
            if (name[i - 2] == ' ' && name[i - 1] == '(') {
                len = i - 2;
                break;
            }
        }
    }
    size_t dash = len;
    while (dash > 0 && name[dash - 1] != '-') --dash;
    if (dash == 0 || dash >= len) return -1;
    int val = 0;
    for (size_t i = dash; i < len; ++i) {
        const char c = name[i];
        if (c < '0' || c > '9') return -1;
        val = val * 10 + (c - '0');
    }
    return val;
}

[[maybe_unused]] static void collect_layer_nodes(const ggml_cgraph * gf,
                                std::map<int, std::vector<ggml_tensor*>> & out) {
    out.clear();
    const int N = gf->n_nodes;
    auto & sc = chain_csr_scratch();
    if (sc.cached_gf != gf || sc.cached_n != N || sc.node_idx.empty()) {
        build_graph_csr(gf, sc);
    }
    const auto & node_idx = sc.node_idx;

    static thread_local std::vector<int>  tl_lay;
    static thread_local std::vector<char> tl_named;
    static thread_local std::vector<char> tl_from_consumer;
    tl_lay.assign(N, -1);
    tl_named.assign(N, 0);
    auto & lay = tl_lay;
    auto & named = tl_named;

    for (int i = 0; i < N; ++i) {
        ggml_tensor * nd = gf->nodes[i];
        const int off = route_b_official_layer(nd);
        const int nms = name_layer_suffix(nd->name);
        if (off >= 0 && nms >= 0 && off != nms) {
            fprintf(stderr, "[route_b_verify] layer mismatch node='%s': official=%d name=%d\n",
                    nd->name ? nd->name : "?", off, nms);
        }
        lay[i] = off >= 0 ? off : nms;
        if (lay[i] >= 0) named[i] = 1;
    }
    // 1. Producer propagation + topological monotonicity:
    //    A node in the DAG can never belong to an earlier logical layer than
    //    its in-graph producer. Lifting named nodes monotonically resolves
    //    looped architectures (e.g. metis16) where pass p > 0 passes physical
    //    il_p < il to build_moe_ffn / build_ffn or pass index p to cb(..., p),
    //    while leaving all standard non-looped graphs completely unchanged.
    bool changed = true;
    while (changed) {
        changed = false;
        for (int i = 0; i < N; ++i) {
            int best = lay[i];
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = gf->nodes[i]->src[s];
                if (!src) continue;
                if (const int * pid = node_idx.find_ptr(src)) {
                    if (lay[*pid] >= 0) best = std::max(best, lay[*pid]);
                }
            }
            if (best > lay[i]) { lay[i] = best; changed = true; }
        }
    }
    // 2. Consumer propagation using shared CSR adjacency (zero per-node vector allocs).
    {
        tl_from_consumer.assign(N, 0);
        constexpr int kInfLayer = 1 << 30;
        bool ch = true;
        while (ch) {
            ch = false;
            for (int i = N - 1; i >= 0; --i) {
                if (gf->nodes[i]->op == GGML_OP_NONE) continue;
                if (lay[i] >= 0 && !tl_from_consumer[i]) continue;
                int best = (lay[i] >= 0) ? lay[i] : kInfLayer;
                const int e0 = sc.off[i];
                const int e1 = sc.off[i + 1];
                for (int e = e0; e < e1; ++e) {
                    const int c = sc.edges[e];
                    if (lay[c] >= 0) best = std::min(best, lay[c]);
                }
                if (best < kInfLayer && best != lay[i]) {
                    lay[i] = best;
                    tl_from_consumer[i] = 1;
                    ch = true;
                }
            }
        }
    }
    // 3. Fallback: nearest owned layer.
    {
        int cur = -1;
        for (int i = 0; i < N; ++i) {
            if (lay[i] >= 0) cur = lay[i];
            else if (gf->nodes[i]->op != GGML_OP_NONE && cur >= 0) lay[i] = cur;
        }
        cur = -1;
        for (int i = N - 1; i >= 0; --i) {
            if (lay[i] >= 0) cur = lay[i];
            else if (gf->nodes[i]->op != GGML_OP_NONE && cur >= 0) lay[i] = cur;
        }
    }
    // 4. Out-ids narrowing using shared CSR (edges are ordered by ascending consumer index).
    {
        for (int i = 0; i < N; ++i) {
            ggml_tensor * nd = gf->nodes[i];
            if (nd->op != GGML_OP_GET_ROWS || !nd->src[0] || !nd->src[1]) continue;
            if (nd->src[0]->op == GGML_OP_NONE) continue;
            if (!(nd->src[1]->flags & GGML_TENSOR_FLAG_INPUT)) continue;
            int cl = -1;
            const int e0 = sc.off[i];
            const int e1 = sc.off[i + 1];
            for (int e = e0; e < e1; ++e) {
                const int c = sc.edges[e];
                if (lay[c] >= 0) { cl = lay[c]; break; }
            }
            if (cl >= 0 && lay[i] != cl) {
#ifdef STREAM_MOE_TENSOR_DUMP
                if (std::getenv("STREAM_MOE_TMP_DENSE_DEBUG"))
                    fprintf(stderr, "[route_b_verify] out-ids narrowing '%s' L%d -> consumer L%d\n",
                            nd->name ? nd->name : "?", lay[i], cl);
#endif
                lay[i] = cl;
            }
        }
    }
    for (int i = 0; i < N; ++i)
        if (lay[i] >= 0) out[lay[i]].push_back(gf->nodes[i]);
}

static void collect_chain(const ggml_cgraph * gf, std::vector<char>& chain,
                          std::vector<int>& closure_of_node,
                          std::vector<int>& closure_sched_layers,
                          int& n_anchors) {
    const int N = gf->n_nodes;
    chain.assign(N, 0);
    closure_of_node.assign(N, -1);
    closure_sched_layers.clear();
    n_anchors = 0;
    if (N <= 0) return;

    auto & sc = chain_csr_scratch();
    build_graph_csr(gf, sc);

    // Collect routed MUL_MAT_ID anchors in graph order and partition them into
    // independent MoE closures via DSU over their forward-BFS reachability sets
    // (stopping at route_b_is_moe_exit_node). Disjoint closures sharing a physical
    // weight layer (looped MoE) or sharing a logical layer (MoVA attn_v + ffn)
    // automatically receive distinct closure IDs.
    std::vector<int> anchors;
    std::vector<int> anchor_sched_layer;
    for (int i = 0; i < N; ++i) {
        if (is_routed_mm(gf->nodes[i])) {
            anchors.push_back(i);
            anchor_sched_layer.push_back(mm_layer(gf->nodes[i]));
        }
    }
    n_anchors = static_cast<int>(anchors.size());
    if (n_anchors == 0) return;

    std::vector<int> dsu_parent(anchors.size());
    for (size_t a = 0; a < anchors.size(); ++a) dsu_parent[a] = static_cast<int>(a);
    auto dsu_find = [&](int x) -> int {
        while (dsu_parent[static_cast<size_t>(x)] != x) {
            dsu_parent[static_cast<size_t>(x)] = dsu_parent[static_cast<size_t>(dsu_parent[static_cast<size_t>(x)])];
            x = dsu_parent[static_cast<size_t>(x)];
        }
        return x;
    };
    auto dsu_union = [&](int x, int y) {
        x = dsu_find(x);
        y = dsu_find(y);
        if (x != y) {
            if (x < y) dsu_parent[static_cast<size_t>(y)] = x;
            else       dsu_parent[static_cast<size_t>(x)] = y;
        }
    };

    std::vector<int> owner(N, -1);
    for (size_t a = 0; a < anchors.size(); ++a) {
        const int root_node = anchors[a];
        if (owner[root_node] >= 0) {
            dsu_union(owner[root_node], static_cast<int>(a));
            continue;
        }
        sc.q.clear();
        owner[root_node] = static_cast<int>(a);
        sc.q.push_back(root_node);
        for (size_t h = 0; h < sc.q.size(); ++h) {
            const int i = sc.q[h];
            const ggml_tensor * ni = gf->nodes[i];
            if (route_b_is_moe_exit_node(ni)) continue;
            const int e0 = sc.off[i];
            const int e1 = sc.off[i + 1];
            for (int e = e0; e < e1; ++e) {
                const int j = sc.edges[e];
                if (owner[j] >= 0) {
                    dsu_union(owner[j], static_cast<int>(a));
                    continue;
                }
                owner[j] = static_cast<int>(a);
                sc.q.push_back(j);
            }
        }
    }

    // Assign compact closure IDs 0..K-1 in ascending order of each component's
    // earliest anchor node index.
    std::vector<int> root_to_cid(anchors.size(), -1);
    for (size_t a = 0; a < anchors.size(); ++a) {
        const int r = dsu_find(static_cast<int>(a));
        if (root_to_cid[static_cast<size_t>(r)] < 0) {
            root_to_cid[static_cast<size_t>(r)] = static_cast<int>(closure_sched_layers.size());
            closure_sched_layers.push_back(anchor_sched_layer[static_cast<size_t>(r)]);
        }
    }
    for (int i = 0; i < N; ++i) {
        if (owner[i] >= 0) {
            chain[i] = 1;
            closure_of_node[i] = root_to_cid[static_cast<size_t>(dsu_find(owner[i]))];
        }
    }
}

} // namespace

// ---- single chain-node predicate -----------------------------------------

bool route_b_is_moe_exit_node(const ggml_tensor * nd) {
    if (!nd || !nd->name[0]) return false;
    if (std::strstr(nd->name, "ffn_moe_out") != nullptr) return true;
    if (std::strstr(nd->name, "Vcur_routed") != nullptr) return true;
    if ((nd->op == GGML_OP_ADD || nd->op == GGML_OP_CONT) && nd->ne[2] == 1 &&
        std::strncmp(nd->name, "node_", 5) != 0 &&
        std::strncmp(nd->name, "STREAMMOE#", 10) != 0 &&
        std::strncmp(nd->name, "ffn_moe_", 8) != 0 &&
        std::strncmp(nd->name, "v_moe_", 6) != 0) {
        return true;
    }
    return false;
}

bool moe_chain_node_is_privatizable(const ggml_tensor * node) {
    if (!node) return false;
    // routed expert MUL_MAT_ID: weight name carries "_exps" but not shared "_shexp"
    if (node->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * w = node->src[0];
        if (w && w->name && has(w->name, "_exps") && !has(w->name, "_shexp")) return true;
    }
    const char * nm = node->name ? node->name : "";
    if (!nm[0]) return false;
    // hidden chain intermediate or the output end (both named in the ffn_moe_ domain)
    return is_hidden_name(nm) || is_output_name(nm);
}

bool moe_chain_verify_graph(ggml_cgraph * gf) {
    if (!gf) return true;
    const int N = gf->n_nodes;

    // ---- capture: topological closure (DSU over routed mm anchors), shared
    // with assign_backend.
    auto & sc = chain_csr_scratch();
    collect_chain(gf, sc.cached_chain, sc.cached_closure, sc.cached_sched_layers, sc.cached_n_anchors);
    sc.verify_fresh = true;
    const auto & layer = sc.cached_closure;
    const auto & chain = sc.cached_chain;
    const int n_anchors = sc.cached_n_anchors;
    (void) n_anchors;

#ifdef STREAM_MOE_CHAIN_DEBUG
    // ---- debug print: per-layer tree (graph order = execution order), capture
    // span, and odd/even ping-pong buffer budgets (compute nodes only, views
    // skipped; even = first compute node, odd = second).
    std::map<int, std::vector<int>> by_layer;
    int chain_total = 0;
    for (int i = 0; i < N; ++i) {
        if (chain[i]) { by_layer[layer[i]].push_back(i); chain_total++; }
    }
    fprintf(stderr, "[route_b_cap] anchors=%d chain_nodes=%d/%d\n", n_anchors, chain_total, N);
    size_t g_even_max = 0, g_odd_max = 0;
    for (auto & kv : by_layer) {
        const int L = kv.first;
        const auto & v = kv.second;
        size_t even_max = 0, odd_max = 0;
        const ggml_tensor * even_node = nullptr, * odd_node = nullptr;
        int ncomp = 0;
        fprintf(stderr, "  L%d chain (%zu):\n", L, v.size());
        for (size_t k = 0; k < v.size(); ++k) {
            const ggml_tensor * nd = gf->nodes[v[k]];
            fprintf(stderr, "    [%2zu] %-14s %-40s nb=%zu\n", k, ggml_op_name(nd->op),
                    nd->name ? nd->name : "?", ggml_nbytes(nd));
            if (chain_is_view_op(nd)) continue;
            const size_t nb = ggml_nbytes(nd);
            if ((ncomp & 1) == 0) { if (nb > even_max) { even_max = nb; even_node = nd; } }
            else                  { if (nb > odd_max)  { odd_max  = nb; odd_node  = nd; } }
            ncomp++;
        }
        fprintf(stderr, "  L%d compute=%d -> even_buf=%zuMB (nb %s)  odd_buf=%zuMB (nb %s)\n",
                L, ncomp,
                even_max / (1024 * 1024), even_node && even_node->name ? even_node->name : "?",
                odd_max / (1024 * 1024), odd_node && odd_node->name ? odd_node->name : "?");
        if (even_max > g_even_max) g_even_max = even_max;
        if (odd_max > g_odd_max) g_odd_max = odd_max;
    }
    fprintf(stderr, "[route_b_cap] ping-pong budget (per layer): even_buf=%zuMB  odd_buf=%zuMB  total=%zuMB\n",
            g_even_max / (1024 * 1024), g_odd_max / (1024 * 1024),
            (g_even_max + g_odd_max) / (1024 * 1024));
#endif

#ifdef STREAM_MOE_TENSOR_DUMP
    // Whole-graph structural dump (STREAM_MOE_TMP_GRAPH_DUMP=1). One line per
    // compute node and per leaf (weight/input), with the assigned buft when the
    // tensor already has a buffer (weights do; compute nodes get theirs later at
    // sched split). chain=L when the node is in the privatised MoE closure of
    // layer L, else -1. Used to map C1/C2/expert regions per model.
    if (getenv("STREAM_MOE_TMP_GRAPH_DUMP")) {
        auto bname = [](const ggml_tensor * t) -> const char * {
            return t->buffer ? ggml_backend_buft_name(ggml_backend_buffer_get_type(t->buffer)) : "-";
        };
        fprintf(stderr, "[gdump] graph n_nodes=%d n_leafs=%d\n", gf->n_nodes, gf->n_leafs);
        for (int i = 0; i < gf->n_nodes; ++i) {
            const ggml_tensor * nd = gf->nodes[i];
            fprintf(stderr, "[gdump] N %4d %-16s %-34s ne=[%lld,%lld,%lld,%lld] bytes=%zu chain=%d buft=%s\n",
                    i, ggml_op_name(nd->op), nd->name ? nd->name : "?",
                    (long long) nd->ne[0], (long long) nd->ne[1], (long long) nd->ne[2], (long long) nd->ne[3],
                    ggml_nbytes(nd), chain[i] ? layer[i] : -1, bname(nd));
        }
        for (int i = 0; i < gf->n_leafs; ++i) {
            const ggml_tensor * t = gf->leafs[i];
            fprintf(stderr, "[gdump] L %4d %-16s %-44s ne=[%lld,%lld,%lld,%lld] bytes=%zu buft=%s\n",
                    i, ggml_op_name(t->op), t->name ? t->name : "?",
                    (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
                    ggml_nbytes(t), bname(t));
        }
        fflush(stderr);
    }
#endif

#ifdef STREAM_MOE_TENSOR_DUMP
    // Whole-layer capture dump (ROUTE_B_LAYER_OWNERSHIP.md L1,
    // STREAM_MOE_TMP_LAYER_DUMP=1): per-layer node counts and every cross-layer
    // consumer edge. A layer's output (e.g. l_out-L) is expected to have exactly
    // one cross-layer edge L -> L+1; anything else is a partition violation.
    if (getenv("STREAM_MOE_TMP_LAYER_DUMP")) {
        std::map<int, std::vector<ggml_tensor*>> layers;
        collect_layer_nodes(gf, layers);
        std::unordered_map<const ggml_tensor*, int> nl;
        for (auto & kv : layers) for (auto * nd : kv.second) nl[nd] = kv.first;
        int n_unattr = 0;
        for (int i = 0; i < N; ++i) if (!nl.count(gf->nodes[i])) ++n_unattr;
        fprintf(stderr, "[layerdump] graph n_nodes=%d layers=%zu unattributed=%d\n",
                N, layers.size(), n_unattr);
        for (auto & kv : layers) {
            const int L = kv.first;
            size_t bytes = 0;
            for (auto * nd : kv.second) bytes += ggml_nbytes(nd);
            std::map<std::pair<int, std::string>, int> edges;
            for (auto * nd : kv.second) {
                for (int j = 0; j < N; ++j) {
                    const ggml_tensor * cj = gf->nodes[j];
                    if (cj->op == GGML_OP_NONE) continue;
                    bool uses = false;
                    for (int s = 0; s < GGML_MAX_SRC; ++s) if (cj->src[s] == nd) { uses = true; break; }
                    if (!uses) continue;
                    auto it = nl.find(cj);
                    const int cl = (it == nl.end()) ? -2 : it->second;
                    if (cl == L) continue;
                    edges[{cl, std::string(nd->name ? nd->name : "?") + " -> " +
                                (cj->name ? cj->name : "?")}]++;
                }
            }
            fprintf(stderr, "[layerdump] L%d: nodes=%zu bytes=%zu cross_edges=%zu\n",
                    L, kv.second.size(), bytes, edges.size());
            for (auto & e : edges)
                fprintf(stderr, "[layerdump]   L%d -> %d : %s (x%d)\n",
                        L, e.first.first, e.first.second.c_str(), e.second);
        }
        fflush(stderr);
    }
#endif

    // ---- external-consumer check: no node OUTSIDE the chain may reference a
    // chain node except the moe_out end (which post-norm/dense legitimately
    // consumes). Topology-only - no name heuristics, no unnamed exemptions.
    const auto & node_idx = chain_csr_scratch().node_idx;
    int violations = 0;
    for (int j = 0; j < N && violations < 8; ++j) {
        if (chain[j]) continue;
        const ggml_tensor * cj = gf->nodes[j];
        if (cj->op == GGML_OP_NONE) continue;   // leaves (weights/inputs) do not consume
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = cj->src[s];
            if (!src) continue;
            const int * sip = node_idx.find_ptr(src);
            const int si = sip ? *sip : -1;
            if (si < 0 || !chain[si]) continue;
            if (route_b_is_moe_exit_node(src)) continue;   // end: allowed
            fprintf(stderr,
                "[route_b_cap] VIOLATION: chain node '%s' (%s) referenced by external '%s' (%s)\n",
                src->name ? src->name : "?", ggml_op_name(src->op),
                cj->name ? cj->name : "?", ggml_op_name(cj->op));
            violations++;
            break;
        }
    }
#ifdef STREAM_MOE_CHAIN_DEBUG
    fprintf(stderr, "[route_b_cap] external_violations=%d\n", violations);
#endif

    if (violations > 0) {
        fprintf(stderr,
            "[route_b_cap] FAIL: a model structure consumes a privatised MoE intermediate.\n"
            "           This breaks the privatisation premise (docs/ROUTE_B_GPU_PHASE.md §3.1).\n"
            "           Refusing to run. No fallback.\n");
        exit(1);
    }
    return true;
}

bool route_b_is_fused_op(enum ggml_op op) { return is_fused_op(op); }

} // namespace stream_moe
