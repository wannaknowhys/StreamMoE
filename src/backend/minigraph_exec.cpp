#include "backend/minigraph_exec.h"
#include "backend/route_b_chain.h"
#include "backend/moe_backend.h"
#include "backend/mix_split.h"
#include "backend/scatter_plan.h"
#include "backend/tensor_io.h"
#include "backend/device_iface.h"
#include "common/logger.h"
#include "common/tsc.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef STREAM_MOE_TEMP
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <set>
#include <stdexcept>
#include <tuple>
#endif

#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif


namespace stream_moe {

static std::atomic<uint64_t> g_perf_layers{0}, g_perf_rounds{0}, g_perf_dev_rounds{0}, g_perf_cpu_rounds{0};
void stream_moe_exec_perf_snapshot(uint64_t* layers, uint64_t* rounds,
                                   uint64_t* dev_rounds, uint64_t* cpu_rounds) {
    if (layers)     *layers     = g_perf_layers.load(std::memory_order_relaxed);
    if (rounds)     *rounds     = g_perf_rounds.load(std::memory_order_relaxed);
    if (dev_rounds) *dev_rounds = g_perf_dev_rounds.load(std::memory_order_relaxed);
    if (cpu_rounds) *cpu_rounds = g_perf_cpu_rounds.load(std::memory_order_relaxed);
}


namespace {

#ifdef STREAM_MOE_TEMP
// Accumulating wall-clock timer (STREAM_MOE_TMR=1), one line per bucket at exit.
struct tmr_acc_t {
    const char * name; double ms = 0; long n = 0;
    ~tmr_acc_t() { if (std::getenv("STREAM_MOE_TMR")) fprintf(stderr, "[TMR] %s total=%.1f ms n=%ld avg=%.3f ms\n", name, ms, n, n ? ms / n : 0.0); }
};

// Scope guard for tmr_acc_t (same output as the inline guards).
struct tmr_scope_guard_t {
    tmr_acc_t & a;
    std::chrono::steady_clock::time_point t0;
    tmr_scope_guard_t(tmr_acc_t & a_) : a(a_), t0(std::chrono::steady_clock::now()) {}
    ~tmr_scope_guard_t() {
        a.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        a.n++;
    }
};

// Current ubatch token count, set by the top-level executor so per-stage timers
// can split decode (n_t == 1) from prefill.
static thread_local int64_t g_ubatch_nt = 0;
#endif

// "blk.N.ffn_gate_exps.weight" -> N and branch ("ffn_gate_exps.weight" etc.)
struct parsed_node_t {
    uint32_t layer = 0;
    bool     down  = false;
    bool     ok    = false;
};

// Read an ids element honoring the tensor's real row stride. The routing ids
// tensor is NOT guaranteed contiguous: hash layers (L0-2) are compact, but
// argsort layers (L3+) use a large nb[1] (e.g. 1024 bytes) with sparse rows.
#define MOE_ID_AT(ids, t, k) \
    (*(const int32_t*)((const char*)(ids)->data + (size_t)(t) * (ids)->nb[1] + (size_t)(k) * (ids)->nb[0]))

// Fast host-pinned staging buffer for device transfers (H2D / D2H / D2D / control-plane).
// Keeps one grow-only pinned buffer per device so alternating transfers across
// multiple GPUs never free/reallocate pinned staging memory between layers.
struct pinned_staging_t {
    struct entry_t {
        ggml_backend_buffer_t buf  = nullptr;
        size_t                size = 0;
    };
    std::unordered_map<ggml_backend_dev_t, entry_t> entries_;

    // Process-lifetime cache: skip ~pinned_staging_t() buffer frees so Windows
    // DllMain teardown after dynamic backend plugins (ggml-cuda.dll / cudart)
    // detach does not hit cudaFreeHost -> cudaErrorCudartUnloading -> GGML_ABORT.
    // Runtime growth in ensure() still frees the replaced buffer.

    void * ensure(ggml_backend_dev_t d, size_t needed) {
        if (!d || needed == 0) return nullptr;
        entry_t & e = entries_[d];
        if (needed <= e.size && e.buf) {
            return ggml_backend_buffer_get_base(e.buf);
        }
        if (e.buf) {
            ggml_backend_buffer_free(e.buf);
            e.buf = nullptr;
            e.size = 0;
        }
        ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(d);
        if (!host_buft) return nullptr;
        const size_t alloc_sz = ((needed + 65535u) / 65536u) * 65536u;
        e.buf = ggml_backend_buft_alloc_buffer(host_buft, alloc_sz);
        if (!e.buf) return nullptr;
        e.size = alloc_sz;
        return ggml_backend_buffer_get_base(e.buf);
    }
};

static pinned_staging_t g_pinned_control;
static pinned_staging_t g_pinned_ids_prefetch; // async next-layer routing ids D2H prefetch
static pinned_staging_t g_pinned_h2d;         // dispatch_relay_batch H2D only
static pinned_staging_t g_pinned_stage_h2d;   // t.stage_host_buf / flush_stage_host only
static pinned_staging_t g_pinned_scratch_h2d; // Phase 2 decode scratch-slot DMA only
static pinned_staging_t g_pinned_fold_h2d;    // P3-A mixed-layer CPU acc_d -> moe_out H2D only
static pinned_staging_t g_pinned_d2h;
static pinned_staging_t g_pinned_cpu_leaf_d2h; // CPU-round device-source leaf D2H (cur/probs)
static pinned_staging_t g_pinned_d2d;
static std::vector<uint8_t> g_d2d_fallback_buf;

// Fixed-size zeroed pinned host buffer per device for async decode zeroing
// (avoids ggml_backend_tensor_memset hard syncs on cudaStreamPerThread).
struct pinned_zero_t {
    struct entry_t {
        ggml_backend_buffer_t buf  = nullptr;
        size_t                size = 0;
    };
    std::unordered_map<ggml_backend_dev_t, entry_t> entries_;

    const void * get(ggml_backend_dev_t d, size_t needed) {
        if (!d || needed == 0 || needed > 256u * 1024u) return nullptr;
        entry_t & e = entries_[d];
        if (e.buf && needed <= e.size) return ggml_backend_buffer_get_base(e.buf);
        ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(d);
        if (!host_buft) return nullptr;
        const size_t alloc_sz = 256u * 1024u; // fixed 256 KiB cap -> never frees in-use buffer
        ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(host_buft, alloc_sz);
        if (!b) return nullptr;
        void * ptr = ggml_backend_buffer_get_base(b);
        std::memset(ptr, 0, alloc_sz);
        e.buf  = b;
        e.size = alloc_sz;
        return ptr;
    }
};
static pinned_zero_t g_pinned_zero;

static inline ggml_backend_dev_t tensor_device(const ggml_tensor * t) {
    if (!t) return nullptr;
    ggml_backend_buffer_t buf = tensor_resolve_buffer(t);
    if (!buf) return nullptr;
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
    return buft ? ggml_backend_buft_get_device(buft) : nullptr;
}

static inline bool tensor_is_host_mem(const ggml_tensor * t) {
    if (!t) return true;
    ggml_backend_buffer_t buf = tensor_resolve_buffer(t);
    if (!buf) return true;
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
    return !buft || ggml_backend_buft_is_host(buft);
}

static inline ggml_backend_t backend_for_device(ggml_backend_dev_t dev) {
    const char * nm = dev ? ggml_backend_dev_name(dev) : nullptr;
    return nm ? route_b_device_backend(nm) : nullptr;
}

static void * ensure_d2d_bounce(ggml_backend_dev_t d1, ggml_backend_dev_t d2, size_t needed) {
    auto is_cuda = [](ggml_backend_dev_t d) {
        const char * nm = d ? ggml_backend_dev_name(d) : nullptr;
        return nm && std::strncmp(nm, "CUDA", 4) == 0;
    };
    ggml_backend_dev_t first  = is_cuda(d2) && !is_cuda(d1) ? d2 : d1;
    ggml_backend_dev_t second = (first == d1) ? d2 : d1;
    if (void * p = g_pinned_d2d.ensure(first, needed)) return p;
    if (second && second != first) {
        if (void * p = g_pinned_d2d.ensure(second, needed)) return p;
    }
    if (g_d2d_fallback_buf.size() < needed) g_d2d_fallback_buf.resize(needed);
    return g_d2d_fallback_buf.data();
}

// Universal O(N) tensor transfer across any backend pair and contiguous reshaped
// views:
//   1. Same-backend / P2P fast path via ggml_backend_buffer_copy_tensor when
//      layouts match.
//   2. Contiguous equal-byte bounce through persistent pinned host memory for
//      cross-vendor (e.g. CUDA<->Vulkan) or reshaped contiguous views (e.g.
//      [d, nt] <-> [d, 1, nt]).
//   3. Contiguous-row 2D strided bounce when 2D row layout matches.
static void copy_tensor_d2d(const ggml_tensor * src, ggml_tensor * dst) {
    if (!src || !dst || src == dst) return;
    const size_t nbytes = ggml_nbytes(src);
    if (nbytes == 0) return;

    ggml_backend_buffer_t src_buf = tensor_resolve_buffer(src);
    ggml_backend_buffer_t dst_buf = tensor_resolve_buffer(dst);

    if (src_buf && dst_buf && ggml_are_same_layout(src, dst) &&
        ggml_backend_buffer_copy_tensor(src, dst)) {
        return;
    }

    ggml_backend_dev_t src_dev = tensor_device(src);
    ggml_backend_dev_t dst_dev = tensor_device(dst);
    ggml_backend_t src_be = (!tensor_is_host_mem(src)) ? backend_for_device(src_dev) : nullptr;
    ggml_backend_t dst_be = (!tensor_is_host_mem(dst)) ? backend_for_device(dst_dev) : nullptr;

    if (ggml_is_contiguous(src) && ggml_is_contiguous(dst) && nbytes == ggml_nbytes(dst)) {
        void * bounce = ensure_d2d_bounce(src_dev, dst_dev, nbytes);
        if (src_be) {
            ggml_backend_tensor_get_async(src_be, src, bounce, 0, nbytes);
            ggml_backend_synchronize(src_be);
        } else {
            tensor_read_host(src, bounce, 0, nbytes);
        }
        if (dst_be) {
            ggml_backend_tensor_set_async(dst_be, dst, bounce, 0, nbytes);
            ggml_backend_synchronize(dst_be);
        } else {
            tensor_write_host(dst, bounce, 0, nbytes);
        }
        return;
    }

    const size_t row_bytes = ggml_row_size(src->type, src->ne[0]);
    if (src->type == dst->type &&
        src->ne[0] == dst->ne[0] && src->ne[1] == dst->ne[1] &&
        src->ne[2] == 1 && dst->ne[2] == 1 &&
        src->ne[3] == 1 && dst->ne[3] == 1 &&
        src->nb[0] == ggml_type_size(src->type) &&
        dst->nb[0] == ggml_type_size(dst->type) &&
        src_buf && dst_buf) {
        const size_t n_rows = static_cast<size_t>(src->ne[1]);
        const size_t packed = row_bytes * n_rows;
        void * bounce = ensure_d2d_bounce(src_dev, dst_dev, packed);
        ggml_backend_tensor_get_2d(src, bounce, 0, row_bytes, n_rows, src->nb[1], row_bytes);
        ggml_backend_tensor_set_2d(dst, bounce, 0, row_bytes, n_rows, dst->nb[1], row_bytes);
        return;
    }

    std::fprintf(stderr,
                 "[stream_moe] copy_tensor_d2d: incompatible layouts "
                 "src='%s'(type=%d ne=[%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu] bytes=%zu) "
                 "dst='%s'(type=%d ne=[%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu] bytes=%zu)\n",
                 src->name, (int) src->type,
                 (long long) src->ne[0], (long long) src->ne[1], (long long) src->ne[2], (long long) src->ne[3],
                 src->nb[0], src->nb[1], src->nb[2], src->nb[3], nbytes,
                 dst->name, (int) dst->type,
                 (long long) dst->ne[0], (long long) dst->ne[1], (long long) dst->ne[2], (long long) dst->ne[3],
                 dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3], ggml_nbytes(dst));
    GGML_ABORT("copy_tensor_d2d: incompatible non-contiguous tensor layouts");
}

// Host image of a tensor for host-side inspection (iron rule): returns t->data
// when host-resident, else a backend-agnostic copy in `buf`. Never dereference
// t->data directly - the tensor may live on a device backend.
struct ids_prefetch_state_t {
    const ggml_tensor * tensor   = nullptr;
    const void *        data     = nullptr;
    size_t              nbytes   = 0;
    void *              host_ptr = nullptr;
    bool                synced   = false;

    void reset() {
        tensor   = nullptr;
        data     = nullptr;
        nbytes   = 0;
        host_ptr = nullptr;
        synced   = false;
    }
};

static thread_local ids_prefetch_state_t tl_ids_prefetch;

// Enqueue async D2H of next_layer routing ids onto `be` right before the
// layer-end ggml_backend_synchronize(be), eliminating a separate D2H roundtrip
// and second stream synchronize at the start of next_layer.
static bool prefetch_next_layer_ids_async(ggml_backend_t be, int32_t next_layer) {
    tl_ids_prefetch.reset();
    if (!be || next_layer < 0) return false;
    const moe_layer_exec_t * ex_next = moe_chain_layer_exec(next_layer);
    if (!ex_next || ex_next->compute.empty()) return false;

    const ggml_tensor * next_ids = nullptr;
    for (const auto * cn : ex_next->compute) {
        if (cn && cn->op == GGML_OP_MUL_MAT_ID && cn->src[2]) {
            next_ids = cn->src[2];
            break;
        }
    }
    if (!next_ids || !next_ids->data || !next_ids->buffer) return false;
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(next_ids->buffer);
    if (ggml_backend_buft_is_host(buft)) return false;

    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    const char * dev_name = dev ? ggml_backend_dev_name(dev) : nullptr;
    ggml_backend_t ids_be = dev_name ? route_b_device_backend(dev_name) : nullptr;
    if (ids_be != be) return false;

    const size_t nbytes = ggml_nbytes(next_ids);
    if (nbytes == 0) return false;
    void * p_stage = g_pinned_ids_prefetch.ensure(dev, nbytes);
    if (!p_stage) return false;

    ggml_backend_tensor_get_async(be, next_ids, p_stage, 0, nbytes);
    tl_ids_prefetch.tensor   = next_ids;
    tl_ids_prefetch.data     = next_ids->data;
    tl_ids_prefetch.nbytes   = nbytes;
    tl_ids_prefetch.host_ptr = p_stage;
    tl_ids_prefetch.synced   = false;
    return true;
}

static inline void mark_next_layer_ids_prefetch_synced() {
    if (tl_ids_prefetch.tensor && tl_ids_prefetch.host_ptr) {
        tl_ids_prefetch.synced = true;
    }
}

static const uint8_t * host_image(const ggml_tensor * t, std::vector<uint8_t> & buf) {
    if (!t->buffer || ggml_backend_buft_is_host(ggml_backend_buffer_get_type(t->buffer))) {
        tl_ids_prefetch.reset();
        return static_cast<const uint8_t *>(t->data);
    }
    const size_t nbytes = ggml_nbytes(t);
    buf.resize(nbytes);

    if (tl_ids_prefetch.synced &&
        tl_ids_prefetch.tensor == t &&
        tl_ids_prefetch.data == t->data &&
        tl_ids_prefetch.nbytes == nbytes &&
        tl_ids_prefetch.host_ptr != nullptr) {
        std::memcpy(buf.data(), tl_ids_prefetch.host_ptr, nbytes);
        tl_ids_prefetch.reset();
        return buf.data();
    }
    tl_ids_prefetch.reset();

    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    void * p_stage = dev ? g_pinned_control.ensure(dev, nbytes) : nullptr;
    const char * dev_name = dev ? ggml_backend_dev_name(dev) : nullptr;
    ggml_backend_t be = dev_name ? route_b_device_backend(dev_name) : nullptr;

    if (p_stage && be) {
        ggml_backend_tensor_get_async(be, t, p_stage, 0, nbytes);
        ggml_backend_synchronize(be);
        std::memcpy(buf.data(), p_stage, nbytes);
    } else {
        tensor_read_host(t, buf.data(), 0, nbytes);
    }
    return buf.data();
}

// Read an ids element from a host byte image honoring the tensor's row stride.
static inline int32_t moe_id_at(const uint8_t * base, const ggml_tensor * ids, int t, int k) {
    return *(const int32_t *)(base + (size_t) t * ids->nb[1] + (size_t) k * ids->nb[0]);
}

parsed_node_t parse_weight_name(const char* name) {
    parsed_node_t r;
    if (!name) return r;
    std::string s(name);
    const std::string prefix = "blk.";
    if (s.rfind(prefix, 0) != 0) return r;
    size_t p = s.find('.', prefix.size());
    if (p == std::string::npos) return r;
    try { r.layer = static_cast<uint32_t>(std::stoul(s.substr(prefix.size(), p - prefix.size()))); }
    catch (...) { return r; }
    std::string branch = s.substr(p + 1);
    r.down = branch.rfind("ffn_down_exps", 0) == 0;
    r.ok = true;
    return r;
}

struct keyed_expert_t {
    uint32_t layer, expert;
};

} // namespace

static bool is_view_op(const ggml_tensor * n) {
    return n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_TRANSPOSE ||
           n->op == GGML_OP_PERMUTE || n->op == GGML_OP_CONT;
}

// Pure aliases (no data movement): they share the producer's buffer, so a clone
// graph may skip them and let consumers read the aliased producer directly.
// CONT is NOT an alias - it is a real contiguous copy with its own buffer
// (ggml_cont -> ggml_dup_tensor) and must be executed like any compute node.
static bool is_alias_op(const ggml_tensor * n) {
    return n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE ||
           n->op == GGML_OP_TRANSPOSE || n->op == GGML_OP_PERMUTE;
}

// Whole-layer ownership (docs/LAYER_EXECUTOR_DESIGN.md 4.4): run the dense
// head/tail as a subgraph of the ORIGINAL main-graph nodes (no clone). The node
// list is in graph order (capture order) and need not be contiguous in the main
// graph - the MoE closure interleaves with the dense head, so a plain
// ggml_graph_view range is not usable. The CPU backend only reads
// nodes/n_nodes when planning (ggml_graph_plan), so a hand-assembled cgraph over
// the original tensors is valid; their data/buffer/view are the arena ones set
// by layout_arena. Views are skipped (their data follows the producer).
#ifdef STREAM_MOE_TEMP
static int32_t live_dump_layer() {
    const char * value = std::getenv("STREAM_MOE_TMP_LIVE_DUMP_LAYER");
    if (!value) return -1;
    if (!*value) throw std::runtime_error("STREAM_MOE_TMP_LIVE_DUMP_LAYER must be a nonnegative int32");
    int32_t layer = 0;
    for (const char * p = value; *p; ++p) {
        if (*p < '0' || *p > '9' || layer > (std::numeric_limits<int32_t>::max() - (*p - '0')) / 10) {
            throw std::runtime_error("STREAM_MOE_TMP_LIVE_DUMP_LAYER must be a nonnegative int32");
        }
        layer = layer * 10 + (*p - '0');
    }
    return layer;
}

static bool live_dump_once_take(int32_t layer, const char * stage, ggml_backend_t backend) {
    const char * once = std::getenv("STREAM_MOE_TMP_LIVE_DUMP_ONCE");
    if (!once || std::strcmp(once, "1") != 0) return true;
    static std::mutex mutex;
    static std::set<std::tuple<int32_t, std::string, uintptr_t>> seen;
    const std::lock_guard<std::mutex> lock(mutex);
    return seen.emplace(layer, stage, reinterpret_cast<uintptr_t>(backend)).second;
}

static std::filesystem::path live_dump_call_dir(const std::filesystem::path & root, uint64_t & call) {
    static std::mutex mutex;
    static std::filesystem::path session_root, session;
    static uint64_t next_call = 0;
    const std::lock_guard<std::mutex> lock(mutex);
    if (session.empty()) {
        std::filesystem::create_directories(root);
        const std::string prefix = "live_session_" + std::to_string(std::chrono::system_clock::now().time_since_epoch().count());
        for (uint64_t attempt = 0;; ++attempt) {
            const auto candidate = root / (prefix + "_" + std::to_string(attempt));
            if (std::filesystem::create_directory(candidate)) {
                session_root = root;
                session = candidate;
                break;
            }
            if (attempt == std::numeric_limits<uint64_t>::max()) throw std::runtime_error("LIVE_DUMP session id exhausted");
        }
    } else if (session_root != root) {
        throw std::runtime_error("STREAM_MOE_TMP_BIN_DIR changed during LIVE_DUMP session");
    }
    if (next_call == std::numeric_limits<uint64_t>::max()) throw std::runtime_error("LIVE_DUMP call id exhausted");
    call = ++next_call;
    const auto dir = session / ("call_" + std::to_string(call));
    if (!std::filesystem::create_directory(dir)) throw std::runtime_error("LIVE_DUMP call directory already exists");
    return dir;
}

static void live_dump_one(const std::filesystem::path & dir, uint64_t call, size_t index, int slot,
                          int32_t layer, const char * stage, int build, ggml_backend_t backend,
                          const ggml_tensor * node, const ggml_tensor * t, std::vector<char> & chunk,
                          std::string & active_path) {
    const std::string stem = "node_" + std::to_string(index) + (slot < 0 ? "_out" : "_src_" + std::to_string(slot));
    const auto bin_path = dir / (stem + ".bin");
    active_path = bin_path.u8string();
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] < 0) throw std::runtime_error("LIVE_DUMP negative tensor dimension");
    }
    const size_t bytes = ggml_nbytes(t);
    const auto buffer = t->view_src ? t->view_src->buffer : t->buffer;
    if (bytes && (!t->data || !buffer || !buffer->iface.get_tensor)) {
        throw std::runtime_error("LIVE_DUMP nonempty tensor has no readable data/buffer");
    }
    std::ofstream bin;
    bin.exceptions(std::ios::failbit | std::ios::badbit);
    bin.open(bin_path, std::ios::binary | std::ios::out | std::ios::trunc);
    for (size_t offset = 0; offset < bytes;) {
        const size_t count = std::min(chunk.size(), bytes - offset);
        tensor_read_host(t, chunk.data(), offset, count);
        bin.write(chunk.data(), static_cast<std::streamsize>(count));
        offset += count;
    }
    bin.close();
    const auto meta_path = dir / (stem + ".meta");
    active_path = meta_path.u8string();
    std::ofstream meta;
    meta.exceptions(std::ios::failbit | std::ios::badbit);
    meta.imbue(std::locale::classic());
    meta.open(meta_path, std::ios::binary | std::ios::out | std::ios::trunc);
    meta << "call " << call << "\nindex " << index << "\nslot " << slot
         << "\nphase " << std::quoted(slot < 0 ? "after" : "before")
         << "\nlayer " << layer << "\nstage " << std::quoted(stage) << "\nbuild " << build
         << "\nbackend " << std::quoted(ggml_backend_name(backend))
         << "\nnode_address " << static_cast<const void *>(node) << "\nnode_name " << std::quoted(node->name)
         << "\nname " << std::quoted(t->name) << "\ntype " << static_cast<int>(t->type)
         << ' ' << std::quoted(ggml_type_name(t->type)) << "\nop " << static_cast<int>(t->op)
         << ' ' << std::quoted(ggml_op_name(t->op)) << "\nne";
    for (int d = 0; d < GGML_MAX_DIMS; ++d) meta << ' ' << t->ne[d];
    meta << "\nnb";
    for (int d = 0; d < GGML_MAX_DIMS; ++d) meta << ' ' << t->nb[d];
    meta << "\nop_params";
    for (int32_t param : t->op_params) meta << ' ' << param;
    meta << "\nnbytes " << bytes << "\ntensor_address " << static_cast<const void *>(t)
         << "\nbuffer_address " << static_cast<const void *>(t->buffer)
         << "\nread_buffer_address " << static_cast<const void *>(buffer)
         << "\nbuffer_name " << std::quoted(buffer ? ggml_backend_buffer_name(buffer) : "none")
         << "\ndata " << t->data << "\nview_src " << static_cast<const void *>(t->view_src)
         << "\nview_offs " << t->view_offs << '\n';
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        const auto * src = t->src[s];
        meta << "src " << s << ' ' << static_cast<const void *>(src) << ' '
             << std::quoted(src ? src->name : "") << '\n';
    }
    meta.close();
}
#endif

static void fix_view_buffers(ggml_cgraph * gf);

// True when `nd` is a pure alias/view op whose root storage lives on `be`.
// Keeping device-local view/reshape/transpose/permute nodes in subgraphs preserves
// upstream op patterns (e.g. topk_moe, rope + view + set_rows) and exact consumer
// counts while excluding MoE-closure alias views whose root buffer is null or host.
static bool is_backend_local_alias(const ggml_tensor * nd, ggml_backend_t be) {
    if (!nd || !nd->data) return false;
    const ggml_tensor * r = nd;
    while (r && r->view_src) r = r->view_src;
    if (!r || !r->data || !r->buffer) return false;
    if (!be) return true;
    ggml_backend_dev_t bdev = ggml_backend_get_device(be);
    if (!bdev) return true;
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(r->buffer);
    if (!buft) return false;
    if (ggml_backend_dev_type(bdev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        return ggml_backend_buft_is_host(buft);
    }
    return ggml_backend_buft_get_device(buft) == bdev;
}

// Seed ggml visited_hash_set and use_counts for subgraphs assembled without
// ggml_build_forward_expand so backend fusion passes (ggml_can_fuse*) can match.
// An official main-graph node keeps its whole-graph consumer count only when
// every consumer is present in `g`; otherwise it receives a non-matching sentinel
// so its intermediate buffer is still materialized for external consumers/relays.
static void seed_fusion_use_counts(ggml_cgraph * g) {
    if (!g || g->n_nodes <= 0) return;
    constexpr int32_t kNoFuseUses = 1 << 20;
    struct local_use_map_t {
        struct slot_t {
            const ggml_tensor * key = nullptr;
            int32_t             val = 0;
            uint32_t            gen = 0;
        };
        std::vector<slot_t> slots;
        uint32_t            gen  = 0;
        size_t              mask = 0;

        static size_t hash_ptr(const ggml_tensor * p) noexcept {
            uintptr_t x = reinterpret_cast<uintptr_t>(p);
            x ^= x >> 33;
            x *= 0xff51afd7ed558ccdULL;
            x ^= x >> 33;
            return static_cast<size_t>(x);
        }

        void reset(size_t max_distinct) {
            size_t need = 256u;
            while (need <= max_distinct) need <<= 1u;
            if (slots.size() < need) {
                slots.assign(need, slot_t{});
                mask = need - 1u;
                gen = 1u;
                return;
            }
            ++gen;
            if (gen == 0u) {
                for (auto & s : slots) s.gen = 0u;
                gen = 1u;
            }
        }

        void inc(const ggml_tensor * key) noexcept {
            size_t idx = hash_ptr(key) & mask;
            for (;;) {
                slot_t & s = slots[idx];
                if (s.gen != gen) {
                    s.key = key;
                    s.val = 1;
                    s.gen = gen;
                    return;
                }
                if (s.key == key) {
                    ++s.val;
                    return;
                }
                idx = (idx + 1u) & mask;
            }
        }

        int32_t get(const ggml_tensor * key) const noexcept {
            size_t idx = hash_ptr(key) & mask;
            for (;;) {
                const slot_t & s = slots[idx];
                if (s.gen != gen) return 0;
                if (s.key == key) return s.val;
                idx = (idx + 1u) & mask;
            }
        }
    };
    static thread_local local_use_map_t tl_local;
    tl_local.reset(static_cast<size_t>(g->n_nodes) * (GGML_MAX_SRC + 1u));
    for (int i = 0; i < g->n_nodes; ++i) {
        const ggml_tensor * nd = g->nodes[i];
        if (!nd) continue;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (const ggml_tensor * src = nd->src[s]) {
                tl_local.inc(src);
            }
        }
    }
    for (int i = 0; i < g->n_nodes; ++i) {
        ggml_tensor * nd = g->nodes[i];
        if (!nd) continue;
        const int32_t global = route_b_global_use_count(nd);
        size_t h = ggml_hash_find(&g->visited_hash_set, nd);
        const bool present = (h != GGML_HASHSET_FULL) && ggml_bitset_get(g->visited_hash_set.used, h);
        const int32_t local = tl_local.get(nd);
        if (global >= 0) {
            if (!present) {
                h = ggml_hash_find_or_insert(&g->visited_hash_set, nd);
                if (h == GGML_HASHSET_FULL) continue;
            }
            g->use_counts[h] = (local == global) ? global : kNoFuseUses;
        } else if (!present) {
            h = ggml_hash_find_or_insert(&g->visited_hash_set, nd);
            if (h == GGML_HASHSET_FULL) continue;
            g->use_counts[h] = local;
        }
    }
    // Safety net for unfenced backend fusions (e.g. ssm_conv+silu, rms_norm+mul,
    // norm+mul, unary+mul, softcap in ggml-cuda/fusion.cu) that do not call
    // ggml_cuda_check_fusion_memory_ranges: if a short-horizon consumer writes
    // into a byte range overlapping an external input of an earlier node, pin
    // the intermediate node(s) so fusion is suppressed rather than clobbering.
    auto tensor_range = [](const ggml_tensor * t, uintptr_t & lo, uintptr_t & hi) -> bool {
        if (!t || !t->data || !t->buffer) return false;
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
        if (!buft) return false;
        const size_t sz = ggml_backend_buft_get_alloc_size(buft, t);
        if (sz == 0) return false;
        lo = reinterpret_cast<uintptr_t>(t->data);
        hi = lo + sz;
        return hi > lo;
    };
    auto pin_node = [&](const ggml_tensor * t) {
        if (!t) return;
        const size_t h = ggml_hash_find(&g->visited_hash_set, t);
        if (h != GGML_HASHSET_FULL && ggml_bitset_get(g->visited_hash_set.used, h)) {
            g->use_counts[h] = kNoFuseUses;
        }
    };
    for (int i = 0; i < g->n_nodes; ++i) {
        const ggml_tensor * n0 = g->nodes[i];
        if (!n0) continue;
        if (n0->op != GGML_OP_SSM_CONV && n0->op != GGML_OP_RMS_NORM &&
            n0->op != GGML_OP_NORM && n0->op != GGML_OP_UNARY && n0->op != GGML_OP_SCALE) {
            continue;
        }
        const int j_max = std::min(g->n_nodes - 1, i + 2);
        for (int j = i + 1; j <= j_max; ++j) {
            const ggml_tensor * dst = g->nodes[j];
            if (!dst || dst->view_src || is_alias_op(dst)) continue;
            uintptr_t d0 = 0, d1 = 0;
            if (!tensor_range(dst, d0, d1)) continue;
            bool overlaps = false;
            for (int k = i; k < j && !overlaps; ++k) {
                const ggml_tensor * nk = g->nodes[k];
                if (!nk) continue;
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    const ggml_tensor * src = nk->src[s];
                    if (!src || src->op == GGML_OP_NONE) continue;
                    bool internal = false;
                    for (int m = i; m < j; ++m) {
                        if (g->nodes[m] == src) { internal = true; break; }
                    }
                    if (internal) continue;
                    uintptr_t s0 = 0, s1 = 0;
                    if (tensor_range(src, s0, s1) && d0 < s1 && s0 < d1) {
                        overlaps = true;
                        break;
                    }
                }
            }
            if (overlaps) {
                for (int k = i; k < j; ++k) pin_node(g->nodes[k]);
            }
        }
    }
}

static enum ggml_status run_dense_subgraph(ggml_context * ctx, ggml_backend_t backend,
                                           const std::vector<ggml_tensor*> & list,
                                           [[maybe_unused]] int32_t layer, [[maybe_unused]] const char * stage) {
    if (!backend) return GGML_STATUS_FAILED;
    for (const auto * nd : list) {
        if (!nd || is_alias_op(nd) || nd->op == GGML_OP_NONE) continue;
        if (!ggml_backend_supports_op(backend, nd)) {
            LOG_ERROR("stream_moe: device " << ggml_backend_name(backend) << " does not support "
                      << nd->name << " (" << ggml_op_name(nd->op) << "); no CPU fallback");
            return GGML_STATUS_FAILED;
        }
    }
#ifdef STREAM_MOE_TEMP
    if (std::getenv("STREAM_MOE_TMP_LIVE_DUMP") || std::getenv("STREAM_MOE_TMP_SUBGRAPH_ONE")) {
        uint64_t call = 0;
        size_t index = 0;
        int slot = -1;
        std::string active_path;
        try {
            const char * env_dir = std::getenv("STREAM_MOE_TMP_BIN_DIR");
            if (!env_dir || !*env_dir) throw std::runtime_error("LIVE_DUMP/SUBGRAPH_ONE requires STREAM_MOE_TMP_BIN_DIR");
            const int32_t selected_layer = live_dump_layer();
            const auto root = std::filesystem::absolute(std::filesystem::u8path(env_dir)).lexically_normal();
            active_path = root.u8string();
            if ((selected_layer < 0 || layer == selected_layer) && live_dump_once_take(layer, stage, backend)) {
                const auto dir = live_dump_call_dir(root, call);
                active_path = dir.u8string();
                std::vector<char> chunk(1024 * 1024);
                ggml_cgraph * one = ggml_new_graph_custom(ctx, 4, false);
                if (!one) throw std::runtime_error("LIVE_DUMP single-node graph allocation failed");
                const int build = route_b_build_id();
                for (; index < list.size(); ++index) {
                    ggml_tensor * nd = list[index];
                    if (!nd || is_alias_op(nd)) continue;
                    slot = -1;
                    ggml_backend_synchronize(backend);
                    for (slot = 0; slot < GGML_MAX_SRC; ++slot) {
                        if (nd->src[slot]) live_dump_one(dir, call, index, slot, layer, stage, build, backend,
                                                        nd, nd->src[slot], chunk, active_path);
                    }
                    slot = -1;
                    active_path = (dir / ("node_" + std::to_string(index) + "_out.bin")).u8string();
                    const auto output_buffer = nd->view_src ? nd->view_src->buffer : nd->buffer;
                    if (ggml_nbytes(nd) && (!nd->data || !output_buffer || !output_buffer->iface.get_tensor)) {
                        throw std::runtime_error("LIVE_DUMP nonempty output has no readable data/buffer");
                    }
                    ggml_graph_clear(one);
                    one->nodes[one->n_nodes++] = nd;
                    const auto status = ggml_backend_graph_compute(backend, one);
                    if (status != GGML_STATUS_SUCCESS) {
                        throw std::runtime_error("LIVE_DUMP node compute failed, status=" + std::to_string(static_cast<int>(status)));
                    }
                    ggml_backend_synchronize(backend);
                    live_dump_one(dir, call, index, slot, layer, stage, build, backend, nd, nd, chunk, active_path);
                }
                return GGML_STATUS_SUCCESS;
            }
        } catch (const std::exception & e) {
            fprintf(stderr, "[live-dump] FAILED layer=%d stage=%s call=%llu index=%zu slot=%d path=%s: %s\n",
                    layer, stage, (unsigned long long) call, index, slot, active_path.c_str(), e.what());
            return GGML_STATUS_FAILED;
        } catch (...) {
            fprintf(stderr, "[live-dump] FAILED layer=%d stage=%s call=%llu index=%zu slot=%d path=%s: unknown exception\n",
                    layer, stage, (unsigned long long) call, index, slot, active_path.c_str());
            return GGML_STATUS_FAILED;
        }
    }
#endif
    if (list.empty()) return GGML_STATUS_SUCCESS;
    std::vector<ggml_tensor*> nodes;
    nodes.reserve(list.size());
    bool has_compute = false;
    for (ggml_tensor * nd : list) {
        if (!nd || !nd->data || nd->op == GGML_OP_NONE) continue;
        if (is_alias_op(nd)) {
            if (!is_backend_local_alias(nd, backend)) continue;
        } else {
            has_compute = true;
        }
        nodes.push_back(nd);
    }
    if (!has_compute || nodes.empty()) return GGML_STATUS_SUCCESS;
#ifdef STREAM_MOE_TEMP
    const char * tr = std::getenv("STREAM_MOE_TMP_TRACE_NODE");
    if (tr && *tr) {
        for (ggml_tensor * nd : nodes) {
            if (!nd->name || std::strcmp(nd->name, tr) != 0) continue;
            fprintf(stderr, "[trace] '%s' op=%s data=%p\n", nd->name, ggml_op_name(nd->op), nd->data);
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = nd->src[s];
                if (!src) continue;
                double v0 = 0.0;
                if (src->data) {
                    if (src->type == GGML_TYPE_F32) v0 = *(const float *) src->data;
                    else if (src->type == GGML_TYPE_I32) v0 = (double) *(const int32_t *) src->data;
                }
                fprintf(stderr, "[trace]   src[%d] '%s' op=%s type=%s ne=[%lld,%lld] data=%p v0=%.6g\n",
                        s, src->name ? src->name : "?", ggml_op_name(src->op),
                        ggml_type_name(src->type), (long long) src->ne[0], (long long) src->ne[1],
                        src->data, v0);
            }
        }
    }
#endif
    ggml_cgraph * g = ggml_new_graph_custom(ctx, nodes.size() + 8, false);
    if (!g) {
        LOG_ERROR("stream_moe: dense subgraph build failed");
        return GGML_STATUS_ALLOC_FAILED;
    }
    for (ggml_tensor * nd : nodes) g->nodes[g->n_nodes++] = nd;
    fix_view_buffers(g);
    seed_fusion_use_counts(g);
    return ggml_backend_graph_compute(backend, g);
}

struct relay_item_t {
    const ggml_tensor * src = nullptr;
    ggml_tensor *       dst = nullptr;
    size_t              nbytes = 0;
    size_t              offset = 0;
};

// Batched true asynchronous cross-device relay dispatch via host-pinned staging.
// Non-blocking vkCmdCopyBuffer / DMA commands are enqueued in a single pass per device,
// followed by a single synchronization call per device, eliminating serialization bubbles.
static void dispatch_relay_batch(const std::vector<const route_b_relay_t *> & batch, ggml_backend_t /*cpu*/,
                                 const std::string & skip_h2d_sync_dev = "") {
    if (batch.empty()) return;
#ifdef STREAM_MOE_TEMP
    static tmr_acc_t g_relay_dec{ "relay_dec" }, g_relay_pre{ "relay_pre" };
    tmr_scope_guard_t _relay_guard{ (g_ubatch_nt >= 1 && g_ubatch_nt <= 8) ? g_relay_dec : g_relay_pre };
#endif

    // Partition items by transfer direction (thread_local scratch avoids per-call allocs)
    struct relay_dev_group_t {
        ggml_backend_dev_t        dev = nullptr;
        std::vector<relay_item_t> items;
    };
    static thread_local std::vector<relay_item_t>      tl_h2h_items;
    static thread_local std::vector<relay_item_t>      tl_d2d_items;
    static thread_local std::vector<relay_dev_group_t> tl_h2d_groups;
    static thread_local std::vector<relay_dev_group_t> tl_d2h_groups;
    auto & h2h_items = tl_h2h_items;
    auto & d2d_items = tl_d2d_items;
    h2h_items.clear();
    d2d_items.clear();
    size_t n_h2d_groups = 0;
    size_t n_d2h_groups = 0;
    auto push_group = [](std::vector<relay_dev_group_t> & groups, size_t & n_used,
                         ggml_backend_dev_t dev, const relay_item_t & item) {
        for (size_t i = 0; i < n_used; ++i) {
            if (groups[i].dev == dev) {
                groups[i].items.push_back(item);
                return;
            }
        }
        if (n_used == groups.size()) {
            groups.emplace_back();
        }
        groups[n_used].dev = dev;
        groups[n_used].items.clear();
        groups[n_used].items.push_back(item);
        ++n_used;
    };

    for (const auto * r : batch) {
        if (!r || !r->src || !r->dst) continue;
        const size_t nb = ggml_nbytes(r->src);
        if (nb == 0) continue;

        const bool src_is_host = tensor_is_host_mem(r->src);
        const bool dst_is_host = tensor_is_host_mem(r->dst);
#ifdef STREAM_MOE_TEMP
        if (std::getenv("STREAM_MOE_TMP_RELAY_DBG") && nb > ggml_nbytes(r->dst)) {
            std::fprintf(stderr, "[relay OVF] layer=%d stage=%d src=%s src_nb=%zu dst=%s dst_nb=%zu dst_data=%p\n",
                         r->layer, r->stage, r->src->name ? r->src->name : "?", nb,
                         r->dst->name ? r->dst->name : "?", ggml_nbytes(r->dst), r->dst->data);
        }
#endif

        relay_item_t item{ r->src, r->dst, nb, 0 };

        if (src_is_host && dst_is_host) {
            h2h_items.push_back(item);
        } else if (!src_is_host && !dst_is_host) {
            d2d_items.push_back(item);
        } else if (src_is_host && !dst_is_host) {
            push_group(tl_h2d_groups, n_h2d_groups, tensor_device(r->dst), item);
        } else {
            // !src_is_host && dst_is_host
            push_group(tl_d2h_groups, n_d2h_groups, tensor_device(r->src), item);
        }
    }

    // 1. Host-to-Host transfers
    for (const auto & item : h2h_items) {
        if (tensor_resolve_buffer(item.src) && tensor_resolve_buffer(item.dst)) {
            copy_tensor_d2d(item.src, item.dst);
        } else if (tensor_resolve_buffer(item.dst) && item.src->data) {
            ggml_backend_tensor_set(item.dst, item.src->data, 0, item.nbytes);
        } else if (tensor_resolve_buffer(item.src) && item.dst->data) {
            ggml_backend_tensor_get(item.src, item.dst->data, 0, item.nbytes);
        } else if (item.src->data && item.dst->data) {
            tensor_write_host(item.dst, item.src->data, 0, item.nbytes);
        }
    }

    // 2. Device-to-Device transfers: native/P2P fast path when same backend &
    //    layout; otherwise batched pinned host D2H -> H2D bounce (O(N)).
    if (!d2d_items.empty()) {
        static thread_local std::vector<relay_item_t> tl_cross_items;
        static thread_local std::vector<relay_item_t> tl_fallback_items;
        auto & cross_items    = tl_cross_items;
        auto & fallback_items = tl_fallback_items;
        cross_items.clear();
        fallback_items.clear();
        size_t bounce_needed = 0;
        ggml_backend_dev_t cuda_dev = nullptr;
        ggml_backend_dev_t any_dev = nullptr;
        for (auto & item : d2d_items) {
            if (tensor_resolve_buffer(item.src) && tensor_resolve_buffer(item.dst) &&
                ggml_are_same_layout(item.src, item.dst) &&
                ggml_backend_buffer_copy_tensor(item.src, item.dst)) {
                continue;
            }
            if (ggml_is_contiguous(item.src) && ggml_is_contiguous(item.dst) &&
                item.nbytes == ggml_nbytes(item.dst)) {
                item.offset = bounce_needed;
                bounce_needed += ((item.nbytes + 255u) / 256u) * 256u;
                ggml_backend_dev_t sd = tensor_device(item.src);
                ggml_backend_dev_t dd = tensor_device(item.dst);
                if (!any_dev) any_dev = sd ? sd : dd;
                auto check_cuda = [&](ggml_backend_dev_t d) {
                    const char * nm = d ? ggml_backend_dev_name(d) : nullptr;
                    if (!cuda_dev && nm && std::strncmp(nm, "CUDA", 4) == 0) cuda_dev = d;
                };
                check_cuda(sd);
                check_cuda(dd);
                cross_items.push_back(item);
            } else {
                fallback_items.push_back(item);
            }
        }
        if (!cross_items.empty()) {
            void * p_bounce = ensure_d2d_bounce(cuda_dev ? cuda_dev : any_dev, any_dev, bounce_needed);
            static thread_local std::vector<ggml_backend_t> tl_src_bes;
            auto & src_bes = tl_src_bes;
            src_bes.clear();
            for (const auto & item : cross_items) {
                char * dst_ptr = static_cast<char *>(p_bounce) + item.offset;
                ggml_backend_t sbe = backend_for_device(tensor_device(item.src));
                if (sbe) {
                    ggml_backend_tensor_get_async(sbe, item.src, dst_ptr, 0, item.nbytes);
                    if (std::find(src_bes.begin(), src_bes.end(), sbe) == src_bes.end()) src_bes.push_back(sbe);
                } else {
                    tensor_read_host(item.src, dst_ptr, 0, item.nbytes);
                }
            }
            for (ggml_backend_t sbe : src_bes) {
                ggml_backend_synchronize(sbe);
            }
            static thread_local std::vector<ggml_backend_t> tl_dst_bes;
            auto & dst_bes = tl_dst_bes;
            dst_bes.clear();
            for (const auto & item : cross_items) {
                const char * src_ptr = static_cast<const char *>(p_bounce) + item.offset;
                ggml_backend_t dbe = backend_for_device(tensor_device(item.dst));
                if (dbe) {
                    ggml_backend_tensor_set_async(dbe, item.dst, src_ptr, 0, item.nbytes);
                    if (std::find(dst_bes.begin(), dst_bes.end(), dbe) == dst_bes.end()) dst_bes.push_back(dbe);
                } else {
                    tensor_write_host(item.dst, src_ptr, 0, item.nbytes);
                }
            }
            for (ggml_backend_t dbe : dst_bes) {
                ggml_backend_synchronize(dbe);
            }
        }
        for (const auto & item : fallback_items) {
            copy_tensor_d2d(item.src, item.dst);
        }
    }

    // 3. Host-to-Device (H2D) transfers via pinned staging
    for (size_t gi = 0; gi < n_h2d_groups; ++gi) {
        ggml_backend_dev_t dev = tl_h2d_groups[gi].dev;
        auto & items = tl_h2d_groups[gi].items;
        if (items.empty()) continue;

        const char * dev_name = dev ? ggml_backend_dev_name(dev) : nullptr;
        ggml_backend_t be = dev_name ? route_b_device_backend(dev_name) : nullptr;

        size_t needed = 0;
        for (auto & item : items) {
            item.offset = needed;
            needed += ((item.nbytes + 255) / 256) * 256;
        }

        void * p_stage = dev ? g_pinned_h2d.ensure(dev, needed) : nullptr;
        if (!p_stage || !be) {
            // Fallback: synchronous copy
            for (const auto & item : items) {
                if (tensor_resolve_buffer(item.src)) {
                    copy_tensor_d2d(item.src, item.dst);
                } else if (item.src->data) {
                    ggml_backend_tensor_set(item.dst, item.src->data, 0, item.nbytes);
                }
            }
        } else {
            // Pack into pinned staging buffer
            for (const auto & item : items) {
                char * stage_ptr = static_cast<char *>(p_stage) + item.offset;
                if (item.src->buffer) {
                    ggml_backend_tensor_get(item.src, stage_ptr, 0, item.nbytes);
                } else if (item.src->data) {
                    tensor_read_host(item.src, stage_ptr, 0, item.nbytes);
                }
            }
#ifdef STREAM_MOE_TEMP
            if (std::getenv("STREAM_MOE_TMP_RELAY_DBG")) {
                for (const auto & item : items) {
                    const char * nm = item.src->name ? item.src->name : "";
                    if (!std::strstr(nm, "ffn_moe_out")) continue;
                    float s0 = 0.0f;
                    tensor_read_host(item.src, &s0, 0, sizeof(float));
                    float st0 = 0.0f;
                    char * sp = static_cast<char *>(p_stage) + item.offset;
                    std::memcpy(&st0, sp, sizeof(float));
                    std::fprintf(stderr, "[relaydbg] src=%s s0=%.9g st0=%.9g nb=%zu src_data=%p stage=%p\n",
                                 nm, s0, st0, item.nbytes, item.src->data, (void *) sp);
                }
            }
#endif
#ifdef STREAM_MOE_TEMP
            // Sentinel ablations (STREAM_MOE_TMP_SENTINEL_MODE):
            //   full = pre-fill + per-item sync
            //   A    = no fill, one sync after the batch
            //   B    = no fill, one sync after the batch; Tier-2 incoming not skipped
            //   C    = pre-fill only, no post sync
            const char * _smode = std::getenv("STREAM_MOE_TMP_SENTINEL_MODE");
            const bool _s_fill = _smode && (std::strcmp(_smode, "full") == 0 || std::strcmp(_smode, "C") == 0);
            const bool _s_read = _smode && (std::strcmp(_smode, "full") == 0 || std::strcmp(_smode, "A") == 0 ||
                                            std::strcmp(_smode, "C") == 0);
            const bool _s_peritem = _smode && std::strcmp(_smode, "full") == 0;
            const bool _s_sync = _smode && (std::strcmp(_smode, "full") == 0 || std::strcmp(_smode, "A") == 0);
            if (_s_fill) {
                for (const auto & item : items) {
                    if (!item.dst || !item.dst->data || item.nbytes == 0) continue;
                    std::vector<uint8_t> pat(item.nbytes, 0xA5);
                    ggml_backend_tensor_set(item.dst, pat.data(), 0, item.nbytes);
                }
                ggml_backend_synchronize(be);
            }
#endif
            // Enqueue asynchronous transfers to device
            for (const auto & item : items) {
                char * stage_ptr = static_cast<char *>(p_stage) + item.offset;
                ggml_backend_tensor_set_async(be, item.dst, stage_ptr, 0, item.nbytes);
            }
#ifdef STREAM_MOE_TEMP
            if (_s_read) {
                if (_s_sync && !_s_peritem) ggml_backend_synchronize(be);
                for (const auto & item : items) {
                    if (!item.dst || !item.dst->data || item.nbytes == 0) continue;
                    if (_s_peritem) ggml_backend_synchronize(be);
                    std::vector<uint8_t> sv(item.nbytes, 0), dv(item.nbytes, 0);
                    tensor_read_host(item.src, sv.data(), 0, item.nbytes);
                    tensor_read_host(item.dst, dv.data(), 0, item.nbytes);
                    const bool landed = std::memcmp(sv.data(), dv.data(), item.nbytes) == 0;
                    const bool pat = item.nbytes >= 2 ? (dv[0] == 0xA5 && dv[1] == 0xA5)
                                                      : (item.nbytes == 1 && dv[0] == 0xA5);
                    std::fprintf(stderr, "[sentinel] %-22s nb=%zu landed=%d pattern=%d src0=%02x%02x dst0=%02x%02x dst_data=%p\n",
                                 item.src && item.src->name ? item.src->name : "?", item.nbytes,
                                 landed ? 1 : 0, pat ? 1 : 0,
                                 item.nbytes > 0 ? (unsigned) sv[0] : 0, item.nbytes > 1 ? (unsigned) sv[1] : 0,
                                 item.nbytes > 0 ? (unsigned) dv[0] : 0, item.nbytes > 1 ? (unsigned) dv[1] : 0,
                                 item.dst->data);
                }
            }
#endif
            // Synchronize device once for the batch unless the following segment computes on the same device
            if (dev_name && skip_h2d_sync_dev == dev_name) {
                // Next segment will compute on this backend and synchronize at completion
            } else {
                ggml_backend_synchronize(be);
            }
#ifdef STREAM_MOE_TEMP
            if (std::getenv("STREAM_MOE_TMP_RELAY_DBG")) {
                for (const auto & item : items) {
                    char * sp = static_cast<char *>(p_stage) + item.offset;
                    int32_t s_i = -1, t_i = -1, d_i = -1;
                    float s_f = 0.0f, t_f = 0.0f, d_f = 0.0f;
                    tensor_read_host(item.src, &s_i, 0, 4);
                    std::memcpy(&t_i, sp, 4);
                    tensor_read_host(item.dst, &d_i, 0, 4);
                    std::memcpy(&s_f, &s_i, 4);
                    std::memcpy(&t_f, &t_i, 4);
                    std::memcpy(&d_f, &d_i, 4);
                    fprintf(stderr, "[relayh2d] %-20s src=%p s=%d(%.6g) st=%d(%.6g) dst=%p ddata=%p d=%d(%.6g) nb=%zu\n",
                            item.src->name ? item.src->name : "?", (const void *) item.src,
                            s_i, s_f, t_i, t_f, (const void *) item.dst, item.dst->data, d_i, d_f, item.nbytes);
                }
            }
#endif
#ifdef STREAM_MOE_TEMP
            if (std::getenv("STREAM_MOE_TMP_RELAY_DBG")) {
                for (const auto & item : items) {
                    const char * nm = item.src->name ? item.src->name : "";
                    if (!std::strstr(nm, "ffn_moe_out")) continue;
                    float d0 = 0.0f;
                    tensor_read_host(item.dst, &d0, 0, sizeof(float));
                    float s0 = 0.0f;
                    tensor_read_host(item.src, &s0, 0, sizeof(float));
                    std::fprintf(stderr, "[relaydbg] dst=%s d0=%.9g s0=%.9g dst_data=%p src_data=%p\n",
                                 nm, d0, s0, item.dst->data, item.src->data);
                }
            }
#endif
        }
    }

    // 4. Device-to-Host (D2H) transfers via pinned staging
    for (size_t gi = 0; gi < n_d2h_groups; ++gi) {
        ggml_backend_dev_t dev = tl_d2h_groups[gi].dev;
        auto & items = tl_d2h_groups[gi].items;
        if (items.empty()) continue;

        // Fast-path: single-item D2H transfer reads directly into dst host memory,
        // avoiding pinned staging allocation, bounds checks, and the extra memcpy.
        if (items.size() == 1) {
            const auto & item = items[0];
            if (tensor_resolve_buffer(item.src) && tensor_resolve_buffer(item.dst)) {
                copy_tensor_d2d(item.src, item.dst);
            } else if (item.dst->data) {
                ggml_backend_tensor_get(item.src, item.dst->data, 0, item.nbytes);
            }
            continue;
        }

        const char * dev_name = dev ? ggml_backend_dev_name(dev) : nullptr;
        ggml_backend_t be = dev_name ? route_b_device_backend(dev_name) : nullptr;

        size_t needed = 0;
        for (auto & item : items) {
            item.offset = needed;
            needed += ((item.nbytes + 255) / 256) * 256;
        }

        void * p_stage = dev ? g_pinned_d2h.ensure(dev, needed) : nullptr;
        if (!p_stage || !be) {
            // Fallback: synchronous copy
            for (const auto & item : items) {
                if (tensor_resolve_buffer(item.src) && tensor_resolve_buffer(item.dst)) {
                    copy_tensor_d2d(item.src, item.dst);
                } else if (item.dst->data) {
                    ggml_backend_tensor_get(item.src, item.dst->data, 0, item.nbytes);
                }
            }
        } else {
            // Enqueue asynchronous reads from device into pinned staging buffer
            for (const auto & item : items) {
                char * stage_ptr = static_cast<char *>(p_stage) + item.offset;
                ggml_backend_tensor_get_async(be, item.src, stage_ptr, 0, item.nbytes);
            }
            // Synchronize device once for the batch
            ggml_backend_synchronize(be);
            // Unpack from pinned staging buffer to destinations
            for (const auto & item : items) {
                char * stage_ptr = static_cast<char *>(p_stage) + item.offset;
                if (item.dst->buffer) {
                    ggml_backend_tensor_set(item.dst, stage_ptr, 0, item.nbytes);
                } else if (item.dst->data) {
                    tensor_write_host(item.dst, stage_ptr, 0, item.nbytes);
                }
            }
        }
    }
}

// Shared relay selection for the device-segment executor (Tier-1) and the
// single-device whole-layer graph (Tier-2).
//
// A scope selects the relays of one boundary:
//   - layer / layer_head: the fused pair (layer_head < 0 = not fused)
//   - seg_has_tail / seg_has_head: which part of the fused pair just flushed
//     (boundary) or is about to run (incoming)
//   - incoming: match the relay's DESTINATION device; otherwise its SOURCE
//   - dev: the device to match
//   - tail_nodes: for the fused boundary's "produced by the tail" test
//   - flushed_devs: incoming only; skip relays whose source device was already
//     flushed in this call (the boundary copy already handled them)
//   - graph_nodes: incoming only; skip relays whose source is produced inside
//     the fused graph (Tier-2 head)
//   - stage: non-fused Tier-1 stage label ("head"/"tail")
struct relay_scope_t {
    int32_t layer = -1;
    int32_t layer_head = -1;
    bool seg_has_tail = true;
    bool seg_has_head = true;
    bool incoming = true;
    std::string dev;
    const std::unordered_set<const ggml_tensor*> * tail_nodes = nullptr;
    const std::unordered_set<const ggml_tensor*> * graph_nodes = nullptr;
    const std::unordered_set<std::string> * flushed_devs = nullptr;
    const char * stage = "";
};

static bool relay_src_in_set(const ggml_tensor * t,
                             const std::unordered_set<const ggml_tensor*> * set) {
    if (!set) return false;
    const ggml_tensor * p = t;
    while (p) {
        if (set->count(p)) return true;
        p = p->view_src;
    }
    return false;
}

static std::vector<const route_b_relay_t*> select_relays(
        const relay_scope_t & s,
        std::unordered_set<const route_b_relay_t*> & executed) {
    std::vector<const route_b_relay_t*> batch;
    auto scan_list = [&](const std::vector<const route_b_relay_t*> & rels) {
        for (const route_b_relay_t * rp : rels) {
            if (!rp) continue;
            const auto & r = *rp;
            if (!r.src || !r.dst) continue;
            if (executed.count(&r)) continue;

            if (s.layer_head >= 0) {
                bool match = false;
                if (s.incoming) {
                    if (r.layer == s.layer && s.seg_has_tail) {
                        match = (r.stage == ROUTE_B_XFER_TAIL);
                    } else if (r.layer == s.layer_head && s.seg_has_head) {
                        match = (r.stage == ROUTE_B_XFER_LAYER_FRONT);
                    }
                } else {
                    if (r.layer == s.layer && s.seg_has_tail) {
                        match = (r.stage == ROUTE_B_XFER_TAIL);
                    } else if (r.layer == s.layer_head) {
                        // Relays produced by the tail (e.g. carry to the next layer)
                        // trigger when the tail portion flushes; relays produced by
                        // the head (including CLOSURE inputs) only when the head
                        // flushes.
                        const bool src_tail = relay_src_in_set(r.src, s.tail_nodes);
                        if (s.seg_has_tail && r.stage == ROUTE_B_XFER_LAYER_FRONT && src_tail) match = true;
                        if (s.seg_has_head && (r.stage == ROUTE_B_XFER_LAYER_FRONT || r.stage == ROUTE_B_XFER_CLOSURE) && !src_tail) match = true;
                    }
                }
                if (!match) continue;
            } else {
                if (r.layer != s.layer) continue;
                if (s.incoming) {
                    if (std::strcmp(s.stage, "head") == 0 && (r.stage == ROUTE_B_XFER_TAIL || r.stage == ROUTE_B_XFER_CLOSURE)) continue;
                    if (std::strcmp(s.stage, "tail") == 0 && r.stage != ROUTE_B_XFER_TAIL) continue;
                } else {
                    if (std::strcmp(s.stage, "head") == 0 && r.stage == ROUTE_B_XFER_TAIL) continue;
                    if (std::strcmp(s.stage, "tail") == 0 && r.stage != ROUTE_B_XFER_TAIL) continue;
                }
            }

            auto tensor_dev_key = [](const ggml_tensor * t) -> std::string {
                if (!t) return "";
                if (const char * dn = route_b_node_device(t)) {
                    if (dn[0] != '\0') return dn;
                }
                const ggml_tensor * root = t;
                while (root && root->view_src) root = root->view_src;
                if (root && root->buffer && root->buffer->buft) {
                    if (ggml_backend_dev_t dev = ggml_backend_buft_get_device(root->buffer->buft)) {
                        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                            const char * dn = ggml_backend_dev_name(dev);
                            if (dn) return dn;
                        }
                    }
                }
                return "";
            };
            const ggml_tensor * match_t = s.incoming ? r.dst : r.src;
            const std::string key = tensor_dev_key(match_t);
            if (key != s.dev) continue;

            if (s.graph_nodes && relay_src_in_set(r.src, s.graph_nodes)) continue;
            if (s.incoming) {
                const std::string src_key = tensor_dev_key(r.src);
                if (s.flushed_devs && s.flushed_devs->count(src_key)) continue;
            }

            batch.push_back(&r);
            executed.insert(&r);
        }
    };
    scan_list(route_b_relays_for_layer(s.layer));
    if (s.layer_head >= 0 && s.layer_head != s.layer) {
        scan_list(route_b_relays_for_layer(s.layer_head));
    }
    return batch;
}

// Check if all non-alias compute nodes in a list reside on the given target device.
static bool is_segment_on_device(const std::vector<ggml_tensor*> & nodes, const std::string & target_dev) {
    if (nodes.empty()) return false;
    size_t count = 0;
    for (const auto * nd : nodes) {
        if (!nd || is_alias_op(nd)) continue;
        ++count;
        const char * d = route_b_node_device(nd);
        const std::string ndev = (d ? d : "");
        if (ndev != target_dev) return false;
    }
    return count > 0;
}

// Device-segmented execution (docs/DEVICE_SEGMENT_EXEC.md): walk the node list
// in topological order, group contiguous same-device nodes into segments, and
// flush each segment via run_dense_subgraph on the real backend.  At each device
// transition, execute cross-device relay copies whose producer lives in the
// just-flushed segment.  This guarantees copies run AFTER the producer is
// computed and BEFORE the consumer reads the copy — ordering correct by
// construction.  Replaces run_layer_xfers + run_dense_by_device.
// Optional router-probability dump (SMRT v1) for flexible-expert analysis.
// Enabled solely via STREAM_MOE_DUMP_ROUTER=<path>; zero overhead when unset.
static bool router_dump_enabled() {
    static const char * s_env = std::getenv("STREAM_MOE_DUMP_ROUTER");
    return s_env && s_env[0] != '\0';
}

// Optional flexible-expert routing (static k, per-layer k, dynamic k up to 16;
// sum=1 vs Eq. 4 norm calibration). Controlled solely via STREAM_MOE_FLEX_ROUTE.
// Zero overhead when unset.
struct flex_route_cfg_t {
    enum mode_t { MODE_NONE = 0, MODE_STATIC, MODE_LAYER, MODE_DYN_REL, MODE_DYN_TOPP };
    enum norm_t { NORM_EQ4 = 0, NORM_SUM1, NORM_CLIP };
    bool     enabled     = false;
    mode_t   mode        = MODE_NONE;
    norm_t   norm        = NORM_EQ4;
    int32_t  k_train     = 0;   // 0 = auto from model's pre-override expert_used_count
    int32_t  k_static    = 0;
    int32_t  k_min       = 4;
    int32_t  k_max       = 16;
    float    thresh      = 0.55f;
    int32_t  layer_k_max = 0;
    std::vector<int32_t> layer_k; // -1 = unspecified (fall back to model k_train)
    std::string raw_spec;
};
static std::atomic<uint64_t> g_flex_stat_tok_layers{0};
static std::atomic<uint64_t> g_flex_stat_experts_sum{0};

static const flex_route_cfg_t & get_flex_route_cfg() {
    static const flex_route_cfg_t cfg = []() {
        flex_route_cfg_t c;
        const char * env = std::getenv("STREAM_MOE_FLEX_ROUTE");
        if (!env || !env[0]) return c;
        c.raw_spec = env;
        // Parse semicolon-separated key=val tokens
        std::string spec(env);
        size_t pos = 0;
        while (pos < spec.size()) {
            size_t semi = spec.find(';', pos);
            std::string tok = (semi == std::string::npos) ? spec.substr(pos) : spec.substr(pos, semi - pos);
            pos = (semi == std::string::npos) ? spec.size() : semi + 1;
            size_t eq = tok.find('=');
            if (eq == std::string::npos) continue;
            std::string key = tok.substr(0, eq);
            std::string val = tok.substr(eq + 1);
            if (key == "norm") {
                if (val == "sum1") c.norm = flex_route_cfg_t::NORM_SUM1;
                else if (val == "eq4") c.norm = flex_route_cfg_t::NORM_EQ4;
                else if (val == "clip") c.norm = flex_route_cfg_t::NORM_CLIP;
            } else if (key == "ktrain") {
                c.k_train = std::max(1, std::atoi(val.c_str()));
            } else if (key == "mode") {
                if (val.rfind("static:", 0) == 0) {
                    c.mode = flex_route_cfg_t::MODE_STATIC;
                    c.k_static = std::max(1, std::atoi(val.c_str() + 7));
                    c.enabled = true;
                } else if (val.rfind("layer:", 0) == 0) {
                    c.mode = flex_route_cfg_t::MODE_LAYER;
                    std::string rest = val.substr(6);
                    size_t rp = 0;
                    while (rp < rest.size()) {
                        size_t cm = rest.find(',', rp);
                        std::string seg = (cm == std::string::npos) ? rest.substr(rp) : rest.substr(rp, cm - rp);
                        rp = (cm == std::string::npos) ? rest.size() : cm + 1;
                        size_t sep = seg.find('=');
                        if (sep == std::string::npos) continue;
                        std::string rng = seg.substr(0, sep);
                        int32_t kv = std::max(1, std::atoi(seg.c_str() + sep + 1));
                        size_t dash = rng.find('-');
                        int32_t l0 = 0, l1 = 0;
                        if (dash == std::string::npos) {
                            l0 = l1 = std::atoi(rng.c_str());
                        } else {
                            l0 = std::atoi(rng.substr(0, dash).c_str());
                            l1 = std::atoi(rng.substr(dash + 1).c_str());
                        }
                        const int32_t lo = std::max(0, l0);
                        const int32_t hi = std::min(1023, l1);
                        if (lo <= hi) {
                            if (static_cast<size_t>(hi + 1) > c.layer_k.size()) {
                                c.layer_k.resize(static_cast<size_t>(hi + 1), -1);
                            }
                            for (int32_t l = lo; l <= hi; ++l) {
                                c.layer_k[static_cast<size_t>(l)] = kv;
                            }
                            c.layer_k_max = std::max(c.layer_k_max, kv);
                        }
                    }
                    c.enabled = true;
                } else if (val.rfind("dyn_rel:", 0) == 0 || val.rfind("dyn_topp:", 0) == 0) {
                    const bool is_rel = (val.rfind("dyn_rel:", 0) == 0);
                    c.mode = is_rel ? flex_route_cfg_t::MODE_DYN_REL : flex_route_cfg_t::MODE_DYN_TOPP;
                    std::string rest = val.substr(is_rel ? 8 : 9);
                    size_t c1 = rest.find(':');
                    size_t c2 = (c1 == std::string::npos) ? std::string::npos : rest.find(':', c1 + 1);
                    if (c1 != std::string::npos && c2 != std::string::npos) {
                        c.thresh = std::strtof(rest.substr(0, c1).c_str(), nullptr);
                        c.k_min  = std::max(1, std::atoi(rest.substr(c1 + 1, c2 - c1 - 1).c_str()));
                        c.k_max  = std::max(c.k_min, std::atoi(rest.substr(c2 + 1).c_str()));
                        c.enabled = true;
                    }
                }
            }
        }
        if (c.enabled) {
            LOG_INFO("stream_moe: flex_route enabled (" << c.raw_spec
                     << ") norm=" << (c.norm == flex_route_cfg_t::NORM_EQ4 ? "eq4" : (c.norm == flex_route_cfg_t::NORM_SUM1 ? "sum1" : "clip"))
                     << " k_train=" << c.k_train);
            std::atexit([]() {
                const auto & fc = get_flex_route_cfg();
                const uint64_t tl = g_flex_stat_tok_layers.load(std::memory_order_relaxed);
                const uint64_t es = g_flex_stat_experts_sum.load(std::memory_order_relaxed);
                if (tl > 0) {
                    const char * sp = std::getenv("STREAM_MOE_FLEX_ROUTE");
                    fprintf(stderr, "[flex_route] spec=%s avg_k=%.3f tok_layers=%llu\n",
                            sp ? sp : "", (double) es / (double) tl,
                            (unsigned long long) tl);
                    fflush(stderr);
                }
            });
        }
        return c;
    }();
    return cfg;
}

static bool flex_route_enabled() {
    return get_flex_route_cfg().enabled;
}

int32_t moe_flex_required_k(int32_t model_k_train) {
    const auto & fc = get_flex_route_cfg();
    if (!fc.enabled) return 0;
    switch (fc.mode) {
        case flex_route_cfg_t::MODE_STATIC:
            return fc.k_static;
        case flex_route_cfg_t::MODE_LAYER:
            return std::max(model_k_train, fc.layer_k_max);
        case flex_route_cfg_t::MODE_DYN_REL:
        case flex_route_cfg_t::MODE_DYN_TOPP:
            return fc.k_max;
        default:
            return 0;
    }
}


struct smrt_file_header_t {
    char     magic[4];
    uint32_t version;
    uint32_t n_layer;
    uint32_t n_expert;
    uint32_t k_dump;
};
struct smrt_chunk_header_t {
    uint32_t layer;
    uint32_t n_tokens;
    uint32_t batch_seq;
    uint8_t  phase;      // 0 = prefill (n_tokens > 8), 1 = decode (n_tokens <= 8)
    uint8_t  reserved[3];
};
struct smrt_tok_rec_t {
    uint16_t top16_ids[16];
    uint16_t top16_probs[16]; // IEEE fp16
    float    H;               // full Shannon entropy (nats)
    float    M_32;            // cumulative probability of top-32 experts
};
static_assert(sizeof(smrt_file_header_t) == 20, "smrt_file_header_t size");
static_assert(sizeof(smrt_chunk_header_t) == 16, "smrt_chunk_header_t size");
static_assert(sizeof(smrt_tok_rec_t) == 72, "smrt_tok_rec_t size");

static void dump_router_probs_tensor(int32_t layer, const ggml_tensor * probs) {
    static const char * s_env = std::getenv("STREAM_MOE_DUMP_ROUTER");
    if (!s_env || !s_env[0] || layer < 0 || !probs || !probs->data) return;
    if (probs->type != GGML_TYPE_F32) return;
    const int64_t n_exp = probs->ne[0];
    const int64_t n_tok = probs->ne[1];
    if (n_exp <= 0 || n_tok <= 0) return;
    if (probs->nb[0] != sizeof(float) || probs->nb[1] != (size_t) n_exp * sizeof(float)) return;

    static std::mutex s_mu;
    static FILE *     s_fp = nullptr;
    static bool       s_open_failed = false;
    static uint32_t   s_n_layer = 0;
    static uint32_t   s_n_expert = 0;
    static uint32_t   s_batch_seq = 0;
    static int32_t    s_prev_layer = -1;
    static std::vector<float>          s_host;
    static std::vector<uint32_t>       s_idx;
    static std::vector<smrt_tok_rec_t> s_recs;

    std::lock_guard<std::mutex> lk(s_mu);
    if (s_open_failed) return;
    if (!s_fp) {
        s_fp = std::fopen(s_env, "wb");
        if (!s_fp) {
            s_open_failed = true;
            LOG_ERROR("stream_moe: failed to open STREAM_MOE_DUMP_ROUTER=" << s_env);
            return;
        }
        s_n_expert = (uint32_t) n_exp;
        s_n_layer  = (uint32_t) (layer + 1);
        smrt_file_header_t fh = { {'S', 'M', 'R', 'T'}, 1u, s_n_layer, s_n_expert, 16u };
        std::fwrite(&fh, sizeof(fh), 1, s_fp);
        std::fflush(s_fp);
        std::atexit([]() {
            std::lock_guard<std::mutex> lk2(s_mu);
            if (s_fp) {
                std::fflush(s_fp);
                std::fclose(s_fp);
                s_fp = nullptr;
            }
        });
        LOG_INFO("stream_moe: SMRT v1 router dump enabled -> " << s_env
                 << " (n_expert=" << s_n_expert << ")");
    }

    if ((uint32_t)(layer + 1) > s_n_layer) {
        s_n_layer = (uint32_t)(layer + 1);
        const long cur_pos = std::ftell(s_fp);
        if (cur_pos >= (long) sizeof(smrt_file_header_t)) {
            smrt_file_header_t fh = { {'S', 'M', 'R', 'T'}, 1u, s_n_layer, s_n_expert, 16u };
            std::fseek(s_fp, 0, SEEK_SET);
            std::fwrite(&fh, sizeof(fh), 1, s_fp);
            std::fseek(s_fp, cur_pos, SEEK_SET);
        }
    }

    if (s_prev_layer >= 0 && layer <= s_prev_layer) {
        ++s_batch_seq;
    }
    s_prev_layer = layer;

    const size_t total_elems = (size_t) n_exp * (size_t) n_tok;
    s_host.resize(total_elems);
    tensor_read_host(probs, s_host.data(), 0, total_elems * sizeof(float));

    s_idx.resize((size_t) n_exp);
    s_recs.resize((size_t) n_tok);

    const size_t k16 = std::min<size_t>(16, (size_t) n_exp);
    const size_t k32 = std::min<size_t>(32, (size_t) n_exp);

    for (int64_t t = 0; t < n_tok; ++t) {
        const float * row = s_host.data() + (size_t) t * (size_t) n_exp;
        double H = 0.0;
        for (int64_t e = 0; e < n_exp; ++e) {
            const float pr = row[e];
            if (pr > 0.0f) {
                H -= (double) pr * std::log((double) pr);
            }
            s_idx[(size_t) e] = (uint32_t) e;
        }
        std::partial_sort(s_idx.begin(), s_idx.begin() + (ptrdiff_t) k32, s_idx.end(),
                          [row](uint32_t a, uint32_t b) {
                              if (row[a] != row[b]) return row[a] > row[b];
                              return a < b;
                          });
        smrt_tok_rec_t & rec = s_recs[(size_t) t];
        std::memset(&rec, 0, sizeof(rec));
        for (size_t i = 0; i < k16; ++i) {
            rec.top16_ids[i]   = (uint16_t) s_idx[i];
            rec.top16_probs[i] = ggml_fp32_to_fp16(row[s_idx[i]]);
        }
        double m32 = 0.0;
        for (size_t i = 0; i < k32; ++i) {
            m32 += (double) row[s_idx[i]];
        }
        rec.H    = (float) H;
        rec.M_32 = (float) m32;
    }

    smrt_chunk_header_t ch = {
        (uint32_t) layer,
        (uint32_t) n_tok,
        s_batch_seq,
        (uint8_t) (n_tok <= 8 ? 1u : 0u),
        { 0u, 0u, 0u }
    };
    std::fwrite(&ch, sizeof(ch), 1, s_fp);
    std::fwrite(s_recs.data(), sizeof(smrt_tok_rec_t), (size_t) n_tok, s_fp);
    if (ch.phase == 0u || layer == 0) {
        std::fflush(s_fp);
    }
}

static enum ggml_status topo_segment_execute(ggml_context * ctx, ggml_backend_t cpu,
                                             const std::vector<ggml_tensor*> & list,
                                             int32_t layer, const char * stage,
                                             std::unordered_set<const route_b_relay_t *> & executed_relays,
                                             int32_t layer_head = -1,
                                             size_t tail_len = 0) {
    if (list.empty()) return GGML_STATUS_SUCCESS;

    const bool is_fused = (layer_head >= 0);

    // Collect device name for each node.
    std::vector<std::string> ndev(list.size());
    for (size_t i = 0; i < list.size(); ++i) {
        const char * d = route_b_node_device(list[i]);
        ndev[i] = d ? d : "";
#ifdef STREAM_MOE_TEMP
        if (std::getenv("STREAM_MOE_TMP_DENSE_DEBUG") && layer == 0)
            fprintf(stderr, "[topo_seg] L%d%s %s node[%zu]='%s' dev='%s'\n",
                    layer, is_fused ? "+next" : "", stage, i, list[i]->name ? list[i]->name : "?",
                    d ? (d[0] ? d : "CPU") : "NULL(->CPU)");
#endif
    }

    // Flush one device segment: build a mini-graph and compute on the real backend.
    auto flush_segment = [&](const std::vector<ggml_tensor*> & seg,
                             const std::string & dev) -> enum ggml_status {
        if (seg.empty()) return GGML_STATUS_SUCCESS;
        ggml_backend_t be = dev.empty() ? cpu : route_b_device_backend(dev.c_str());
        if (!dev.empty() && !be) {
            LOG_ERROR("stream_moe: device backend not found for '" << dev << "'");
            return GGML_STATUS_FAILED;
        }
        if (!be || std::strcmp(ggml_backend_name(be), "STREAMMOE") == 0) {
            be = cpu;   // host fallback for empty dev
        }
        if (be == cpu) {
            bool has_ple = false;
            for (ggml_tensor* nd : seg) {
                if (stream_moe_is_ple_node(nd)) { has_ple = true; break; }
            }
            if (has_ple) {
                std::vector<ggml_tensor*> sub;
                for (ggml_tensor* nd : seg) {
                    if (stream_moe_is_ple_node(nd)) {
                        if (!sub.empty()) {
                            enum ggml_status st = run_dense_subgraph(ctx, be, sub, layer, stage);
                            if (st != GGML_STATUS_SUCCESS) return st;
                            sub.clear();
                        }
                        enum ggml_status pst = stream_moe_exec_ple_get_rows(nd);
                        if (pst != GGML_STATUS_SUCCESS) return pst;
                    } else {
                        sub.push_back(nd);
                    }
                }
                return sub.empty() ? GGML_STATUS_SUCCESS : run_dense_subgraph(ctx, be, sub, layer, stage);
            }
        }
        if (router_dump_enabled()) {
            auto is_moe_probs_node = [](const ggml_tensor * t) {
                if (!t || std::strncmp(t->name, "ffn_moe_probs-", 14) != 0) return false;
                if (t->op == GGML_OP_SOFT_MAX) return true;
                if (t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SIGMOID) return true;
                return false;
            };
            bool has_probs = false;
            for (const ggml_tensor * nd : seg) {
                if (is_moe_probs_node(nd)) {
                    has_probs = true;
                    break;
                }
            }
            if (has_probs) {
                std::vector<ggml_tensor*> sub;
                sub.reserve(seg.size());
                for (ggml_tensor * nd : seg) {
                    sub.push_back(nd);
                    if (is_moe_probs_node(nd)) {
                        enum ggml_status st = run_dense_subgraph(ctx, be, sub, layer, stage);
                        if (st != GGML_STATUS_SUCCESS) return st;
                        const int32_t pl = std::atoi(nd->name + 14);
                        dump_router_probs_tensor(pl, nd);
                        sub.clear();
                    }
                }
                return sub.empty() ? GGML_STATUS_SUCCESS : run_dense_subgraph(ctx, be, sub, layer, stage);
            }
        }
        return run_dense_subgraph(ctx, be, seg, layer, stage);
    };

    // Track nodes in `list` that have not been flushed yet so relays never
    // copy an uncomputed producer prematurely.
    std::unordered_set<const ggml_tensor*> pending_nodes;
    pending_nodes.reserve(list.size() * 2);
    std::unordered_map<const ggml_tensor*, int> pending_mut_counts;
    for (const auto * nd : list) {
        if (!nd) continue;
        pending_nodes.insert(nd);
        if (!is_alias_op(nd) && nd->view_src) {
            const ggml_tensor * root = nd->view_src;
            while (root && root->view_src) root = root->view_src;
            if (root) {
                pending_mut_counts[root]++;
                pending_nodes.insert(root);
            }
        }
    }
    auto mark_seg_flushed = [&](const std::vector<ggml_tensor*> & flushed) {
        for (const auto * nd : flushed) {
            if (!nd) continue;
            pending_nodes.erase(nd);
            if (!is_alias_op(nd) && nd->view_src) {
                const ggml_tensor * root = nd->view_src;
                while (root && root->view_src) root = root->view_src;
                if (root) {
                    auto it = pending_mut_counts.find(root);
                    if (it != pending_mut_counts.end() && --it->second <= 0) {
                        pending_mut_counts.erase(it);
                        pending_nodes.erase(root);
                    }
                }
            }
        }
    };

    // Track nodes belonging to the tail portion in fused execution.
    std::unordered_set<const ggml_tensor*> tail_nodes;
    if (is_fused && tail_len > 0) {
        for (size_t i = 0; i < tail_len && i < list.size(); ++i) {
            tail_nodes.insert(list[i]);
        }
    }
    // Execute relay copies from a source device to ALL consumer devices for this
    // layer.  Called at segment boundaries: the source segment has just been
    // flushed, so the producer data is ready; the consumer segments have not
    // started yet.
    auto run_boundary_copies = [&](const std::string & src_dev, bool seg_has_tail, bool seg_has_head) {
        relay_scope_t s;
        s.layer = layer;
        s.layer_head = is_fused ? layer_head : -1;
        s.seg_has_tail = seg_has_tail;
        s.seg_has_head = seg_has_head;
        s.incoming = false;
        s.dev = src_dev;
        s.tail_nodes = &tail_nodes;
        s.graph_nodes = &pending_nodes;
        s.stage = stage;
        std::vector<const route_b_relay_t *> batch = select_relays(s, executed_relays);
#ifdef STREAM_MOE_TEMP
        if (std::getenv("STREAM_MOE_TMP_DENSE_DEBUG")) {
            for (const auto * r : batch)
                fprintf(stderr, "[topo_seg] L%d%s %s: copy '%s'(%s) -> '%s'(%s) nb=%zu\n",
                        layer, is_fused ? "+next" : "", stage,
                        r->src->name ? r->src->name : "?", src_dev.empty() ? "CPU" : src_dev.c_str(),
                        r->dst->name ? r->dst->name : "?",
                        (route_b_node_device(r->dst) ? route_b_node_device(r->dst) : "CPU"),
                        ggml_nbytes(r->src));
            if (!batch.empty())
                fprintf(stderr, "[topo_seg] L%d%s %s: %zu relay(s) from '%s'\n",
                        layer, is_fused ? "+next" : "", stage, batch.size(),
                        src_dev.empty() ? "CPU" : src_dev.c_str());
        }
#endif
        dispatch_relay_batch(batch, cpu);
    };

    // Pre-segment: copy any relays whose DESTINATION is on the about-to-run
    // segment's device and whose source has NOT yet been computed in this
    // topo_segment_execute call.  This handles leaf inputs (inp_tokens,
    // positions, attention mask) and cross-device operands from outside the
    // current node list (e.g. carry from a previous layer).
    std::unordered_set<std::string> flushed_devs;
    auto run_incoming_copies = [&](const std::string & dst_dev, bool will_flush_same_dev,
                                   bool seg_has_tail, bool seg_has_head) {
        relay_scope_t s;
        s.layer = layer;
        s.layer_head = is_fused ? layer_head : -1;
        s.seg_has_tail = seg_has_tail;
        s.seg_has_head = seg_has_head;
        s.incoming = true;
        s.dev = dst_dev;
        s.tail_nodes = &tail_nodes;
        s.graph_nodes = &pending_nodes;
        s.flushed_devs = &flushed_devs;
        s.stage = stage;
        std::vector<const route_b_relay_t *> batch = select_relays(s, executed_relays);
#ifdef STREAM_MOE_TEMP
        if (std::getenv("STREAM_MOE_TMP_DENSE_DEBUG")) {
            for (const auto * r : batch) {
                const char * sd = route_b_node_device(r->src);
                const std::string src_key = sd ? sd : "";
                fprintf(stderr, "[topo_seg] L%d%s %s: incoming '%s'(%s) -> '%s'(%s) nb=%zu\n",
                        layer, is_fused ? "+next" : "", stage,
                        r->src->name ? r->src->name : "?", src_key.empty() ? "CPU" : src_key.c_str(),
                        r->dst->name ? r->dst->name : "?", dst_dev.empty() ? "CPU" : dst_dev.c_str(),
                        ggml_nbytes(r->src));
            }
            if (!batch.empty())
                fprintf(stderr, "[topo_seg] L%d%s %s: %zu incoming relay(s) to '%s'\n",
                        layer, is_fused ? "+next" : "", stage, batch.size(),
                        dst_dev.empty() ? "CPU" : dst_dev.c_str());
        }
#endif
        dispatch_relay_batch(batch, cpu, will_flush_same_dev ? dst_dev : "");
    };

    // Walk the list, accumulate segments, flush at transitions.
    std::vector<ggml_tensor*> seg;
    std::vector<size_t> seg_indices;
    std::string cur_dev;
    bool started = false;
    for (size_t i = 0; i < list.size(); ++i) {
        const std::string & d = ndev[i];
        if (!started) {
            cur_dev = d;
            started = true;
        }
        if (d != cur_dev) {
            // Device transition: upload incoming relays, flush segment, copy out.
#ifdef STREAM_MOE_TEMP
            if (std::getenv("STREAM_MOE_TMP_DENSE_DEBUG"))
                fprintf(stderr, "[topo_seg] L%d%s %s: flush %zu nodes on '%s', transition to '%s'\n",
                        layer, is_fused ? "+next" : "", stage, seg.size(), cur_dev.empty() ? "CPU" : cur_dev.c_str(),
                        d.empty() ? "CPU" : d.c_str());
#endif
            const bool seg_has_tail = is_fused ? (seg_indices.front() < tail_len) : true;
            const bool seg_has_head = is_fused ? (seg_indices.back() >= tail_len) : true;
            run_incoming_copies(cur_dev, !seg.empty(), seg_has_tail, seg_has_head);
            const enum ggml_status st = flush_segment(seg, cur_dev);
            if (st != GGML_STATUS_SUCCESS) return st;
            mark_seg_flushed(seg);
            run_boundary_copies(cur_dev, seg_has_tail, seg_has_head);
            flushed_devs.insert(cur_dev);
            seg.clear();
            seg_indices.clear();
            cur_dev = d;
        }
        seg.push_back(list[i]);
        seg_indices.push_back(i);
    }
    // Flush the last segment and its outgoing copies.
    if (!seg.empty()) {
#ifdef STREAM_MOE_TEMP
        if (std::getenv("STREAM_MOE_TMP_DENSE_DEBUG"))
            fprintf(stderr, "[topo_seg] L%d%s %s: flush last %zu nodes on '%s'\n",
                    layer, is_fused ? "+next" : "", stage, seg.size(), cur_dev.empty() ? "CPU" : cur_dev.c_str());
#endif
        const bool seg_has_tail = is_fused ? (seg_indices.front() < tail_len) : true;
        const bool seg_has_head = is_fused ? (seg_indices.back() >= tail_len) : true;
        run_incoming_copies(cur_dev, !seg.empty(), seg_has_tail, seg_has_head);
        const enum ggml_status st = flush_segment(seg, cur_dev);
        if (st != GGML_STATUS_SUCCESS) return st;
        mark_seg_flushed(seg);
        run_boundary_copies(cur_dev, seg_has_tail, seg_has_head);
    }
    return GGML_STATUS_SUCCESS;
}

#ifdef STREAM_MOE_TEMP
// Mid-layer node dump (STREAM_MOE_TMP_STAGE_DUMP=1): FNV hash of each node's
// current bytes, tagged with the execution stage, so a live node that gets
// overwritten can be spotted before the layer ends.
static void dump_node_hash(int layer, const char * stage, const std::vector<ggml_tensor*> & list) {
    if (!std::getenv("STREAM_MOE_TMP_STAGE_DUMP")) return;
    for (ggml_tensor * nd : list) {
        if (!nd || is_alias_op(nd) || !nd->data) continue;
        const size_t nb = ggml_nbytes(nd);
        const uint8_t * bp = (const uint8_t *) nd->data;
        uint64_t h = 1469598103934665603ull;
        for (size_t bi = 0; bi < nb; ++bi) { h ^= bp[bi]; h *= 1099511628211ull; }
        char vbuf[80] = "";
        if (nd->type == GGML_TYPE_F32 && nb >= 4) {
            const float * fp = (const float *) bp;
            snprintf(vbuf, sizeof(vbuf), " v=[%.5g %.5g %.5g %.5g]", fp[0], fp[1], fp[2], fp[3]);
        }
        fprintf(stderr, "[stage] b%d %-5s L%d %-26s %-12s %016llx data=%p%s\n", route_b_build_id(), stage, layer,
                nd->name ? nd->name : "?", ggml_op_name(nd->op), (unsigned long long) h, nd->data, vbuf);
    }
}
#endif


static void fix_layer_input_layouts(const moe_layer_exec_t * ex);
#ifdef STREAM_MOE_TEMP
static void dump_all_layer_nodes_debug(int32_t layer);
#endif

// Slot of a pinned (layer, expert), or -1.
static int32_t pin_slot(const std::vector<expert_handle_t>& pins, uint32_t layer, uint32_t expert) {
    for (const auto & h : pins) {
        if (h.pinned && h.layer == layer && h.expert == expert) return h.slot;
    }
    return -1;
}

// Per-thread grow-only scratch for one layer's executor temporaries
// (docs/BUCKET_FAST_PATH 搂9.2): integer ids/indices, CPU fold scratch, and the
// flat mix/scatter plan storage. Reset per layer; the buckets engine reserves
// the layer's need up front so a leaf's data pointer never moves mid-build.
struct exec_scratch_t {
    std::vector<int32_t>       i32;          // ids / indices / t_round (bump)
    std::vector<float>         f32;          // CPU fold scratch (bump)
    std::vector<int32_t>       plan_ids;     // mix_plan flat ids
    std::vector<mix_scatter_t> plan_scatter; // mix_plan flat scatter
    std::vector<mix_round_t>   plan_rounds;  // mix_plan rounds (spans)
    std::vector<uint32_t>      sp_order;     // scatter_plan tight order
    std::vector<scatter_seg_t> sp_segs;      // scatter_plan acc runs
    // Grow-only host copies of device-source leaves read on a CPU round
    // (bucket_source_leaf). Independent of f32/i32 so the fragile shared bump
    // sizing cannot be overrun by a leaf read (docs/DEVICE_DENSE_CLOSURE.md 3.8).
    std::vector<uint8_t>              leaf_host;
    std::vector<std::vector<uint8_t>> leaf_blocks;
    // CPU accumulator [d_out, n_t]: thread-lifetime grow-only, zeroed per layer.
    std::vector<float>                acc_d;
    size_t i32_used = 0, f32_used = 0, leaf_used = 0;
    void reset() {
        i32_used = 0; f32_used = 0; leaf_used = 0;
        plan_ids.clear(); plan_scatter.clear(); plan_rounds.clear();
        sp_order.clear(); sp_segs.clear();
        leaf_blocks.clear();
    }
    int32_t * a32(size_t n) { int32_t * p = i32.data() + i32_used; i32_used += n; return p; }
    float   * af32(size_t n) { float * p = f32.data() + f32_used; f32_used += n; return p; }
    uint8_t * abytes(size_t n) {
        const size_t aligned = (leaf_used + 63u) & ~size_t(63u);
        if (aligned + n > leaf_host.size()) {
            leaf_blocks.emplace_back(n);
            return leaf_blocks.back().data();
        }
        uint8_t * p = leaf_host.data() + aligned;
        leaf_used = aligned + n;
        return p;
    }
};
static thread_local exec_scratch_t g_scratch;
#ifdef STREAM_MOE_TEMP
// Test-only forced split (docs/BUCKET_EXEC_TOKEN_SUBSET.md SS3): turn the real
// plan's single full round into SCATTERED token-subset rounds so the subset path
// (cur gather + index-gather weights + scatter_plan reorder) is exercised on the
// CPU engine. Splits BOTH axes by parity so (t,k) is non-contiguous. Throwaway
// validation code - delete once the subset path is verified.
static mix_plan_t test_split_rounds(
        const int32_t * ids, uint32_t n_k, uint32_t n_t,
        const int32_t * expert_pool, uint32_t n_expert, uint32_t n_pools,
        exec_scratch_t & sc) {
    mix_plan_t base = build_mix_plan(ids, n_k, n_t, expert_pool, n_expert, n_pools,
                                     sc.plan_ids, sc.plan_scatter, sc.plan_rounds);
    if (base.n_rounds != 1 || base.rounds[0].width != n_k ||
        base.rounds[0].n_active != n_t) {
        return base;
    }
    const uint32_t ksplit = (n_k % 2u == 0u) ? 2u : 1u;
    const uint32_t kw     = (ksplit == 2u) ? n_k / 2u : n_k;
    const uint32_t base_pool = base.rounds[0].pool;
    sc.plan_ids.clear(); sc.plan_scatter.clear(); sc.plan_rounds.clear();
    for (uint32_t kp = 0; kp < ksplit; ++kp) {
        for (uint32_t tp = 0; tp < 2u; ++tp) {
            uint32_t n_active = 0;
            for (uint32_t t = tp; t < n_t; t += 2u) ++n_active;
            if (n_active == 0 || kw == 0) continue;
            const uint32_t off = static_cast<uint32_t>(sc.plan_ids.size());
            for (uint32_t t = tp; t < n_t; t += 2u) {
                for (uint32_t s = 0; s < kw; ++s) {
                    const uint32_t k = (ksplit == 2u) ? (2u * s + kp) : s;
                    sc.plan_ids.push_back(ids[(size_t) t * n_k + k]);
                    sc.plan_scatter.push_back({ t, k });
                }
            }
            sc.plan_rounds.push_back({ base_pool, kw, n_active, off });
        }
    }
    mix_plan_t plan;
    plan.ids      = sc.plan_ids.data();
    plan.scatter  = sc.plan_scatter.data();
    plan.rounds   = sc.plan_rounds.data();
    plan.n_rounds = static_cast<uint32_t>(sc.plan_rounds.size());
    plan.n_expert_used = n_k; plan.n_tokens = n_t; plan.n_pools = n_pools;
    return plan;
}
#endif

// ---- L0 binary dump harness (temporary diagnostics, STREAM_MOE_TEMP only) --
// Dumps full raw bytes of per-layer entry/exit data so a pure-CPU run and a
// mixed-RAM/VRAM run can be compared node-by-node and expert-by-expert.
// Controlled by env:
//   STREAM_MOE_TMP_DUMP      =1 enable
//   STREAM_MOE_TMP_DUMP_DIR   dump directory (created on demand)
//   STREAM_MOE_TMP_DUMP_LAYER layer to dump ("all" = every layer; default 0)
//   STREAM_MOE_TMP_DUMP_OUT_ONLY =1 only ffn_moe_out (exit) nodes (mixed run)
// Layout of one node's files under <dir>/L<layer>/i<seq>_<op>_<tag>:
//   .bin                 full output bytes (after execution)
//   .cur.bin             mm activation input src[1] (mm only)
//   .ids.bin             routing ids src[2] (mm only)
//   .w_e<N>.bin          resident weight column slice of expert N (mm only)
struct tmp_dump_cfg_t {
    bool   on = false, out_only = false;
    bool   mm_only = false;   // keep only mm outputs + moe_out (small offline gate)
    std::string dir;
    int32_t layer = 0;   // -1 = all layers
};
const tmp_dump_cfg_t & tmp_dump_cfg() {
    static tmp_dump_cfg_t c = [] {
        tmp_dump_cfg_t r;
        const char * en = std::getenv("STREAM_MOE_TMP_DUMP");
        if (en && std::string(en) == "1") {
            r.on = true;
            const char * d  = std::getenv("STREAM_MOE_TMP_DUMP_DIR");
            r.dir = d && *d ? d : "temp/tmp_l0_dump";
            const char * l  = std::getenv("STREAM_MOE_TMP_DUMP_LAYER");
            if (l && *l) r.layer = std::string(l) == "all" ? -1 : atoi(l);
            const char * o  = std::getenv("STREAM_MOE_TMP_DUMP_OUT_ONLY");
            if (o && std::string(o) == "1") r.out_only = true;
            const char * m  = std::getenv("STREAM_MOE_TMP_DUMP_MM_ONLY");
            if (m && std::string(m) == "1") r.mm_only = true;
        }
        return r;
    } ();
    return c;
}
static void tmp_mkdirs(const std::string & path) {
    // create every missing level (Windows fopen fails on a missing dir); the
    // cumulative prefix is kept so later segments nest under the earlier ones.
    std::string cur;
    for (size_t i = 0; i < path.size(); ++i) {
        cur += path[i];
        if (path[i] == '/' || path[i] == '\\') {
#ifdef _WIN32
            _mkdir(cur.c_str());
#else
            ::mkdir(cur.c_str(), 0755);
#endif
        }
    }
    if (!cur.empty()) {
#ifdef _WIN32
        _mkdir(cur.c_str());
#else
        ::mkdir(cur.c_str(), 0755);
#endif
    }
}
static void tmp_dump_write(const std::string & dir, const std::string & fname,
                           const void * data, size_t bytes) {
    tmp_mkdirs(dir);
    if (!data || bytes == 0) return;
    const std::string path = dir + "/" + fname;
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) { LOG_ERROR("stream_moe: [tmp] dump open failed " << path); return; }
    const size_t wr = fwrite(data, 1, bytes, f);
    fclose(f);
    if (wr != bytes) LOG_ERROR("stream_moe: [tmp] dump short write " << path << " (" << wr << "/" << bytes << ")");
}
// Sidecar metadata JSON for an accompanying raw .bin: the tensor's own
// ne/nb/type/op/name so an OFFLINE tool can re-slice the raw bytes into
// per-expert columns without any contiguity assumption. .bin stays pure raw.
static void tmp_dump_meta(const std::string & dir, const std::string & fname,
                          const ggml_tensor * t) {
    if (!t) return;
    char j[512];
    const char * ty = ggml_type_name(t->type);
    snprintf(j, sizeof(j),
             "{\"ne\":[%lld,%lld,%lld,%lld],\"nb\":[%zu,%zu,%zu,%zu],"
             "\"type\":\"%s\",\"nbytes\":%zu,\"op\":\"%s\",\"name\":\"%s\"}\n",
             (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
             t->nb[0], t->nb[1], t->nb[2], t->nb[3],
             ty ? ty : "?", ggml_nbytes(t), ggml_op_name(t->op),
             t->name ? t->name : "");
    tmp_dump_write(dir, fname + ".json", j, strlen(j));
}
// Write a tensor's raw bytes + its metadata sidecar under one base name.
static void tmp_dump_tensor(const std::string & dir, const std::string & fname,
                            const ggml_tensor * t, const void * data, size_t bytes) {
    tmp_dump_write(dir, fname, data, bytes);
    tmp_dump_meta(dir, fname, t);
}
static std::string tmp_sanitize(const char * s) {
    if (!s || !*s) return "anon";
    std::string r;
    for (const char * p = s; *p; ++p) {
        const char ch = *p;
        r += (ch == '/' || ch == '\\' || ch == ':' || ch == '*' || ch == '?' ||
              ch == '"' || ch == '<' || ch == '>' || ch == '|') ? '_' : ch;
    }
    return r;
}
// Dump a captured node after execution. Entry side (cur/ids/weight slices) is
// dumped for mm nodes in full mode; exit data = the node's own output bytes.
static void tmp_dump_node(expert_scheduler & sched, const moe_model_topology_t & topo,
                          const std::vector<expert_handle_t> & pins, int32_t layer,
                          size_t seq, ggml_tensor * nd) {
    const tmp_dump_cfg_t & cfg = tmp_dump_cfg();
    if (!cfg.on || (cfg.layer >= 0 && layer != cfg.layer)) return;
    const bool is_out = nd->name && strstr(nd->name, "ffn_moe_out") != nullptr;
    if (cfg.out_only && !is_out) return;
    const bool is_mm = nd->op == GGML_OP_MUL_MAT_ID;
    if (cfg.mm_only && !is_mm && !is_out) return;   // mm_only: skip intermediate nodes
    char sub[64];
    snprintf(sub, sizeof(sub), "L%d", layer);
    const std::string dir = cfg.dir + "/" + sub;
    // Owner pool prefix (offline alignment key): the pool this data lives on /
    // was produced by. `cpu_` (pool 0) vs `gpu_` (any device pool). For an mm
    // the prefix follows the region its active set executed on (rescanned here
    // from the pinned slots - exec already ran, so use_sp is unambiguous);
    // weight slices use their own slot's pool (a mixed layer then produces
    // per-expert files under both prefixes, which is the whole point).
    uint32_t mm_pool = 0;
    if (is_mm) {
        const ggml_tensor * ids = nd->src[2];
        if (ids && ids->data) {
            for (int t = 0; t < ids->ne[1]; ++t) {
                for (int k = 0; k < ids->ne[0]; ++k) {
                    const int32_t e = MOE_ID_AT(ids, t, k);
                    if (e < 0 || e >= static_cast<int32_t>(topo.n_expert)) continue;
                    const int32_t slot = pin_slot(pins, (uint32_t)layer, (uint32_t)e);
                    if (slot < 0) continue;
                    const expert_scheduler::subpool_t * osp = sched.subpool_of_slot(slot);
                    if (osp && osp->pool != 0) { mm_pool = osp->pool; break; }
                }
                if (mm_pool != 0) break;
            }
        }
    }
    const char * mm_pre = mm_pool != 0 ? "gpu" : "cpu";
    const char * node_pre = (is_mm && mm_pool != 0) ? "gpu" : "cpu";
    char base[256];
    snprintf(base, sizeof(base), "i%03zu_%s_%s", seq, ggml_op_name(nd->op),
             tmp_sanitize(nd->name ? nd->name : "").c_str());
    if (is_mm && !cfg.out_only) {
        // routing ids always (column->expert map; the offline gate reads it);
        // activation + per-expert weight slices only in full mode.
        const ggml_tensor * ids = nd->src[2];
        if (ids && ids->data) {
            tmp_dump_tensor(dir, std::string(node_pre) + "_" + base + ".ids.bin", ids, ids->data, ggml_nbytes(ids));
        }
        if (!cfg.mm_only) {
        // entry: activation input + routing ids + resident weight column slices
        const ggml_tensor * cur = nd->src[1];
        if (cur && cur->data) {
            tmp_dump_tensor(dir, std::string(node_pre) + "_" + base + ".cur.bin", cur, cur->data, ggml_nbytes(cur));
        }
        // weight slice per active expert (SoA column slice at its slot); the
        // filename carries the expert's OWN pool prefix (mm_pre is the layer
        // burst owner; individual experts may still live elsewhere).
        const ggml_tensor * w = nd->src[0];
        if (w && w->name && ids && ids->data && topo.n_expert > 0) {
            std::vector<bool> done(topo.n_expert, false);
            for (int t = 0; t < ids->ne[1]; ++t) {
                for (int k = 0; k < ids->ne[0]; ++k) {
                    const int32_t e = MOE_ID_AT(ids, t, k);
                    if (e < 0 || e >= static_cast<int32_t>(topo.n_expert) || done[e]) continue;
                    done[e] = true;
                    const int32_t slot = pin_slot(pins, (uint32_t)layer, (uint32_t)e);
                    if (slot < 0) continue;
                    const expert_scheduler::subpool_t * sp = sched.subpool_of_slot(slot);
                    if (!sp) continue;
                    size_t col_off = 0, col_stride = 0; uint32_t ci = 0;
                    if (!sched.column_layout(*sp, w->name, col_off, col_stride, ci)) continue;
                    const uint8_t * p = sp->base + col_off +
                        static_cast<size_t>(slot - static_cast<int32_t>(sp->slot_begin)) * col_stride;
                    const char * pre = sp->pool != 0 ? "gpu" : "cpu";
                    char wf[256];
                    snprintf(wf, sizeof(wf), "%s_%s.w_e%d.bin", pre, base, e);
                    // A weight slice is one expert's compact column (stride
                    // bytes) of the full tensor - not the whole tensor. Emit
                    // the slice's own minimal meta (no ne/nb: offline use is
                    // per-expert byte comparison, not column re-slicing).
                    tmp_dump_write(dir, wf, p, col_stride);
                    char j[256];
                    snprintf(j, sizeof(j),
                             "{\"type\":\"%s\",\"nbytes\":%zu,\"expert\":%d,\"slice_of\":\"%s\"}\n",
                             ggml_type_name(w->type), col_stride, e, w->name ? w->name : "");
                    tmp_dump_write(dir, std::string(wf) + ".json", j, strlen(j));
                }
            }
        }
        }   // !cfg.mm_only
    }
    // exit: the node's own output bytes (full run only; out_only already filtered)
    if (nd->data) {
        tmp_dump_tensor(dir, std::string(node_pre) + "_" + base + ".bin", nd, nd->data, ggml_nbytes(nd));
    }
}

#ifdef STREAM_MOE_TEMP
// ---- closure structure dump (TEMP diagnostics) ----------------------------
// Prints the whole-layer closure as the chain path sees it (ex->compute: op /
// name / ne / nbytes / src role) plus the external leaves and view aliases that
// feed it, so the compact twin engine is written against the REAL captured
// graph rather than assumed topology. Env STREAM_MOE_TMP_CHAIN_DUMP_STRUCT=1,
// optional STREAM_MOE_TMP_CHAIN_DUMP_LAYER=<N> (default 0).
static void tmp_dump_chain_struct(const moe_layer_exec_t * ex) {
    if (!ex) return;
    fprintf(stderr, "[chain_struct] L%d closure: %zu compute nodes\n",
            ex->layer, ex->compute.size());
    for (size_t i = 0; i < ex->compute.size(); ++i) {
        const ggml_tensor * nd = ex->compute[i];
        if (!nd) { fprintf(stderr, "  [%zu] (null)\n", i); continue; }
        fprintf(stderr, "  [%zu] op=%-12s name=%-28s ne=[%lld,%lld,%lld,%lld] nb=%zu data=%p\n",
                i, ggml_op_name(nd->op),
                nd->name ? nd->name : "(anon)",
                (long long) nd->ne[0], (long long) nd->ne[1],
                (long long) nd->ne[2], (long long) nd->ne[3],
                ggml_nbytes(nd), (void*) nd->data);
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = nd->src[s];
            if (!src) continue;
            // role: is the src produced inside this closure (chain-internal) or
            // an external leaf (weight/cur/ids/scale from llama's side)?
            const char * role = "EXTERN";
            for (const auto * cn : ex->compute) if (cn == src) { role = "CHAIN"; break; }
            fprintf(stderr, "        s%d[%s] op=%-12s name=%-30s ne=[%lld,%lld,%lld,%lld] nb=%zu data=%p\n",
                    s, role, ggml_op_name(src->op),
                    src->name ? src->name : "(anon)",
                    (long long) src->ne[0], (long long) src->ne[1],
                    (long long) src->ne[2], (long long) src->ne[3],
                    ggml_nbytes(src), (void*) src->data);
        }
    }
    if (!ex->external_leaves.empty()) {
        fprintf(stderr, "  external leaves (%zu):\n", ex->external_leaves.size());
        for (const auto & el : ex->external_leaves) {
            fprintf(stderr, "    [%s] role=%-6s used by %-30s ne=[%lld,%lld,%lld] nb=%zu\n",
                    el.tensor && el.tensor->name ? el.tensor->name : "?",
                    el.role ? el.role : "?",
                    el.user ? el.user : "?",
                    (long long)(el.tensor ? el.tensor->ne[0] : 0),
                    (long long)(el.tensor ? el.tensor->ne[1] : 0),
                    (long long)(el.tensor ? el.tensor->ne[2] : 0),
                    el.tensor ? ggml_nbytes(el.tensor) : 0);
        }
    }
    if (!ex->view_aliases.empty()) {
        fprintf(stderr, "  view aliases (%zu):\n", ex->view_aliases.size());
        for (const auto & va : ex->view_aliases) {
            fprintf(stderr, "    view %-30s <- prod %-30s off=%lld\n",
                    va.view && va.view->name ? va.view->name : "(anon)",
                    va.prod && va.prod->name ? va.prod->name : "(anon)",
                    (long long) va.off);
        }
    }
    fflush(stderr);
}
#endif
// Per-device execution target (M2-2, docs/M2_DEVICE_EXECUTOR.md SS7.9): one
// cgraph + arena/stage buffers on a device pool. The CPU target is dev == null.
struct device_target_t {
    uint32_t               pool = 0;
    ggml_backend_t         be = nullptr;
    ggml_backend_buffer_t  arena = nullptr;      // chain intermediates (ex.result_bytes)
    ggml_backend_buffer_t  bump_arena = nullptr; // acc_d + bump temporaries (may alias arena)
    ggml_backend_buffer_t  stage = nullptr;      // uploaded cur/ids/weights/scale
    uint8_t *              arena_map = nullptr;
    uint8_t *              bump_arena_map = nullptr;
    uint8_t *              stage_map = nullptr;
    size_t                 arena_base_off = 0; // base offset inside arena buffer (0 or route_b scratch tail)
    size_t                 arena_used = 0;    // bump region (above result_bytes)
    size_t                 arena_size = 0;
    size_t                 stage_used = 0;
    size_t                 stage_size = 0;
    size_t                 acc_off = 0;       // acc_d[d_out, n_t] inside the arena
    ggml_backend_buffer_t  acc_buf = nullptr; // device accumulator buffer (arena or moe_out)
    void *                 acc_data = nullptr;
    ggml_tensor *          acc = nullptr;     // device accumulator shell (only when !p3a_will_run)
    ggml_tensor *          result = nullptr;  // single-target direct output shell
    ggml_cgraph *          gf = nullptr;
    ggml_tensor *          acc_cur = nullptr;        // latest chained view of acc for SET_ROWS / ADD_INPLACE
    bool                   moe_out_same_dev = false; // moe_out buffer is resident on this device
    bool                   supports_set_rows = false; // backend supports GGML_OP_SET_ROWS (F32 + I32)
    uint8_t *              stage_host_buf         = nullptr; // pinned host staging mirror (g_pinned_stage_h2d)
    size_t                 stage_host_cap         = 0;
    size_t                 stage_host_dirty_begin = 0;
    size_t                 stage_host_dirty_end   = 0;
    bool                   stage_can_async        = false;
    // Per-layer execution scratch consolidated onto the flat target entry.
    size_t                 pool_bump_bytes        = 0;
    double                 hw_tok_hits            = 0.0;
    uint32_t               hw_n_exp               = 0;
    std::chrono::steady_clock::time_point hw_submit_t0{};
    bool                   hw_probed              = false;
};

enum p3a_upload_kind_t : uint8_t {
    P3A_UP_NONE     = 0,
    P3A_UP_IDS_SLOT = 1,
    P3A_UP_IDS_EXP  = 2,
    P3A_UP_HOST_SRC = 3,
    P3A_UP_W_IDX    = 4,
    P3A_UP_W_NEW    = 5,
};

struct p3a_stage_upload_t {
    p3a_upload_kind_t   kind      = P3A_UP_NONE;
    size_t              stage_off = 0;
    size_t              nbytes    = 0;
    const ggml_tensor * host_src  = nullptr; // only for P3A_UP_HOST_SRC
};

struct chain_ctx_t {
    ggml_context *             ctx  = nullptr;
    ggml_backend_t             cpu  = nullptr;
    expert_scheduler *         sched = nullptr;
    const moe_model_topology_t * topo = nullptr;
    int32_t                    layer = -1;
    const std::vector<expert_handle_t> * pins = nullptr;
    ggml_cgraph *              gf = nullptr;
    const moe_layer_exec_t *   ex = nullptr;
    // Execution target (2026-09-08): dev == null -> CPU host arena; else the
    // device pool. Pool 0 is always CPU.
    device_target_t *          dev = nullptr;
    bool is_device() const { return dev != nullptr; }
    // in-flight bucket geometry (full-width today: w == ids->ne[0])
    int64_t                    w_b = 0;   // experts per token in this bucket
    int64_t                    n_t = 0;   // tokens (full-width == ids->ne[1])
    // grow-only per-layer scratch (ids/index/fold buffers + plan storage)
    exec_scratch_t *           scratch = nullptr;
    // fold_repl: skip the anonymous per-topk fold + moe_out on the graph and
    // produce them via append_expert_fold + exit memcpy instead. Off = the old
    // IDENTICAL whole-clone behaviour (bring-up gate).
    bool fold_repl = false;
    int64_t                 d_out = 0;
    int64_t                 n_slots = 0;          // full routed slot count (ids ne0)
    // (b) Per-round temporaries (fold pc/s/acc, gathers, cur gather) each get
    // their OWN backend buffer instead of a shared bump with a guessed size
    // (docs/DEVICE_DENSE_CLOSURE.md 3.8). Freed at the layer end.
    std::vector<ggml_backend_buffer_t> owned;
    ggml_backend_buffer_type_t         cpu_buft = nullptr;
    // P3-A graph persistence recording: logs every dynamic stage upload offset
    // into fixed inline array so cached hits perform zero heap allocations.
    static constexpr uint8_t k_p3a_upload_cap = 16;
    p3a_stage_upload_t * p3a_uploads   = nullptr;
    uint8_t *            p3a_n_uploads = nullptr;
    bool *               p3a_cacheable = nullptr;
    // Per-layer cache of D2H host copies for device-resident source leaves
    // read by CPU rounds (avoids re-copying `cur` once per CPU round).
    struct host_src_entry_t {
        const ggml_tensor * src = nullptr;
        uint8_t *           buf = nullptr;
    };
    static constexpr size_t k_host_src_cache_cap = 16;
    host_src_entry_t host_src_cache[k_host_src_cache_cap]{};
    size_t           host_src_cache_n = 0;
    // Pre-sized pinned host slab for CPU-round device-source leaves and deferred D2H list
    // (flushed after GPU Wave 0 submit so D2H overlaps with GPU compute on cudaStreamPerThread).
    uint8_t * cpu_leaf_pinned_base = nullptr;
    size_t    cpu_leaf_pinned_cap  = 0;
    size_t    cpu_leaf_pinned_used = 0;
    struct deferred_d2h_t {
        const ggml_tensor * src    = nullptr;
        uint8_t *           dst    = nullptr;
        size_t              nbytes = 0;
    };
    deferred_d2h_t deferred_d2h[k_host_src_cache_cap]{};
    size_t         deferred_d2h_n = 0;
};

// Fold / exit helpers live after bucket_build_t (they need bind_fresh).

// Exit fold (SS7.8): sum the per-target accumulators (host mirrors, already
// read back from devices) into moe_out. `accs` holds one [d_out, n_t] pointer
// per participating target (CPU acc first, then devices).
static bool layer_fold(const moe_layer_exec_t * ex, int64_t d_out, int64_t n_t,
                       const std::vector<const float *> & accs) {
    ggml_tensor * moe_out = nullptr;
    for (const auto * cn : ex->compute) {
        if (cn->name && strstr(cn->name, "ffn_moe_out") != nullptr) { moe_out = const_cast<ggml_tensor*>(cn); break; }
    }
    if (!moe_out || !moe_out->data) return true;
    const size_t slot = (size_t)(d_out * n_t);
    // moe_out may live on a device (C1 placement / per-device plan): fold on the
    // host, then write back backend-agnostically (iron rule, docs/GRAPH_PARTITION.md).
    // Sum order is unchanged, so a host moe_out is byte-identical to before.
    static thread_local std::vector<float> tl_fold_out;
    tl_fold_out.assign(slot, 0.0f);
    bool first = true;
    for (const float * a : accs) {
        if (!a) continue;
        for (size_t i = 0; i < slot; ++i) tl_fold_out[i] = first ? a[i] : tl_fold_out[i] + a[i];
        first = false;
    }
    tensor_write_host(moe_out, tl_fold_out.data(), 0, slot * sizeof(float));
    return true;
}

#ifdef STREAM_MOE_TEMP
static void trace_stage(int32_t layer, const char * stage);
#endif

// =============== compact-chain bucket engine (the only executor) ==========
// The ONLY whole-layer executor: the round list comes from build_mix_plan (see
// exec_layer_burst_chain_buckets). Each round is rebuilt COMPACT ([d, w_b,
// n_active]) - mm over the round's ids subset writing a compact dst, weightless
// twins narrowed to w_b - then folded over w_b and scatter-added into acc_d; the
// exit writes moe_out.
//
// Closure facts this relies on (gemma L0, verified by STREAM_MOE_TMP_CHAIN_DUMP_STRUCT):
//   chain tensors [d, n_k, n_t]; slot axis = ne1 (per-token routed slot); fold
//   ADD tree sums ne1 -> [d_out, n_t]; scale REPEAT node_56 [1,128,T] is full
//   (per-expert), GET_ROWS node_57 [1,w_b,T] gathers per (slot,token) by the
//   round expert ids; down mm cur = the round's own compact GLU twin (kernel
//   reads src1 col = slot % ne11 with ne11 = w_b).

// --- per-bucket compact state -----------------------------------------------
struct bucket_build_t {
    chain_ctx_t *          c = nullptr;
    const moe_layer_exec_t* ex = nullptr;
    // current round geometry: w_b = slots per active token, n_active = tokens
    int64_t w_b = 0, n_active = 0;
    // Identity-selection flags for the current round (docs/BUCKET_FAST_PATH):
    // tok_full  = n_active == n_t  -> the cur gather is identity;
    // cell_full = tok_full && w_b == n_k -> the weights gather is identity;
    // p3a_prefix_view = n_active == 1 && active slots are contiguous [0..w_b).
    bool tok_full = false, cell_full = false, p3a_prefix_view = false;
    // index of the closure node currently being cloned (== its out_off slot).
    // Twins write their compact output at the SAME out_off region as the main
    // full-width node (compact [d, w_b, n_t] <= full [d, n_k, n_t], so it stays
    // inside the verify-allocated byte range); the one-cgraph serial execution
    // makes bucket N+1's chain reuse bucket N's dead regions (M2 搂7.2.1).
    int64_t seq = -1;
    // routing ids (expert ids) for the bucket rows [w_b, n_active], t-major,
    // and slot-local translation [w_b, n_active] - scratch slices (stable until
    // the layer's graph_compute).
    int32_t *              ids_exp  = nullptr;
    int32_t *              ids_slot = nullptr;
    int32_t *              ids_w_idx = nullptr;
    const float *          w_data   = nullptr;
    const ggml_tensor *    ids = nullptr;     // main routing ids (read-only, full)
    const ggml_tensor *    ids_data = nullptr;   // full main ids data (read-only)
    int64_t ids_ne0 = 0, ids_ne1 = 0;
    // current round (mix_plan): r->off + a*width + s indexes the flat ids/scatter.
    // t_round[a] = original token of round column a (a order); order[i] = the
    // round column of tight column i (scatter_plan).
    const mix_round_t *        r = nullptr;
    uint32_t *                 t_round = nullptr;   // scratch slice (n_active)
    const uint32_t *           order   = nullptr;   // scatter_plan tight order
    const expert_scheduler::subpool_t * round_sp = nullptr; // owning subpool for this round
    // fixed-size per-round dedup tables (closure <= ~20 nodes, gathers <= ~4);
    // replaces the former unordered_maps (no per-round allocation).
    static constexpr int MAX_TWIN = 64, MAX_GATHER = 16;
    struct kv_t { const ggml_tensor * k; ggml_tensor * v; };
    kv_t twin_arr[MAX_TWIN];   int n_twin   = 0;
    kv_t gather_arr[MAX_GATHER]; int n_gather = 0;
    ggml_tensor * twin_get(const ggml_tensor * k) const {
        for (int i = 0; i < n_twin; ++i) if (twin_arr[i].k == k) return twin_arr[i].v;
        return nullptr;
    }
    void twin_put(const ggml_tensor * k, ggml_tensor * v) { twin_arr[n_twin++] = { k, v }; }
    ggml_tensor * gather_get(const ggml_tensor * k) const {
        for (int i = 0; i < n_gather; ++i) if (gather_arr[i].k == k) return gather_arr[i].v;
        return nullptr;
    }
    void gather_put(const ggml_tensor * k, ggml_tensor * v) { gather_arr[n_gather++] = { k, v }; }
    void clear_round() { n_twin = 0; n_gather = 0; }
    // flat plan accessors (round span r->off into the scratch plan storage)
    const mix_scatter_t & scat(uint32_t a, int64_t s) const {
        return c->scratch->plan_scatter[(size_t) r->off + (size_t) a * r->width + (size_t) s];
    }
    const int32_t & rid(uint32_t a, int64_t s) const {
        return c->scratch->plan_ids[(size_t) r->off + (size_t) a * r->width + (size_t) s];
    }
    // diagnostics: how many twin outputs landed in the arena vs heap fallback
    int64_t n_arena = 0, n_heap = 0;
    // small helper: fresh float buffer kept alive until graph_compute
    float * buf(size_t n) { return c->scratch->af32(n); }
    // Output region for the twin of the current closure node (b.seq). When the
    // layer has a verify layout the twin lands at arena + out_off[seq]; returns
    // nullptr if the layout is unavailable or the node has no slot -> caller
    // falls back to its own heap buffer.
    void * twin_out(size_t nbytes) {
        if (!ex || !ex->layout_ok || seq < 0 || seq >= (int64_t) ex->out_off.size() ||
            ex->out_off[(size_t) seq] < 0) return nullptr;
        const size_t need = (size_t) ex->out_off[(size_t) seq] + nbytes;
        void * base = moe_chain_fullalloc_buffer(need);
        return base ? static_cast<char*>(base) + ex->out_off[(size_t) seq] : nullptr;
    }
    // (b) Each per-round temporary gets its own backend buffer on the current
    // target's buft - no shared bump, nothing to size (the class of bug that
    // overran the f32 scratch). Freed at the layer end.
    void bind_owned(ggml_tensor * t, size_t nbytes) {
        chain_ctx_t & cc = *c;
        // Bump-allocate device temporaries out of the pre-sized grow-only
        // cc.dev->arena (avoids thousands of per-round vkAllocateMemory calls
        // and WDDM VRAM fragmentation). Fall back to owned buffer only on overflow.
        if (cc.dev && cc.dev->bump_arena) {
            const size_t off = (cc.dev->arena_used + 127u) & ~size_t(127u);
            if (off + nbytes <= cc.dev->arena_size) {
                t->buffer = cc.dev->bump_arena;
                t->data   = stmoe_buffer_offset(cc.dev->bump_arena, off);
                cc.dev->arena_used = off + nbytes;
                return;
            }
        } else if (!cc.dev && cc.scratch && nbytes > 0) {
            // Bump-allocate CPU temporaries out of pre-sized exec_scratch_t::f32
            // (64-byte relative alignment) to avoid per-round OS heap allocs/faults.
            const size_t nfloats = (nbytes + sizeof(float) - 1) / sizeof(float);
            const size_t aligned = (cc.scratch->f32_used + 15u) & ~size_t(15u);
            if (aligned + nfloats <= cc.scratch->f32.size()) {
                t->buffer = nullptr;
                t->data   = cc.scratch->f32.data() + aligned;
                cc.scratch->f32_used = aligned + nfloats;
                return;
            }
        }
        ggml_backend_buffer_type_t bt = cc.dev
            ? ggml_backend_buffer_get_type(cc.dev->arena) : cc.cpu_buft;
        ggml_backend_buffer_t b = bt ? ggml_backend_buft_alloc_buffer(bt, nbytes) : nullptr;
        if (!b) { t->data = nullptr; return; }
        cc.owned.push_back(b);
        t->buffer = b;
        t->data = cc.dev ? stmoe_buffer_offset(b, 0)
                         : ggml_backend_buffer_get_base(b);
    }
    // Bind a fresh output tensor to the current target. Layout tensors (twins)
    // use the verify plan slot (device arena at out_off / host full-alloc);
    // everything else (per-round temporaries) gets its own buffer.
    void bind_fresh(ggml_tensor * t, size_t nbytes, bool use_layout) {
        chain_ctx_t & cc = *c;
        if (use_layout) {
            if (cc.dev) {
                if (ex && ex->layout_ok && seq >= 0 &&
                    seq < (int64_t) ex->out_off.size() && ex->out_off[(size_t) seq] >= 0) {
                    t->buffer = cc.dev->arena;
                    t->data   = stmoe_buffer_offset(cc.dev->arena, cc.dev->arena_base_off + (size_t) ex->out_off[(size_t) seq]);
                    return;
                }
            } else {
                void * p = twin_out(nbytes);
                if (p) { t->data = p; return; }
            }
        }
        bind_owned(t, nbytes);
    }
};

// Reference an existing buffer region (chain twin / weight shell). `data` is a
// host pointer on CPU, or a fake device pointer (host_offset) on device; in
// device mode `buffer` is the owning backend buffer (no upload).
static ggml_tensor * bucket_ref_leaf(chain_ctx_t & c, enum ggml_type type,
                                     const int64_t ne[4], const size_t nb[4],
                                     void * data, ggml_backend_buffer_t buffer = nullptr) {
    ggml_tensor * l = ggml_new_tensor_4d(c.ctx, type, ne[0], ne[1], ne[2], ne[3]);
    for (int i = 0; i < 4; ++i) l->nb[i] = nb[i];
    l->data = data;
    if (c.dev) l->buffer = buffer;
    return l;
}

// Coalesce buffered control-plane stage uploads into one async H2D transfer
// right before graph submission (or before an intervening sync/D2D copy).
static void flush_stage_host(device_target_t * dev) {
    if (!dev || !dev->be || !dev->stage || !dev->stage_host_buf ||
        dev->stage_host_dirty_end <= dev->stage_host_dirty_begin) {
        return;
    }
    const size_t begin  = dev->stage_host_dirty_begin;
    const size_t nbytes = dev->stage_host_dirty_end - begin;
    ggml_tensor slice{};
    slice.type   = GGML_TYPE_I8;
    slice.ne[0]  = static_cast<int64_t>(nbytes);
    slice.ne[1]  = 1;
    slice.ne[2]  = 1;
    slice.ne[3]  = 1;
    slice.nb[0]  = 1;
    slice.nb[1]  = nbytes;
    slice.nb[2]  = nbytes;
    slice.nb[3]  = nbytes;
    slice.buffer = dev->stage;
    slice.data   = stmoe_buffer_offset(dev->stage, begin);
    ggml_backend_tensor_set_async(dev->be, &slice, dev->stage_host_buf + begin, 0, nbytes);
    dev->stage_host_dirty_begin = dev->stage_host_dirty_end = dev->stage_used;
}

// Leaf over host source data: CPU references it in place; device uploads it to
// the target staging buffer and binds the device tensor.
static ggml_tensor * bucket_upload_leaf(chain_ctx_t & c, enum ggml_type type,
                                        const int64_t ne[4], const size_t nb[4],
                                        const void * host_data,
                                        p3a_upload_kind_t up_kind = P3A_UP_NONE) {
    ggml_tensor * l = ggml_new_tensor_4d(c.ctx, type, ne[0], ne[1], ne[2], ne[3]);
    for (int i = 0; i < 4; ++i) l->nb[i] = nb[i];
    if (c.dev && host_data) {
        const size_t bytes = ggml_nbytes(l);
        const size_t off = (c.dev->stage_used + 127u) & ~size_t(127u);
        if (c.dev->stage_size > 0 && off + bytes > c.dev->stage_size) {
            LOG_ERROR("stream_moe: stage buffer overflow on pool " << c.dev->pool
                      << " (need " << off + bytes << ", cap " << c.dev->stage_size << ")");
            GGML_ASSERT(off + bytes <= c.dev->stage_size && "stage buffer overflow");
            return nullptr;
        }
        c.dev->stage_used = off + bytes;
        l->buffer = c.dev->stage;
        l->data   = stmoe_buffer_offset(c.dev->stage, off);
        if (c.dev->stage_can_async && c.dev->stage_host_buf && off + bytes <= c.dev->stage_host_cap) {
            if (c.dev->stage_host_dirty_end <= c.dev->stage_host_dirty_begin) {
                c.dev->stage_host_dirty_begin = off;
            }
            std::memcpy(c.dev->stage_host_buf + off, host_data, bytes);
            c.dev->stage_host_dirty_end = std::max(c.dev->stage_host_dirty_end, off + bytes);
            if (c.p3a_uploads && c.p3a_n_uploads) {
                if (up_kind != P3A_UP_NONE && *c.p3a_n_uploads < chain_ctx_t::k_p3a_upload_cap) {
                    c.p3a_uploads[(*c.p3a_n_uploads)++] = { up_kind, off, bytes, nullptr };
                } else if (c.p3a_cacheable) {
                    *c.p3a_cacheable = false;
                }
            }
        } else {
            flush_stage_host(c.dev);
            // Backend-agnostic upload into the stage buffer (iron rule). The fake
            // base pointer makes the stage buffer's set_tensor resolve `off`.
            tensor_write_host(l, host_data, 0, bytes);
            c.dev->stage_host_dirty_begin = c.dev->stage_host_dirty_end = c.dev->stage_used;
            if (c.p3a_cacheable) *c.p3a_cacheable = false;
        }
    } else {
        l->data = const_cast<void *>(host_data);
    }
    return l;
}

// Leaf over an EXISTING tensor source that may live on ANY backend (C1
// activations / routing weights after a `--dense-placement` on a device):
//   - device target: backend-agnostic read into the staging buffer;
//   - CPU target, host source: reference the source in place;
//   - CPU target, device source: backend-agnostic read into host scratch.
// Never dereference src->data on the host (iron rule, docs/GRAPH_PARTITION.md).
// The source geometry (ne) is a contiguous view of `src`, so a flat nbytes read
// is valid. This is the single entry point for "a leaf whose source device is
// not known statically" - do not reintroduce host `m->data` uploads.
static ggml_tensor * bucket_source_leaf(chain_ctx_t & c, const ggml_tensor * src,
                                        const int64_t ne[4], const size_t nb[4]) {
    ggml_tensor * l = ggml_new_tensor_4d(c.ctx, src->type, ne[0], ne[1], ne[2], ne[3]);
    for (int i = 0; i < 4; ++i) l->nb[i] = nb[i];
    const bool src_host = !src->buffer ||
        ggml_backend_buft_is_host(ggml_backend_buffer_get_type(src->buffer));
    const size_t bytes = ggml_nbytes(l);
    if (c.dev) {
        bool same_device = false;
        if (c.dev->be && src->buffer) {
            ggml_backend_dev_t s_dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(src->buffer));
            ggml_backend_dev_t d_dev = ggml_backend_get_device(c.dev->be);
            if (s_dev && d_dev && s_dev == d_dev) {
                same_device = true;
            }
        }
        if (same_device) {
            l->buffer    = src->buffer;
            l->data      = src->data;
            l->view_src  = src->view_src;
            l->view_offs = src->view_offs;
            return l;
        }
        const size_t off = (c.dev->stage_used + 127u) & ~size_t(127u);
        if (c.dev->stage_size > 0 && off + bytes > c.dev->stage_size) {
            LOG_ERROR("stream_moe: stage buffer overflow on pool " << c.dev->pool
                      << " (need " << off + bytes << ", cap " << c.dev->stage_size << ")");
            GGML_ASSERT(off + bytes <= c.dev->stage_size && "stage buffer overflow");
            return nullptr;
        }
        c.dev->stage_used = off + bytes;
        l->buffer = c.dev->stage;
        l->data   = stmoe_buffer_offset(c.dev->stage, off);
        if (src_host && src->data) {
            const void * src_host_ptr = src->data;
            if (c.dev->stage_can_async && c.dev->stage_host_buf && off + bytes <= c.dev->stage_host_cap) {
                if (c.dev->stage_host_dirty_end <= c.dev->stage_host_dirty_begin) {
                    c.dev->stage_host_dirty_begin = off;
                }
                std::memcpy(c.dev->stage_host_buf + off, src_host_ptr, bytes);
                c.dev->stage_host_dirty_end = std::max(c.dev->stage_host_dirty_end, off + bytes);
                if (c.p3a_uploads && c.p3a_n_uploads) {
                    if (*c.p3a_n_uploads < chain_ctx_t::k_p3a_upload_cap) {
                        c.p3a_uploads[(*c.p3a_n_uploads)++] = { P3A_UP_HOST_SRC, off, bytes, src };
                    } else if (c.p3a_cacheable) {
                        *c.p3a_cacheable = false;
                    }
                }
            } else {
                flush_stage_host(c.dev);
                tensor_write_host(l, src_host_ptr, 0, bytes);
                c.dev->stage_host_dirty_begin = c.dev->stage_host_dirty_end = c.dev->stage_used;
                if (c.p3a_cacheable) *c.p3a_cacheable = false;
            }
        } else if (tensor_resolve_buffer(src)) {
            flush_stage_host(c.dev);
            copy_tensor_d2d(src, l);
            c.dev->stage_host_dirty_begin = c.dev->stage_host_dirty_end = c.dev->stage_used;
            if (c.p3a_cacheable) *c.p3a_cacheable = false;
        } else {
            flush_stage_host(c.dev);
            std::vector<uint8_t> tmp(bytes);
            tensor_read_host(src, tmp.data(), 0, bytes);
            tensor_write_host(l, tmp.data(), 0, bytes);
            c.dev->stage_host_dirty_begin = c.dev->stage_host_dirty_end = c.dev->stage_used;
            if (c.p3a_cacheable) *c.p3a_cacheable = false;
        }
    } else if (src_host) {
        l->data = const_cast<void *>(src->data);
    } else {
        uint8_t * buf = nullptr;
        for (size_t ci = 0; ci < c.host_src_cache_n; ++ci) {
            if (c.host_src_cache[ci].src == src) {
                buf = c.host_src_cache[ci].buf;
                break;
            }
        }
        if (!buf) {
            if (c.cpu_leaf_pinned_base && bytes > 0) {
                const size_t aligned = (c.cpu_leaf_pinned_used + 63u) & ~size_t(63u);
                if (aligned + bytes <= c.cpu_leaf_pinned_cap) {
                    buf = c.cpu_leaf_pinned_base + aligned;
                    c.cpu_leaf_pinned_used = aligned + bytes;
                }
            }
            if (!buf) {
                buf = c.scratch->abytes(bytes);
            }
            if (c.deferred_d2h_n < chain_ctx_t::k_host_src_cache_cap) {
                c.deferred_d2h[c.deferred_d2h_n++] = { src, buf, bytes };
            } else {
                tensor_read_host(src, buf, 0, bytes);
            }
            if (c.host_src_cache_n < chain_ctx_t::k_host_src_cache_cap) {
                c.host_src_cache[c.host_src_cache_n++] = { src, buf };
            }
        }
        l->data = buf;
    }
    return l;
}

// Fold the round's experts: sum over the per-token expert axis (w_b) so the
// weighted output [d_out, w_b, n_active] becomes a per-token column
// [d_out, n_active]. Every intermediate/output is bound to the current target
// (CPU heap/fullalloc or the device arena).
static ggml_tensor * append_expert_fold(bucket_build_t & b, ggml_tensor * weighted, ggml_tensor * out_dest = nullptr, bool allow_zero_copy = true) {
    if (!weighted) return nullptr;
    chain_ctx_t & c = *b.c;
    const int64_t ne0 = weighted->ne[0];   // d_out
    const int64_t nw  = weighted->ne[1];   // w_b (experts per token)
    const int64_t nt  = weighted->ne[2];   // n_active tokens
    if (nw == 1 && !out_dest && allow_zero_copy && ggml_is_contiguous(weighted)) {
        // Zero-copy, zero-compute view: [d_out, 1, n_active] -> [d_out, n_active].
        ggml_tensor * v = ggml_reshape_2d(c.ctx, weighted, ne0, nt);
        if (!v) return nullptr;
        ggml_build_forward_expand(c.gf, v);
        return v;
    }
    // Fold path by size (docs/WORK_IN_PROGRESS P1b, measured 2026-09-09): small
    // folds keep the SUM_ROWS reduction (3 ops, low fixed cost - decode); large
    // folds use the per-k view+add chain (upstream fold shape, no CONT/SUM_ROWS;
    // ~1.5x faster at 2048 tokens, crossover ~16MB of weighted data). Both are
    // numerically equivalent within the relaxed gate (different sum order).
    const size_t fold_bytes = (size_t) nw * (size_t) ne0 * (size_t) nt * sizeof(float);
    bool use_add = nw >= 2 && fold_bytes >= (16u * 1024 * 1024);
#ifdef STREAM_MOE_TEMP
    if (std::getenv("STREAM_MOE_TMP_FOLD_ADD")) use_add = nw >= 2;
    if (std::getenv("STREAM_MOE_TMP_FOLD_SUM")) use_add = false;
#endif
    if (use_add) {
        // Ping-pong two [d_out, n_active] buffers across the per-expert adds.
        ggml_tensor * accA = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, ne0, nt);
        b.bind_fresh(accA, (size_t)(ne0 * nt) * sizeof(float), false);
        ggml_tensor * accB = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, ne0, nt);
        b.bind_fresh(accB, (size_t)(ne0 * nt) * sizeof(float), false);
        ggml_tensor * cur = ggml_view_2d(c.ctx, weighted, ne0, nt, weighted->nb[2], 0);
        for (int64_t s = 1; s < nw; ++s) {
            ggml_tensor * v = ggml_view_2d(c.ctx, weighted, ne0, nt,
                                           weighted->nb[2], (size_t) s * weighted->nb[1]);
            ggml_tensor * add = ggml_add(c.ctx, cur, v);
            ggml_tensor * dst = (out_dest && s == nw - 1) ? out_dest : ((s & 1) ? accA : accB);
            add->data   = dst->data;
            add->buffer = dst->buffer;
            ggml_build_forward_expand(c.gf, add);
            cur = add;
        }
        return cur;
    }
    ggml_tensor * p   = ggml_permute(c.ctx, weighted, 1, 0, 2, 3);   // view: [nw, d_out, n_active]
    ggml_tensor * pc  = ggml_cont(c.ctx, p);                         // contiguous [nw, d_out, n_active]
    b.bind_fresh(pc, (size_t)(nw * ne0 * nt) * sizeof(float), false);
    ggml_tensor * s   = ggml_sum_rows(c.ctx, pc);                    // [1, d_out, n_active]
    b.bind_fresh(s, (size_t)(ne0 * nt) * sizeof(float), false);
    ggml_tensor * acc = ggml_cont_2d(c.ctx, s, ne0, nt);             // [d_out, n_active]
    if (!acc) return nullptr;
    if (out_dest) {
        acc->buffer = out_dest->buffer;
        acc->data   = out_dest->data;
    } else {
        b.bind_fresh(acc, (size_t)(ne0 * nt) * sizeof(float), false);
    }
    ggml_build_forward_expand(c.gf, acc);
    return acc;
}

// ---- general index-gather (docs/BUCKET_EXEC_TOKEN_SUBSET.md SS2.1/2.1a) ------
// get_rows gathers the ROW axis (ne1) of a 2D source. Build a flat / 2D source
// leaf over `m->data`, an i32 index leaf in tight order, get_rows, reshape to
// the chain geometry. The reshape view carries the data dependency, so it is the
// consumer's src (a detached leaf would lose the edge).
static ggml_tensor * bucket_direct_leaf(bucket_build_t & b, const ggml_tensor * m,
                                        const int64_t ne[4], const size_t nb[4]) {
    // Identity selection (docs/BUCKET_FAST_PATH): the bucket's rectangle IS the
    // whole source grid, so the source is consumed directly instead of gathered.
    // CPU references it in place; a device needs a compact (contiguous) source
    // for the one-shot upload - callers fall back to the gather otherwise.
    chain_ctx_t & c = *b.c;
    return bucket_source_leaf(c, m, ne, nb);
}

static ggml_tensor * bucket_gather_per_slot(bucket_build_t & b, const ggml_tensor * m) {
    // m is a per-(slot, token) external leaf [1, n_k, n_t] (routing weights). A
    // mix_plan round selects an ARBITRARY (t,k) subset, so the affine k-slice no
    // longer applies: gather flat element offsets.
    chain_ctx_t & c = *b.c;
    const size_t esz = sizeof(float);
    // P3A compacted host weights (flex_route): upload directly into coalesced async stage
    // buffer, eliminating both blocking H2D writeback to w_leaf and ggml_get_rows.
    if (b.r == nullptr && b.w_data != nullptr) {
        int64_t wne[4] = { 1, b.w_b, b.n_active, 1 };
        size_t  wnb[4] = { esz, esz, (size_t) b.w_b * esz,
                           (size_t) b.w_b * (size_t) b.n_active * esz };
        return bucket_upload_leaf(c, GGML_TYPE_F32, wne, wnb, b.w_data, P3A_UP_W_NEW);
    }
    const bool m_contig = (m->nb[0] == esz && m->nb[1] == esz &&
                           m->nb[2] == (size_t) m->ne[1] * esz);
    // Identity: the round covers the whole (t,k) grid -> reference the source.
    if (b.cell_full && (!c.dev || m_contig)) {
        int64_t ne[4]; size_t nb[4];
        for (int i = 0; i < 4; ++i) { ne[i] = m->ne[i]; nb[i] = m->nb[i]; }
        return bucket_direct_leaf(b, m, ne, nb);
    }
    // P3A contiguous prefix (active slots [0..w_b) per token) -> zero-copy direct view.
    // For n_active > 1, requires m on the same device so bucket_source_leaf binds m->data
    // directly with original token stride m->nb[2] (no contiguous host-to-stage copy).
    if (b.p3a_prefix_view && m_contig && b.w_b <= m->ne[1]) {
        const bool m_same_dev = (c.dev && c.dev->be && m->buffer &&
                                 ggml_backend_buffer_get_type(m->buffer) ==
                                     ggml_backend_get_default_buffer_type(c.dev->be));
        if (b.n_active == 1 || m_same_dev) {
            int64_t ne[4] = { 1, b.w_b, b.n_active, 1 };
            const size_t t_stride = (b.n_active == 1) ? ((size_t) b.w_b * esz) : m->nb[2];
            size_t  nb[4] = { esz, esz, t_stride, t_stride * (size_t) b.n_active };
            return bucket_direct_leaf(b, m, ne, nb);
        }
    }
    // flat source [1, span] over m->data; index uses the tensor's real strides
    // so a strided view still works. span = max flat element index + 1.
    const size_t stride_k = m->nb[1], stride_t = m->nb[2];
    const size_t span = (stride_t * (size_t)(m->ne[2] ? m->ne[2] - 1 : 0) +
                         stride_k * (size_t)(m->ne[1] ? m->ne[1] - 1 : 0)) / esz + 1;
    int64_t sne[4] = { 1, (int64_t) span, 1, 1 };
    size_t  snb[4] = { esz, esz, span * esz, span * esz };
    ggml_tensor * flat = bucket_source_leaf(c, m, sne, snb);
    const int64_t n = (int64_t) b.w_b * b.n_active;
    int64_t ine[4] = { n, 1, 1, 1 };
    size_t  inb[4] = { 4, (size_t) n * 4, (size_t) n * 4, (size_t) n * 4 };
    ggml_tensor * idx_leaf = nullptr;
    if (b.r == nullptr && b.ids_w_idx != nullptr && m_contig) {
        idx_leaf = bucket_upload_leaf(c, GGML_TYPE_I32, ine, inb, b.ids_w_idx, P3A_UP_W_IDX);
    } else {
        int32_t * idx = c.scratch->a32((size_t) n);
        for (int64_t i = 0; i < b.n_active; ++i) {
            const uint32_t a = b.order[(size_t) i];
            for (int64_t s = 0; s < b.w_b; ++s) {
                const mix_scatter_t & sc = b.scat(a, s);
                idx[(size_t) i * b.w_b + (size_t) s] =
                    (int32_t)((sc.k * stride_k + sc.t * stride_t) / esz);
            }
        }
        idx_leaf = bucket_upload_leaf(c, GGML_TYPE_I32, ine, inb, idx);
    }
    ggml_tensor * gr = ggml_get_rows(c.ctx, flat, idx_leaf);
    b.bind_fresh(gr, (size_t) b.w_b * b.n_active * sizeof(float), false);
    return ggml_reshape_3d(c.ctx, gr, 1, b.w_b, b.n_active);
}

static ggml_tensor * bucket_gather_cur(bucket_build_t & b, const ggml_tensor * m) {
    // m is the shared activation [d, 1, n_t] (one column per token). Gather the
    // token axis in tight order -> [d, 1, n_active]. Token stride is m->nb[2]
    // (ne1 == 1); the 2D source leaf [d, n_t] uses it as the row stride.
    chain_ctx_t & c = *b.c;
    const int64_t d = m->ne[0], n_t = m->ne[2];
    const size_t  esz = sizeof(float);
    // Identity: the round covers every token -> reference the source.
    if (b.tok_full &&
        (!c.dev || (m->nb[0] == esz && m->nb[2] == (size_t) d * esz))) {
        int64_t ne[4] = { d, 1, n_t, 1 };
        size_t  nb[4] = { m->nb[0], m->nb[1], m->nb[2], m->nb[3] };
        return bucket_direct_leaf(b, m, ne, nb);
    }
    int64_t sne[4] = { d, n_t, 1, 1 };
    size_t  snb[4] = { m->nb[0], m->nb[2], m->nb[2] * (size_t) n_t,
                       m->nb[2] * (size_t) n_t };
    ggml_tensor * src2d = bucket_source_leaf(c, m, sne, snb);
    int32_t * idx = c.scratch->a32((size_t) b.n_active);
    for (int64_t i = 0; i < b.n_active; ++i) {
        idx[(size_t) i] = (int32_t) b.t_round[b.order[(size_t) i]];
    }
    int64_t ine[4] = { b.n_active, 1, 1, 1 };
    size_t  inb[4] = { 4, (size_t) b.n_active * 4, (size_t) b.n_active * 4,
                       (size_t) b.n_active * 4 };
    ggml_tensor * idx_leaf = bucket_upload_leaf(c, GGML_TYPE_I32, ine, inb, idx);
    ggml_tensor * gr = ggml_get_rows(c.ctx, src2d, idx_leaf);
    b.bind_fresh(gr, (size_t) d * b.n_active * sizeof(float), false);
    return ggml_reshape_3d(c.ctx, gr, d, 1, b.n_active);
}

// External leaf: per-slot [1,n_k,n_t] -> tight index-gather; otherwise a plain
// full leaf (expert weight tables / scale broadcast, untouched by bucketing).
// A C4 leaf replicated at closure analysis (small closure-used non-per-expert,
// e.g. gemma per-expert scale) binds the resident device copy - no re-upload.
static ggml_tensor * bucket_ext_leaf(bucket_build_t & b, const ggml_tensor * m) {
    chain_ctx_t & c = *b.c;
    const int64_t n_k = b.ids_ne0;
    if (m->ne[0] == 1 && m->ne[1] == n_k) {
        ggml_tensor * g = b.gather_get(m);
        if (!g) { g = bucket_gather_per_slot(b, m); b.gather_put(m, g); }
        return g;
    }
    if (c.dev) {
        // resident C4 lookup keys on the unwrapped producer root (verify
        // registered the weight leaf, not the reshape/view that consumes it)
        const ggml_tensor * root = m;
        int64_t off = 0;
        while (root && (root->op == GGML_OP_VIEW || root->op == GGML_OP_RESHAPE ||
                        root->op == GGML_OP_TRANSPOSE || root->op == GGML_OP_PERMUTE ||
                        root->op == GGML_OP_CONT)) {
            off += root->view_offs;
            root = root->src[0];
        }
        ggml_backend_buffer_t rbuf = nullptr;
        void* rdev = root ? stream_moe_backend_resident_leaf(c.dev->pool, root, &rbuf) : nullptr;
        if (rdev) {
            if (std::getenv("STREAM_MOE_DBG"))
                std::fprintf(stderr, "[leaf] bind resident %s\n", m->name ? m->name : "?");
            ggml_tensor * l = ggml_new_tensor_4d(c.ctx, m->type, m->ne[0], m->ne[1], m->ne[2], m->ne[3]);
            for (int i = 0; i < 4; ++i) l->nb[i] = m->nb[i];
            l->buffer = rbuf;
            l->data   = stmoe_buffer_offset(rbuf, static_cast<size_t>(off));
            return l;
        }
    }
    int64_t ne[4]; size_t nb[4];
    for (int i = 0; i < 4; ++i) { ne[i] = m->ne[i]; nb[i] = m->nb[i]; }
    return bucket_source_leaf(c, m, ne, nb);
}

// Leaf twin of a chain producer `p` (already built) narrowed to the bucket.
static ggml_tensor * bucket_twin_leaf(bucket_build_t & b, const ggml_tensor * p) {
    const ggml_tensor * t = b.twin_get(p);
    if (!t) return nullptr;
    int64_t ne[4]; size_t nb[4];
    for (int i = 0; i < 4; ++i) { ne[i] = t->ne[i]; nb[i] = t->nb[i]; }
    return bucket_ref_leaf(*b.c, t->type, ne, nb, t->data, t->buffer);
}

// Resolve a weightless clone's src[s]: a chain producer twin leaf, a view of a
// chain producer (data = producer twin + view byte offset along d), or an
// external data leaf (cur/ids/scale table). Views over hidden producers only
// slice along d (ne0) in this gemma closure (gate/up halves at view_offs 0 /
// n_ff*esize), so the twin view keeps the twin's ne[1..3]/nb and only slices d.
static ggml_tensor * bucket_src_leaf(bucket_build_t & b, const ggml_tensor * src) {
    // unwrap view/layout chain to the producer root, tracking byte offset
    const ggml_tensor * root = src;
    int64_t off = 0;
    while (root && (root->op == GGML_OP_VIEW || root->op == GGML_OP_RESHAPE ||
                    root->op == GGML_OP_TRANSPOSE || root->op == GGML_OP_PERMUTE ||
                    root->op == GGML_OP_CONT)) {
        off += root->view_offs;
        root = root->src[0];
    }
    if (root) {
        const ggml_tensor * t = b.twin_get(root);
        if (t) {
            int64_t ne[4]; size_t nb[4];
            for (int i = 0; i < 4; ++i) { ne[i] = t->ne[i]; nb[i] = t->nb[i]; }
            // apply the outermost view's d-slice: ne0 (d rows) from the src view
            ne[0] = src->ne[0];
            return bucket_ref_leaf(*b.c, t->type, ne, nb,
                                   static_cast<char*>(t->data) + off, t->buffer);
        }
    }
    // external leaf: cur (shared per token) / ids / scale table / weights
    return bucket_ext_leaf(b, src);
}

// Compact mm shell for the current bucket. `nd` is the main MUL_MAT_ID node.
// ids = the bucket's slot-local subset [w_b, n_active]; cur = chain twin leaf
// (down: the bucket's own compact GLU) or external shared cur (gate_up). dst =
// compact [d_out, w_b, n_active] region (NOT nd->data).
static ggml_tensor * append_mm_bucket(bucket_build_t & b, ggml_tensor * nd) {
    chain_ctx_t & c = *b.c;
    ggml_tensor * w   = const_cast<ggml_tensor*>(nd->src[0]);
    ggml_tensor * cur = const_cast<ggml_tensor*>(nd->src[1]);
    if (!b.ids_data) return nullptr;
    parsed_node_t pn = parse_weight_name(w->name);
    if (!pn.ok) return nullptr;
    uint32_t gidx = c.sched->group_of(pn.layer);
    if (gidx == static_cast<uint32_t>(-1)) return nullptr;

    // slot-local ids for the bucket rows (all tokens): reuse pool-region index.
    const expert_scheduler::subpool_t * sp = b.round_sp;
    if (!sp) {
        const int32_t se0 = (int32_t) b.ids_exp[0];
        const int32_t slot0 = pin_slot(*c.pins, pn.layer, (uint32_t) se0);
        if (slot0 < 0) return nullptr;
        sp = c.sched->subpool_of_slot(slot0);
    }
    if (!sp) return nullptr;
    size_t col_off = 0, col_stride = 0; uint32_t col_index = 0;
    if (!c.sched->column_layout(*sp, w->name, col_off, col_stride, col_index)) return nullptr;

    // ids leaf data already staged in b.ids_slot (slot - slot_begin), t-major
    // [w_b, n_active]; feed with the leaf's shape.
    int64_t ne_ids[4] = { b.w_b, b.n_active, 1, 1 };
    size_t nb_ids[4] = { 4, (size_t)(b.w_b) * 4, (size_t)(b.w_b * b.n_active) * 4, 0 };
    nb_ids[3] = nb_ids[2];
    ggml_tensor * ids_leaf = bucket_upload_leaf(c, GGML_TYPE_I32, ne_ids, nb_ids,
                                                b.ids_slot, P3A_UP_IDS_SLOT);

    const uint32_t sp_stride_slots = sp->n_slots + sp->n_scratch;
    ggml_tensor * w3d = ggml_new_tensor_3d(c.ctx, w->type, w->ne[0], w->ne[1], 1);
    w3d->ne[2] = static_cast<int32_t>(sp_stride_slots);
    w3d->nb[2] = col_stride;
    w3d->nb[3] = col_stride * sp_stride_slots;
    if (c.dev) {
        ggml_backend_buffer_t wbuf = reinterpret_cast<ggml_backend_buffer_t>(sp->dev_buf);
        w3d->buffer = wbuf;
        w3d->data   = stmoe_buffer_offset(wbuf, col_off);
    } else {
        w3d->data   = sp->base + col_off;
    }

    // cur: chain twin (down mm reads the bucket's own compact GLU) or external
    // shared cur leaf (gate_up, ne11 == 1 -> every bucket slot reads col 0).
    ggml_tensor * cur_leaf = nullptr;
    if (cur->op != GGML_OP_NONE) {
        cur_leaf = bucket_twin_leaf(b, cur);
    }
    if (!cur_leaf) {
        // External shared activation: gather the token axis (GPU shape: each
        // bucket owns its cur copy). Cached per round (gate + up mm share it).
        cur_leaf = b.gather_get(cur);
        if (!cur_leaf) { cur_leaf = bucket_gather_cur(b, cur); b.gather_put(cur, cur_leaf); }
        if (!cur_leaf) return nullptr;
    }
    ggml_tensor * mm = ggml_mul_mat_id(c.ctx, w3d, cur_leaf, ids_leaf);
    // compact dst [d_out, w_b, n_active]: pinned into the layer result arena at
    // this closure node's out_off (full-width region; compact is smaller so it
    // stays inside). Falls back to a per-bucket heap buffer when the layer has
    // no verify layout (then every bucket keeps its own copies - safe, just no
    // serial reuse).
    const size_t nf = (size_t)(w->ne[1] * b.w_b * b.n_active);
    b.bind_fresh(mm, nf * sizeof(float), true);
    // nb: contiguous compact layout (ggml_new_tensor_4d would not apply to an op)
    mm->nb[0] = 4;
    mm->nb[1] = (size_t)(w->ne[1]) * 4;
    mm->nb[2] = (size_t)(w->ne[1] * b.w_b) * 4;
    mm->nb[3] = mm->nb[2] * (size_t) b.n_active;
    ggml_build_forward_expand(c.gf, mm);
    b.twin_put(nd, mm);
    return mm;
}

// Compact weightless clone for the current bucket: same op/op_params as `nd`,
// slot axis narrowed to w_b, srcs resolved to bucket twins / compact leaves.
// fold_repl skips the anonymous fold + moe_out. REPEAT (per-expert scale) is
// full-width; GET_ROWS takes the bucket ids_exp subset (expert ids, t-major).
static ggml_tensor * append_op_bucket(bucket_build_t & b, ggml_tensor * nd) {
    chain_ctx_t & c = *b.c;
    const bool is_out = nd->name && strstr(nd->name, "ffn_moe_out") != nullptr;
    if (is_out || (nd->op == GGML_OP_ADD && !(nd->name && strstr(nd->name, "ffn_moe_"))))
        return nullptr;   // fold_repl: replaced by append_expert_fold / acc
    if (nd->op == GGML_OP_MUL_MAT_ID) return append_mm_bucket(b, nd);

    // GET_ROWS / REPEAT / MUL / GLU / ... : op clone with narrowed slot axis.
    int64_t ne[4]; size_t nb[4];
    for (int i = 0; i < 4; ++i) { ne[i] = nd->ne[i]; nb[i] = nd->nb[i]; }
    // narrow the slot axis to w_b. In this closure every chain weightless output
    // carries the per-token routed slot on ne1 ([d, n_k, n_t] or [1, n_k, n_t]);
    // fold-ADD outputs (token axis on ne1) and moe_out never reach this branch
    // (returned nullptr above). REPEAT node_56 is [1,128,n_t] (128 experts) and
    // is bucket-independent - its ne1 != n_k so it stays full width.
    const int64_t n_k = b.ids_ne0;
    if (nd->ne[1] == n_k && nd->ne[0] != n_k) ne[1] = b.w_b;
    // Token axis is ne2 for every chain tensor; narrow it to the round's active
    // token subset. (Fold/moe_out, which carry tokens on ne1, never reach here.)
    if (nd->ne[2] == b.ids_ne1) ne[2] = b.n_active;
    // contiguous compact dst (op outputs in this closure are f32)
    size_t nf = 1;
    for (int i = 0; i < 4; ++i) nf *= (size_t) ne[i];
    // rebuild contiguous nb for the compact dst
    nb[0] = 4;
    for (int i = 1; i < 4; ++i) nb[i] = nb[i-1] * (size_t) ne[i-1];

    ggml_tensor * cl = ggml_new_tensor_4d(c.ctx, nd->type, ne[0], ne[1], ne[2], ne[3]);
    for (int i = 0; i < 4; ++i) cl->nb[i] = nb[i];
    cl->op = nd->op;
    std::memcpy(cl->op_params, nd->op_params, GGML_MAX_OP_PARAMS);
    // per-src resolution. GET_ROWS src1 = ids: replace with the bucket ids_exp
    // subset (expert ids, i32, t-major [w_b, n_active]) - get_rows gathers rows
    // of the REPEAT scale table by expert id.
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        ggml_tensor * src = nd->src[s];
        if (!src) continue;
        ggml_tensor * lf = nullptr;
        if (nd->op == GGML_OP_GET_ROWS && s == 1 && src->type == GGML_TYPE_I32) {
            // ids leaf points at the scratch ids_exp (stable until graph_compute)
            int64_t sne[4] = { b.w_b, b.n_active, 1, 1 };
            size_t snb[4] = { 4, (size_t)(b.w_b) * 4, (size_t)(b.w_b * b.n_active) * 4, (size_t)(b.w_b * b.n_active) * 4 };
            lf = bucket_upload_leaf(c, GGML_TYPE_I32, sne, snb, b.ids_exp, P3A_UP_IDS_EXP);
#ifdef STREAM_MOE_TEMP
            if ([]() { static const bool v = std::getenv("STREAM_MOE_TMP_CHAIN_DEBUG") != nullptr; return v; }()) {
                const size_t n_exp = (size_t) b.w_b * b.n_active;
                int32_t mn = INT32_MAX, mx = INT32_MIN;
                for (size_t q = 0; q < n_exp; ++q) { mn = std::min(mn, b.ids_exp[q]); mx = std::max(mx, b.ids_exp[q]); }
                fprintf(stderr, "[chain_buckets] GET_ROWS ids_exp[%zu] range [%d,%d] src0=",
                        n_exp, mn, mx);
                fprintf(stderr, "%s", (nd->src[0] && nd->src[0]->name) ? nd->src[0]->name : "?");
                fprintf(stderr, " s0ne=[%lld,%lld,%lld,%lld] out_ne=[%lld,%lld,%lld]\n",
                        (long long) (nd->src[0] ? nd->src[0]->ne[0] : 0),
                        (long long) (nd->src[0] ? nd->src[0]->ne[1] : 0),
                        (long long) (nd->src[0] ? nd->src[0]->ne[2] : 0),
                        (long long) (nd->src[0] ? nd->src[0]->ne[3] : 0),
                        (long long) cl->ne[0], (long long) cl->ne[1], (long long) cl->ne[2]);
            }
#endif
        } else {
            lf = bucket_src_leaf(b, src);
        }
        if (!lf) return nullptr;
        cl->src[s] = lf;
    }
    const size_t cl_bytes = nf * sizeof(float);
    const bool can_reuse_layout = (cl_bytes <= ggml_nbytes(nd));
    b.bind_fresh(cl, cl_bytes, can_reuse_layout);
    ggml_build_forward_expand(c.gf, cl);
    b.twin_put(nd, cl);
    return cl;
}

// Build one bucket: walk the closure and produce the compact chain; returns the
// final (weighted) twin (the last before the anonymous fold when fold_repl).
// Each closure node's twin writes its compact output at arena + out_off[i]
// (same byte region the main full-width node occupies; compact is smaller, so
// it stays inside). In one serial cgraph bucket N+1's chain then reuses bucket
// N's dead regions (M2 搂7.2.1) - no per-bucket heap intermediates.
static ggml_tensor * append_bucket_chain_compact(bucket_build_t & b) {
    ggml_tensor * last = nullptr;
    for (size_t i = 0; i < b.ex->compute.size(); ++i) {
        ggml_tensor * nd = const_cast<ggml_tensor*>(b.ex->compute[i]);
        if (is_view_op(nd)) continue;
        b.seq = (int64_t) i;   // twin output slot == closure node's out_off
        ggml_tensor * t = nd->op == GGML_OP_MUL_MAT_ID ? append_mm_bucket(b, nd)
                                                       : append_op_bucket(b, nd);
        if (!t) continue;   // fold_repl: fold/moe_out return nullptr -> keep last
        last = t;
    }
    return last;
}

// Device graphs need every tensor's `buffer` set: vulkan resolves the buffer
// from tensor->buffer directly (ggml_vk_tensor_subbuffer), unlike the generic
// API which follows view_src. Our synthetic graph sets it on allocated tensors
// but not on ggml-created views (reshape/permute/view) - fill those from their
// root view_src.
static void fix_view_buffers(ggml_cgraph * gf) {
    auto root_buf = [](ggml_tensor * t) -> ggml_backend_buffer_t {
        while (t && t->buffer == nullptr && t->view_src) t = t->view_src;
        return t ? t->buffer : nullptr;
    };
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor * n = gf->nodes[i];
        if (n->buffer == nullptr && n->view_src) n->buffer = root_buf(n->view_src);
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            ggml_tensor * src = n->src[s];
            if (src && src->buffer == nullptr && src->view_src) src->buffer = root_buf(src->view_src);
        }
    }
}

#ifdef STREAM_MOE_TEMP
static void dbg_leaf6(const char * where, int32_t layer);
#endif

enum p3a_moe_mode_t : uint8_t {
    P3A_PURE_MOE_ONLY      = 0,
    P3A_PURE_MOE_TAIL      = 1,
    P3A_PURE_MOE_TAIL_HEAD = 2,
    P3A_MIXED_MOE          = 3,
};

struct p3a_slot_id_t {
    const void * chain_key = nullptr;
    int32_t      layer     = -1;
    uint8_t      mode      = 0;
    uint8_t      n_t       = 0;
    uint8_t      w_eff     = 0;
    uint8_t      w_gather  = 0;

    bool operator==(const p3a_slot_id_t & o) const {
        return chain_key == o.chain_key && layer == o.layer && mode == o.mode &&
               n_t == o.n_t && w_eff == o.w_eff && w_gather == o.w_gather;
    }
};

struct p3a_slot_hash_t {
    size_t operator()(const p3a_slot_id_t & s) const {
        size_t h = std::hash<const void *>{}(s.chain_key);
        h ^= std::hash<int32_t>{}(s.layer) * 0x9e3779b97f4a7c15ull + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<uint8_t>{}(s.mode) * 0xbf58476d1ce4e5b9ull + (h << 6) + (h >> 2);
        h ^= std::hash<uint8_t>{}(s.n_t) * 0x94d049bb133111ebull + (h << 6) + (h >> 2);
        h ^= std::hash<uint8_t>{}(s.w_eff) * 0x517cc1b727220a95ull + (h << 6) + (h >> 2);
        h ^= std::hash<uint8_t>{}(s.w_gather) * 0x2545f4914f6cdd1dull + (h << 6) + (h >> 2);
        return h;
    }
};

struct p3a_closure_slot_id_t {
    const void * chain_key = nullptr;
    int32_t      layer     = -1;

    bool operator==(const p3a_closure_slot_id_t & o) const {
        return chain_key == o.chain_key && layer == o.layer;
    }
};

struct p3a_closure_slot_hash_t {
    size_t operator()(const p3a_closure_slot_id_t & s) const {
        size_t h = std::hash<const void *>{}(s.chain_key);
        h ^= std::hash<int32_t>{}(s.layer) * 0x9e3779b97f4a7c15ull + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

struct p3a_closure_meta_t {
    int                      build_id             = -1;
    const moe_layer_exec_t * ex                   = nullptr;
    uint32_t                 n_k                  = 0;
    uint32_t                 n_t                  = 0;
    size_t                   lsum                 = 0;
    size_t                   max_out              = 0;
    const ggml_tensor *      ids                  = nullptr;
    int64_t                  d_out                = 0;
    int64_t                  d_in                 = 0;
    size_t                   ext_ref              = 0;
    int                      n_per_slot           = 0;
    size_t                   extra_per_active_f32 = 0;
    ggml_tensor *            moe_out              = nullptr;
    bool                     moe_out_host         = false;
    bool                     moe_out_contiguous   = false;
    bool                     zero_safe            = false;
};

struct p3a_tier2_slot_id_t {
    const void *   chain_key  = nullptr;
    int32_t        layer      = -1;
    int32_t        next_layer = -1;
    ggml_backend_t be         = nullptr;
    uint8_t        fuse_ctx   = 0; // 0 = p3a_pure, 1 = p3a_mixed_fold

    bool operator==(const p3a_tier2_slot_id_t & o) const {
        return chain_key == o.chain_key && layer == o.layer &&
               next_layer == o.next_layer && be == o.be && fuse_ctx == o.fuse_ctx;
    }
};

struct p3a_tier2_slot_hash_t {
    size_t operator()(const p3a_tier2_slot_id_t & s) const {
        size_t h = std::hash<const void *>{}(s.chain_key);
        h ^= std::hash<int32_t>{}(s.layer) * 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= std::hash<int32_t>{}(s.next_layer) * 0xbf58476d1ce4e5b9ull + (h << 6) + (h >> 2);
        h ^= std::hash<ggml_backend_t>{}(s.be) * 0x94d049bb133111ebull + (h << 6) + (h >> 2);
        h ^= std::hash<uint8_t>{}(s.fuse_ctx) + (h << 6) + (h >> 2);
        return h;
    }
};

struct tier2_fusion_check_t {
    bool   can_fuse_tail = false;
    bool   can_fuse_head = false;
    size_t tail_need     = 0;
    size_t head_need     = 0;
};

struct p3a_tier2_meta_t {
    int                                  build_id        = -1;
    bool                                 moe_out_same_dev = false;
    const moe_layer_plan_t *             plan_tail       = nullptr;
    const moe_layer_plan_t *             plan_head_next  = nullptr;
    int                                  base_nodes      = 0;
    int                                  graph_cap       = 0;
    tier2_fusion_check_t                 tier2{};
    bool                                 tail_overflow   = false;
    std::vector<const route_b_relay_t *> incoming_relays;
    std::vector<const route_b_relay_t *> outgoing_relays;
};

struct p3a_moe_key_t {
    int                      build_id         = -1;
    int32_t                  layer            = -1;
    int32_t                  next_layer       = -1;
    uint8_t                  mode             = 0;
    uint32_t                 pool             = 0;
    ggml_backend_t           be               = nullptr;
    void *                   subpool_dev_buf  = nullptr;
    uint32_t                 sp_stride_slots  = 0;
    uint32_t                 n_k              = 0;
    uint32_t                 w_eff            = 0;
    uint32_t                 n_t              = 0;
    ggml_backend_buffer_t    arena            = nullptr;
    ggml_backend_buffer_t    bump_arena       = nullptr;
    size_t                   arena_base_off   = 0;
    size_t                   acc_off          = 0;
    ggml_backend_buffer_t    stage            = nullptr;
    void *                   moe_out_data     = nullptr;
    const moe_layer_exec_t * ex               = nullptr;
    bool                     direct_out       = false;
    bool                     moe_out_same_dev = false;
    uint8_t                  w_mode           = 0;

    bool operator==(const p3a_moe_key_t & o) const {
        return build_id == o.build_id && layer == o.layer && next_layer == o.next_layer &&
               mode == o.mode && pool == o.pool && be == o.be &&
               subpool_dev_buf == o.subpool_dev_buf && sp_stride_slots == o.sp_stride_slots &&
               n_k == o.n_k && w_eff == o.w_eff && n_t == o.n_t && arena == o.arena &&
               bump_arena == o.bump_arena &&
               arena_base_off == o.arena_base_off && acc_off == o.acc_off &&
               stage == o.stage && moe_out_data == o.moe_out_data && ex == o.ex &&
               direct_out == o.direct_out && moe_out_same_dev == o.moe_out_same_dev &&
               w_mode == o.w_mode;
    }
};

struct p3a_moe_entry_t {
    p3a_moe_key_t                                       key{};
    ggml_context *                                      pctx          = nullptr;
    ggml_cgraph *                                       gf            = nullptr;
    ggml_tensor *                                       result_tensor = nullptr;
    std::array<p3a_stage_upload_t, chain_ctx_t::k_p3a_upload_cap> uploads{};
    uint8_t                                             n_uploads     = 0;
};

struct p3a_fold_key_t {
    int                   build_id   = -1;
    int32_t               layer      = -1;
    int32_t               next_layer = -1;
    uint8_t               fuse_mode  = 0;
    ggml_backend_t        be         = nullptr;
    ggml_backend_buffer_t moe_buf    = nullptr;
    void *                moe_data   = nullptr;
    ggml_backend_buffer_t acc_buf    = nullptr;
    void *                acc_data   = nullptr;
    int64_t               d_out      = 0;
    uint32_t              n_t        = 0;

    bool operator==(const p3a_fold_key_t & o) const {
        return build_id == o.build_id && layer == o.layer && next_layer == o.next_layer &&
               fuse_mode == o.fuse_mode && be == o.be &&
               moe_buf == o.moe_buf && moe_data == o.moe_data &&
               acc_buf == o.acc_buf && acc_data == o.acc_data &&
               d_out == o.d_out && n_t == o.n_t;
    }
};

struct p3a_fold_entry_t {
    p3a_fold_key_t key{};
    ggml_context * pctx     = nullptr;
    ggml_cgraph *  gf       = nullptr;
    ggml_tensor *  moe_leaf = nullptr;
    ggml_tensor *  acc_leaf = nullptr;
};

struct p3a_graph_cache_t {
    std::mutex mu;
    std::unordered_map<p3a_slot_id_t, p3a_moe_entry_t,  p3a_slot_hash_t> moe_entries;
    std::unordered_map<p3a_slot_id_t, p3a_fold_entry_t, p3a_slot_hash_t> fold_entries;
    // Persistent backing buffers per slot so rebuilding pctx across build_id changes
    // preserves cgraph->nodes[0] (ggml-cuda's CUDA graph cache key), allowing
    // cudaGraphExecUpdate (~13 us) instead of cudaGraphInstantiate (~260 us).
    // Uninitialized raw byte backing for ggml_init(mem_buffer). ggml_init,
    // ggml_new_graph_custom, and ggml_new_tensor_impl initialize every allocated
    // object themselves, avoiding cold zero-fill page faults and warm full-buffer
    // memset on p3a cache misses.
    struct raw_buf_t {
        std::unique_ptr<uint8_t[]> ptr;
        size_t                     len = 0;

        explicit raw_buf_t(size_t n) : ptr(n ? new uint8_t[n] : nullptr), len(n) {}
        uint8_t * data() noexcept { return ptr.get(); }
        size_t    size() const noexcept { return len; }
        void ensure(size_t min_bytes) {
            if (len < min_bytes) {
                ptr.reset(new uint8_t[min_bytes]);
                len = min_bytes;
            }
        }
    };
    std::unordered_map<p3a_slot_id_t, std::shared_ptr<raw_buf_t>, p3a_slot_hash_t> moe_backing;
    std::unordered_map<p3a_slot_id_t, std::shared_ptr<raw_buf_t>, p3a_slot_hash_t> fold_backing;
    std::unordered_map<p3a_closure_slot_id_t, std::shared_ptr<const p3a_closure_meta_t>, p3a_closure_slot_hash_t> closure_metas;
    std::unordered_map<p3a_tier2_slot_id_t, std::shared_ptr<const p3a_tier2_meta_t>, p3a_tier2_slot_hash_t> tier2_metas;

    ~p3a_graph_cache_t() {
        clear_all();
    }

    void clear_all() {
        std::lock_guard<std::mutex> lk(mu);
        for (auto & kv : moe_entries) {
            if (kv.second.pctx) ggml_free(kv.second.pctx);
        }
        moe_entries.clear();
        for (auto & kv : fold_entries) {
            if (kv.second.pctx) ggml_free(kv.second.pctx);
        }
        fold_entries.clear();
        moe_backing.clear();
        fold_backing.clear();
        closure_metas.clear();
        tier2_metas.clear();
    }

    void invalidate_chain(const void * chain_key) {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = moe_entries.begin(); it != moe_entries.end();) {
            if (it->first.chain_key == chain_key) {
                if (it->second.pctx) ggml_free(it->second.pctx);
                it = moe_entries.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = fold_entries.begin(); it != fold_entries.end();) {
            if (it->first.chain_key == chain_key) {
                if (it->second.pctx) ggml_free(it->second.pctx);
                it = fold_entries.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = moe_backing.begin(); it != moe_backing.end();) {
            if (it->first.chain_key == chain_key) it = moe_backing.erase(it);
            else ++it;
        }
        for (auto it = fold_backing.begin(); it != fold_backing.end();) {
            if (it->first.chain_key == chain_key) it = fold_backing.erase(it);
            else ++it;
        }
        for (auto it = closure_metas.begin(); it != closure_metas.end();) {
            if (it->first.chain_key == chain_key) it = closure_metas.erase(it);
            else ++it;
        }
        for (auto it = tier2_metas.begin(); it != tier2_metas.end();) {
            if (it->first.chain_key == chain_key) it = tier2_metas.erase(it);
            else ++it;
        }
    }

    std::shared_ptr<raw_buf_t> prepare_moe_backing(const p3a_slot_id_t & id, size_t min_bytes) {
        std::lock_guard<std::mutex> lk(mu);
        auto eit = moe_entries.find(id);
        if (eit != moe_entries.end()) {
            if (eit->second.pctx) {
                ggml_free(eit->second.pctx);
                eit->second.pctx = nullptr;
                eit->second.gf = nullptr;
            }
            moe_entries.erase(eit);
        }
        auto & buf = moe_backing[id];
        if (!buf) {
            buf = std::make_shared<raw_buf_t>(min_bytes);
        } else {
            buf->ensure(min_bytes);
        }
        return buf;
    }

    std::shared_ptr<raw_buf_t> prepare_fold_backing(const p3a_slot_id_t & id, size_t min_bytes) {
        std::lock_guard<std::mutex> lk(mu);
        auto eit = fold_entries.find(id);
        if (eit != fold_entries.end()) {
            if (eit->second.pctx) {
                ggml_free(eit->second.pctx);
                eit->second.pctx = nullptr;
                eit->second.gf = nullptr;
            }
            fold_entries.erase(eit);
        }
        auto & buf = fold_backing[id];
        if (!buf) {
            buf = std::make_shared<raw_buf_t>(min_bytes);
        } else {
            buf->ensure(min_bytes);
        }
        return buf;
    }

    bool find_moe(const p3a_slot_id_t & id, const p3a_moe_key_t & key, p3a_moe_entry_t & out) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = moe_entries.find(id);
        if (it == moe_entries.end() || !(it->second.key == key)) return false;
        out = it->second;
        return true;
    }

    void store_moe(const p3a_slot_id_t & id, p3a_moe_entry_t && entry) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = moe_entries.find(id);
        if (it != moe_entries.end()) {
            if (it->second.pctx) ggml_free(it->second.pctx);
            it->second = std::move(entry);
        } else {
            moe_entries.emplace(id, std::move(entry));
        }
    }

    bool find_fold(const p3a_slot_id_t & id, const p3a_fold_key_t & key, p3a_fold_entry_t & out) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = fold_entries.find(id);
        if (it == fold_entries.end() || !(it->second.key == key)) return false;
        out = it->second;
        return true;
    }

    void store_fold(const p3a_slot_id_t & id, p3a_fold_entry_t && entry) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = fold_entries.find(id);
        if (it != fold_entries.end()) {
            if (it->second.pctx) ggml_free(it->second.pctx);
            it->second = std::move(entry);
        } else {
            fold_entries.emplace(id, std::move(entry));
        }
    }

    std::shared_ptr<const p3a_closure_meta_t> find_closure_meta(
            const p3a_closure_slot_id_t & id, int build_id, const moe_layer_exec_t * ex,
            uint32_t n_k, uint32_t n_t) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = closure_metas.find(id);
        if (it == closure_metas.end()) return nullptr;
        const auto & m = it->second;
        if (m->build_id != build_id || m->ex != ex || m->n_k != n_k || m->n_t != n_t) return nullptr;
        return m;
    }

    void store_closure_meta(const p3a_closure_slot_id_t & id,
                            const std::shared_ptr<const p3a_closure_meta_t> & m) {
        std::lock_guard<std::mutex> lk(mu);
        closure_metas[id] = m;
    }

    std::shared_ptr<const p3a_tier2_meta_t> find_tier2_meta(
            const p3a_tier2_slot_id_t & id, int build_id, bool moe_out_same_dev,
            const moe_layer_plan_t * plan_tail, const moe_layer_plan_t * plan_head_next,
            int base_nodes, int graph_cap) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = tier2_metas.find(id);
        if (it == tier2_metas.end()) return nullptr;
        const auto & m = it->second;
        if (m->build_id != build_id || m->moe_out_same_dev != moe_out_same_dev ||
            m->plan_tail != plan_tail || m->plan_head_next != plan_head_next ||
            m->base_nodes != base_nodes || m->graph_cap != graph_cap) {
            return nullptr;
        }
        return m;
    }

    void store_tier2_meta(const p3a_tier2_slot_id_t & id,
                          const std::shared_ptr<const p3a_tier2_meta_t> & m) {
        std::lock_guard<std::mutex> lk(mu);
        tier2_metas[id] = m;
    }
};

static uint64_t next_p3a_graph_uid() {
    // Monotonic non-zero UID per cached P3-A cgraph so ggml-cuda hits its O(1)
    // cgraph->uid == graph->uid fast path instead of re-checking compatibility
    // and memcmp'ing every node_properties entry on every layer launch.
    static std::atomic<uint64_t> g_uid{ 1 };
    uint64_t id = g_uid.fetch_add(1, std::memory_order_relaxed);
    if (id == 0) {
        id = g_uid.fetch_add(1, std::memory_order_relaxed);
    }
    return id;
}

static p3a_graph_cache_t g_p3a_cache;

void moe_exec_invalidate_chain_cache(const void * chain_key) {
    g_p3a_cache.invalidate_chain(chain_key);
}

// Cached per-device GGML_OP_SET_ROWS support probe (H4).
static bool dev_supports_set_rows(ggml_backend_dev_t bdev, ggml_context * ctx, int64_t d_out) {
    if (!bdev) return false;
    static std::mutex s_mu;
    static std::vector<std::pair<ggml_backend_dev_t, bool>> s_cache;
    {
        std::lock_guard<std::mutex> lk(s_mu);
        for (const auto & kv : s_cache) {
            if (kv.first == bdev) return kv.second;
        }
    }
    ggml_tensor * probe_a  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, 1);
    ggml_tensor * probe_b  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, 1);
    ggml_tensor * probe_c  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_tensor * probe_sr = ggml_set_rows(ctx, probe_a, probe_b, probe_c);
    const bool ok = ggml_backend_dev_supports_op(bdev, probe_sr);
    {
        std::lock_guard<std::mutex> lk(s_mu);
        for (const auto & kv : s_cache) {
            if (kv.first == bdev) return kv.second;
        }
        s_cache.emplace_back(bdev, ok);
    }
    return ok;
}

// Per-thread fast guard so register_pool_device_name is called once per pool/sched (H8).
static inline void sched_register_pool_fast(expert_scheduler & sched, uint32_t pool, ggml_backend_t be) {
    if (!be) return;
    static thread_local const expert_scheduler * tl_sched = nullptr;
    static thread_local uint64_t                 tl_mask  = 0;
    if (tl_sched != &sched) {
        tl_sched = &sched;
        tl_mask  = 0;
    }
    if (pool < 64u && (tl_mask & (1ull << pool)) != 0) return;
    const char * bname = ggml_backend_name(be);
    if (bname && bname[0] != '\0') sched.register_pool_device_name(pool, bname);
    if (pool < 64u) tl_mask |= (1ull << pool);
}

// Verify that padding skipped slots with ids_slot = -1 produces strictly 0.0f
// outputs in GPU MoE(L) (disallows per-expert ADD_ID/ADD biases inside closure).
static bool closure_zero_safe(const moe_layer_exec_t * ex) {
    if (!ex) return false;
    for (const ggml_tensor * nd : ex->compute) {
        if (!nd || is_alias_op(nd)) continue;
        const bool is_out = nd->name && std::strstr(nd->name, "ffn_moe_out") != nullptr;
        if (is_out || (nd->op == GGML_OP_ADD && !(nd->name && std::strstr(nd->name, "ffn_moe_")))) {
            continue;
        }
        if (nd->op == GGML_OP_ADD_ID || nd->op == GGML_OP_ADD) {
            return false;
        }
    }
    return true;
}

static tier2_fusion_check_t check_tier2_fusion(
        int32_t layer,
        ggml_backend_t be,
        const std::string & dev_name,
        bool moe_out_same_dev,
        const moe_layer_plan_t * plan_tail,
        const moe_layer_plan_t * plan_head_next,
        int base_nodes,
        int graph_cap,
        bool * out_tail_overflow = nullptr) {
    tier2_fusion_check_t res{};
    if (out_tail_overflow) *out_tail_overflow = false;
    if (!be || !moe_out_same_dev || !plan_tail || plan_tail->tail.empty()) {
        return res;
    }
    if (!is_segment_on_device(plan_tail->tail, dev_name)) {
        return res;
    }
    for (const auto * nd : plan_tail->tail) {
        if (!nd || is_alias_op(nd) || nd->op == GGML_OP_NONE) continue;
        if (!ggml_backend_supports_op(be, nd)) return res;
    }
    for (const auto * nd : plan_tail->tail) {
        if (!nd || !nd->data || nd->op == GGML_OP_NONE) continue;
        if (is_alias_op(nd) && !is_backend_local_alias(nd, be)) continue;
        ++res.tail_need;
    }
    if (base_nodes + static_cast<int>(res.tail_need) > graph_cap) {
        if (out_tail_overflow) *out_tail_overflow = true;
        return res;
    }
    res.can_fuse_tail = true;

    if (plan_head_next && !plan_head_next->head.empty()) {
        bool ok = is_segment_on_device(plan_head_next->head, dev_name);
        if (ok) {
            for (const auto * nd : plan_head_next->head) {
                if (!nd || nd->op == GGML_OP_NONE) continue;
                if (is_alias_op(nd)) {
                    if (is_backend_local_alias(nd, be)) ++res.head_need;
                    continue;
                }
                if (!nd->data || !ggml_backend_supports_op(be, nd)) {
                    ok = false;
                    break;
                }
                ++res.head_need;
            }
        }
        if (ok && base_nodes + static_cast<int>(res.tail_need + res.head_need) > graph_cap) {
            static bool head_overflow_logged = false;
            if (!head_overflow_logged) {
                head_overflow_logged = true;
                fprintf(stderr, "[tier2] head overflow L%d: need %zu nodes, capacity %d; "
                                "falling back to a separate head\n",
                        layer, static_cast<size_t>(base_nodes) + res.tail_need + res.head_need, graph_cap);
            }
            ok = false;
        }
#ifdef STREAM_MOE_TEMP
        if (std::getenv("STREAM_MOE_TMP_NO_HEAD_FUSE")) ok = false;
#endif
        res.can_fuse_head = ok && !router_dump_enabled();
    }
    return res;
}

static void dispatch_tier2_incoming_relays(
        int32_t layer,
        int32_t next_layer,
        bool can_fuse_head,
        const std::string & dev_name,
        const moe_layer_plan_t * plan_tail,
        const moe_layer_plan_t * plan_head_next,
        std::unordered_set<const route_b_relay_t *> & executed_relays,
        ggml_backend_t cpu,
        ggml_backend_t dbg_be = nullptr) {
    (void) dbg_be;
    static thread_local std::unordered_set<const ggml_tensor *> tl_fused_graph_nodes;
    tl_fused_graph_nodes.clear();
    if (plan_tail) {
        for (const auto * nd : plan_tail->tail) {
            if (nd) tl_fused_graph_nodes.insert(nd);
        }
    }
    if (can_fuse_head) {
        if (plan_head_next) {
            for (const auto * nd : plan_head_next->head) {
                if (nd) tl_fused_graph_nodes.insert(nd);
            }
        }
        const moe_layer_exec_t * ex_head = moe_chain_layer_exec(next_layer);
        if (ex_head) fix_layer_input_layouts(ex_head);
    }

    relay_scope_t rs;
    rs.layer        = layer;
    rs.layer_head   = can_fuse_head ? next_layer : -1;
    rs.seg_has_tail = true;
    rs.seg_has_head = can_fuse_head;
    rs.incoming     = true;
    rs.dev          = dev_name;
    rs.tail_nodes   = &tl_fused_graph_nodes;
    rs.graph_nodes  = can_fuse_head ? &tl_fused_graph_nodes : nullptr;
    rs.stage        = "tail";
    std::vector<const route_b_relay_t *> incoming = select_relays(rs, executed_relays);
#ifdef STREAM_MOE_TEMP
    if (std::getenv("STREAM_MOE_TIER2_DEBUG")) {
        fprintf(stderr, "[tier2] L%d incoming=%zu can_head=%d\n", layer, incoming.size(), can_fuse_head ? 1 : 0);
        for (const auto * r : incoming) {
            int32_t sv0 = -1, sv1 = -1;
            if (r->src && r->src->data) {
                tensor_read_host(r->src, &sv0, 0, 4);
                if (ggml_nbytes(r->src) >= 8) tensor_read_host(r->src, &sv1, 4, 4);
            }
            fprintf(stderr, "[tier2]   '%s'(%s) src=%p sdata=%p v=%d,%d -> dst=%p(%s) stage=%d nb=%zu\n",
                    r->src && r->src->name ? r->src->name : "?", route_b_node_device(r->src),
                    (const void *) r->src, r->src ? r->src->data : nullptr, sv0, sv1,
                    (const void *) r->dst, r->dst && r->dst->name ? r->dst->name : "?", route_b_node_device(r->dst),
                    r->stage, r->src ? ggml_nbytes(r->src) : 0);
        }
    }
#endif
    dispatch_relay_batch(incoming, cpu, dev_name);
#ifdef STREAM_MOE_TEMP
    dbg_leaf6("b1-incoming", next_layer);
    if (dbg_be && std::getenv("STREAM_MOE_TIER2_DEBUG") && can_fuse_head) {
        ggml_backend_synchronize(dbg_be);
        fprintf(stderr, "[tier2] L%d incoming=%zu dst shells (after sync):\n", layer, incoming.size());
        for (const auto * r : incoming) {
            if (!r->dst || !r->dst->data) continue;
            int32_t dv0 = -1, dv1 = -1;
            const size_t nb = std::min<size_t>(8, ggml_nbytes(r->dst));
            tensor_read_host(r->dst, &dv0, 0, 4);
            if (nb >= 8) tensor_read_host(r->dst, &dv1, 4, 4);
            fprintf(stderr, "[tier2]   %-24s src=%p sdata=%p -> dst=%p ddata=%p dst_nb=%zu v=%d,%d\n",
                    r->src && r->src->name ? r->src->name : "?",
                    (const void *) r->src, r->src ? r->src->data : nullptr,
                    (const void *) r->dst, r->dst->data, ggml_nbytes(r->dst), dv0, dv1);
        }
    }
#endif
}

static std::shared_ptr<const p3a_tier2_meta_t> get_or_build_tier2_meta(
        int32_t layer,
        int32_t next_layer,
        uint8_t fuse_ctx,
        ggml_backend_t be,
        const std::string & dev_name,
        bool moe_out_same_dev,
        const moe_layer_plan_t * plan_tail,
        const moe_layer_plan_t * plan_head_next,
        int base_nodes,
        int graph_cap) {
    const void * chain_key = route_b_active_chain_key();
    const int build_id = route_b_build_id();
    const p3a_tier2_slot_id_t tid{ chain_key, layer, next_layer, be, fuse_ctx };
#ifdef STREAM_MOE_TEMP
    const bool no_head_env = (std::getenv("STREAM_MOE_TMP_NO_HEAD_FUSE") != nullptr);
    if (!no_head_env)
#endif
    {
        if (auto hit = g_p3a_cache.find_tier2_meta(
                tid, build_id, moe_out_same_dev, plan_tail, plan_head_next, base_nodes, graph_cap)) {
            return hit;
        }
    }
    auto meta = std::make_shared<p3a_tier2_meta_t>();
    meta->build_id         = build_id;
    meta->moe_out_same_dev = moe_out_same_dev;
    meta->plan_tail        = plan_tail;
    meta->plan_head_next   = plan_head_next;
    meta->base_nodes       = base_nodes;
    meta->graph_cap        = graph_cap;
    meta->tier2 = check_tier2_fusion(
        layer, be, dev_name, moe_out_same_dev, plan_tail, plan_head_next,
        base_nodes, graph_cap, &meta->tail_overflow);
    if (meta->tier2.can_fuse_tail && plan_tail) {
        static thread_local std::unordered_set<const ggml_tensor *> tl_fused_nodes;
        static thread_local std::unordered_set<const ggml_tensor *> tl_tail_nodes;
        tl_fused_nodes.clear();
        tl_tail_nodes.clear();
        for (const auto * nd : plan_tail->tail) {
            if (nd) {
                tl_fused_nodes.insert(nd);
                tl_tail_nodes.insert(nd);
            }
        }
        const bool can_head = meta->tier2.can_fuse_head;
        if (can_head && plan_head_next) {
            for (const auto * nd : plan_head_next->head) {
                if (nd) tl_fused_nodes.insert(nd);
            }
        }
        {
            relay_scope_t rs;
            rs.layer        = layer;
            rs.layer_head   = can_head ? next_layer : -1;
            rs.seg_has_tail = true;
            rs.seg_has_head = can_head;
            rs.incoming     = true;
            rs.dev          = dev_name;
            rs.tail_nodes   = &tl_fused_nodes;
            rs.graph_nodes  = can_head ? &tl_fused_nodes : nullptr;
            rs.stage        = "tail";
            std::unordered_set<const route_b_relay_t *> dummy_exec;
            meta->incoming_relays = select_relays(rs, dummy_exec);
        }
        {
            relay_scope_t rs;
            rs.layer        = layer;
            rs.layer_head   = can_head ? next_layer : -1;
            rs.seg_has_tail = true;
            rs.seg_has_head = can_head;
            rs.incoming     = false;
            rs.dev          = dev_name;
            rs.tail_nodes   = &tl_tail_nodes;
            rs.stage        = "tail";
            std::unordered_set<const route_b_relay_t *> dummy_exec;
            meta->outgoing_relays = select_relays(rs, dummy_exec);
        }
    }
#ifdef STREAM_MOE_TEMP
    if (!no_head_env && !meta->tail_overflow)
#else
    if (!meta->tail_overflow)
#endif
    {
        g_p3a_cache.store_tier2_meta(tid, meta);
    }
    return meta;
}

static void dispatch_tier2_relays_from_list(
        const std::vector<const route_b_relay_t *> & cand,
        std::unordered_set<const route_b_relay_t *> & executed_relays,
        ggml_backend_t cpu,
        const std::string & skip_h2d_sync_dev) {
    if (cand.empty()) return;
    static thread_local std::vector<const route_b_relay_t *> tl_batch;
    tl_batch.clear();
    for (const route_b_relay_t * r : cand) {
        if (r && executed_relays.insert(r).second) {
            tl_batch.push_back(r);
        }
    }
    if (!tl_batch.empty()) {
        dispatch_relay_batch(tl_batch, cpu, skip_h2d_sync_dev);
    }
}

static void append_non_alias_nodes(ggml_cgraph * gf, const std::vector<ggml_tensor *> & nodes, ggml_backend_t be) {
    for (ggml_tensor * nd : nodes) {
        if (!nd || !nd->data || nd->op == GGML_OP_NONE) continue;
        if (is_alias_op(nd) && !is_backend_local_alias(nd, be)) continue;
        gf->nodes[gf->n_nodes++] = nd;
    }
}

// Whole-layer compact-chain bucket engine (the only executor). The round list
// comes from build_mix_plan (real per-pool token-subset rounds; a single RAM
// pool degenerates to one full round). Each round builds a compact chain on
// [w_b, n_active], folds w_b -> a tight per-token partial, and scatter-adds it
// into acc_d at the original token positions via scatter_plan; the exit writes
// moe_out. See docs/BUCKET_EXEC_TOKEN_SUBSET.md.
static enum ggml_status exec_layer_burst_chain_buckets(int32_t layer, ggml_context * ctx,
                                                       ggml_backend_t cpu,
                                                       expert_scheduler & sched,
                                                       const moe_layer_exec_t * ex,
                                                       const std::shared_ptr<const p3a_closure_meta_t> & cmeta,
                                                       const std::vector<expert_handle_t>& pins,
                                                       const ggml_tensor * ids,
                                                       uint32_t n_k, uint32_t n_t,
                                                       const std::vector<int32_t>& ids_compact,
                                                       std::unordered_set<const route_b_relay_t *> & executed_relays,
                                                       int32_t next_layer,
                                                       bool & out_fused_tail,
                                                       bool & out_fused_head_next,
                                                       const float * flex_w_host = nullptr,
                                                       ggml_tensor * flex_w_leaf = nullptr) {
    out_fused_tail = false;
    out_fused_head_next = false;
    if (n_t == 0 || n_k == 0) return GGML_STATUS_SUCCESS;
    const uint32_t n_expert = sched.topology().n_expert;
    const uint32_t n_pools  = sched.n_pools();

    // Per-expert bucket key = (pool, subpool) from the pinned handles.
    // Multi-region device pools (e.g. Vulkan >2 GB split into 2+ vk::DeviceMemory
    // subpools) must not mix experts from different subpool buffers in one
    // MUL_MAT_ID round because w3d binds a single sp->dev_buf.
    static thread_local std::vector<int32_t> tl_expert_pool;
    static thread_local std::vector<int32_t> tl_expert_bucket;
    static thread_local std::vector<std::pair<uint32_t, const expert_scheduler::subpool_t *>> tl_buckets;
    auto & expert_pool   = tl_expert_pool;
    auto & expert_bucket = tl_expert_bucket;
    auto & buckets       = tl_buckets;
    expert_pool.assign(n_expert, -1);
    expert_bucket.assign(n_expert, -1);
    buckets.clear();
    for (const auto & h : pins) {
        if (h.expert >= n_expert) continue;
        expert_pool[h.expert] = (int32_t) h.pool;
        const expert_scheduler::subpool_t * sp = sched.subpool_of_slot((int32_t) h.slot);
        int32_t bid = -1;
        for (size_t bi = 0; bi < buckets.size(); ++bi) {
            if (buckets[bi].first == h.pool && buckets[bi].second == sp) {
                bid = (int32_t) bi;
                break;
            }
        }
        if (bid < 0) {
            bid = (int32_t) buckets.size();
            buckets.push_back({ h.pool, sp });
        }
        expert_bucket[h.expert] = bid;
    }

    // Phase 2 (Decode-Time Tail Scratch-Slot DMA, docs/DECODE_SCRATCH_SLOT_DMA.md):
    // When a small batch (n_t <= 8) hits one primary GPU subpool with 1..n_scratch
    // RAM misses, copy those RAM experts asynchronously into tail slots [n_slots,
    // n_slots + n_scratch) via ggml_backend_tensor_set_async so the whole layer
    // stays single_dev_target == true and preserves Tier-2 [MoE(L) + Tail(L)] fusion.
    struct scratch_guard_t {
        std::atomic<bool> * busy   = nullptr;
        ggml_backend_t      be     = nullptr;
        bool                synced = false;
        ~scratch_guard_t() {
            if (busy) {
                if (!synced && be) ggml_backend_synchronize(be);
                busy->store(false, std::memory_order_release);
            }
        }
    } scratch_guard;
    bool use_scratch_dma = false;
    const expert_scheduler::subpool_t * scratch_target_sp = nullptr;
    static thread_local std::vector<int32_t> tl_scratch_local_slot;
    struct scratch_miss_t {
        uint32_t                           expert;
        int32_t                            ram_slot;
        const expert_scheduler::subpool_t * ram_sp;
        uint32_t                           tok_hits;
    };
    static thread_local std::vector<scratch_miss_t> tl_ram_misses;
    static thread_local std::vector<uint32_t>       tl_exp_tok_hits;
    static thread_local std::vector<int32_t>        tl_pin_ram_slot;
#ifdef STREAM_MOE_TEMP
    static const bool scratch_force_cpu_dev  = std::getenv("STREAM_MOE_TMP_FORCE_CPU") != nullptr;
    static const bool scratch_test_split_env = std::getenv("STREAM_MOE_TMP_BUCKET_ROUNDS") != nullptr;
#else
    const bool scratch_force_cpu_dev  = false;
    const bool scratch_test_split_env = false;
#endif
    struct scratch_wave_h2d_t {
        ggml_tensor     dst_slice;
        const uint8_t * src_ptr   = nullptr;
        uint8_t *       stage_dst = nullptr;
        size_t          nbytes    = 0;
    };
    struct scratch_extra_wave_t {
        uint32_t                        bucket_id = 0;
        ggml_cgraph *                   gf        = nullptr;
        std::vector<scratch_wave_h2d_t> h2d_ops;
    };
    static thread_local std::vector<scratch_extra_wave_t> tl_extra_waves;
    tl_extra_waves.clear();
    uint32_t scratch_target_pool = 0;
    static const uint32_t kPrefillScratchMaxWaves = []() -> uint32_t {
        static const char * env = std::getenv("STREAM_MOE_PREFILL_SCRATCH_WAVES");
        if (!env || !*env) return 8u;
        const int v = std::atoi(env);
        if (v <= 0) return 0u;
        return static_cast<uint32_t>(std::min(v, 16));
    }();
    const bool is_decode_scratch  = (n_t <= 8u);
    const bool is_prefill_scratch = (n_t >= 16u) && (kPrefillScratchMaxWaves > 0u);
    if ((is_decode_scratch || is_prefill_scratch) && !scratch_force_cpu_dev && !scratch_test_split_env) {
        int32_t target_bid = -1;
        uint32_t target_pool = 0;
        const expert_scheduler::subpool_t * target_sp = nullptr;
        bool has_ram_bucket = false;
        bool multi_dev_buckets = false;
        for (size_t bi = 0; bi < buckets.size(); ++bi) {
            if (buckets[bi].first == 0) {
                has_ram_bucket = true;
            } else {
                if (target_bid >= 0) { multi_dev_buckets = true; break; }
                target_bid  = static_cast<int32_t>(bi);
                target_pool = buckets[bi].first;
                target_sp   = buckets[bi].second;
            }
        }
        if (has_ram_bucket && !multi_dev_buckets && target_bid >= 0 &&
            target_sp && target_sp->n_scratch > 0 && target_sp->scratch_busy && target_sp->dev_buf) {
            device_exec_ctx_t * target_dv = stream_moe_backend_device_exec(target_pool);
            ggml_backend_buffer_t dst_buf = reinterpret_cast<ggml_backend_buffer_t>(target_sp->dev_buf);
            if (target_dv && target_dv->be &&
                ggml_backend_buffer_get_type(dst_buf) == ggml_backend_get_default_buffer_type(target_dv->be)) {
                tl_exp_tok_hits.assign(n_expert, 0u);
                for (size_t q = 0; q < (size_t) n_k * n_t; ++q) {
                    const int32_t e = ids_compact[q];
                    if (e >= 0 && e < static_cast<int32_t>(n_expert)) {
                        ++tl_exp_tok_hits[static_cast<size_t>(e)];
                    }
                }
                tl_pin_ram_slot.assign(n_expert, -1);
                for (const auto & h : pins) {
                    if (h.pinned && h.pool == 0 && h.layer == static_cast<uint32_t>(layer) && h.expert < n_expert) {
                        tl_pin_ram_slot[h.expert] = h.slot;
                    }
                }
                tl_ram_misses.clear();
                bool cols_ok = true;
                double total_miss_hits = 0.0;
                for (uint32_t e = 0; e < n_expert; ++e) {
                    if (tl_exp_tok_hits[e] == 0 || expert_pool[e] != 0) continue;
                    const int32_t rslot = tl_pin_ram_slot[e];
                    const expert_scheduler::subpool_t * rsp = (rslot >= 0) ? sched.subpool_of_slot(rslot) : nullptr;
                    if (!rsp || !rsp->base || rsp->cols.size() != target_sp->cols.size()) {
                        cols_ok = false; break;
                    }
                    for (size_t ci = 0; ci < target_sp->cols.size(); ++ci) {
                        if (rsp->cols[ci].stride != target_sp->cols[ci].stride) {
                            cols_ok = false; break;
                        }
                    }
                    if (!cols_ok) break;
                    tl_ram_misses.push_back({ e, rslot, rsp, tl_exp_tok_hits[e] });
                    total_miss_hits += static_cast<double>(tl_exp_tok_hits[e]);
                }
                bool scratch_eligible = false;
                if (cols_ok && !tl_ram_misses.empty()) {
                    sched_register_pool_fast(sched, target_pool, target_dv->be);
                    if (is_decode_scratch) {
                        if (tl_ram_misses.size() <= target_sp->n_scratch) {
                            const double avg_tok_per_miss = total_miss_hits / static_cast<double>(tl_ram_misses.size());
                            scratch_eligible = sched.should_use_decode_scratch_dma(
                                target_pool, static_cast<uint32_t>(layer),
                                static_cast<uint32_t>(tl_ram_misses.size()), avg_tok_per_miss);
                        }
                    } else if (is_prefill_scratch) {
                        // Phase 3b: multi-wave min-max equilibrium offload. Pick heaviest overload RAM
                        // experts (up to kPrefillScratchMaxWaves * n_scratch) while each expert is
                        // individually faster via H2D+GPU than CPU and reduces max(T_gpu, T_cpu).
                        double t_gpu_tot_ns = 0.0;
                        double t_cpu_tot_ns = 0.0;
                        bool costs_ok = true;
                        for (uint32_t e = 0; e < n_expert; ++e) {
                            if (tl_exp_tok_hits[e] == 0) continue;
                            double d_dma = 0.0, d_dev = 0.0, d_cpu = 0.0;
                            if (!sched.predict_prefill_scratch_costs_ns(
                                    target_pool, static_cast<uint32_t>(layer),
                                    static_cast<double>(tl_exp_tok_hits[e]), d_dma, d_dev, d_cpu)) {
                                costs_ok = false; break;
                            }
                            if (expert_pool[e] == static_cast<int32_t>(target_pool)) {
                                t_gpu_tot_ns += d_dev;
                            } else if (expert_pool[e] == 0) {
                                t_cpu_tot_ns += d_cpu;
                            }
                        }
                        if (costs_ok && t_cpu_tot_ns > t_gpu_tot_ns) {
                            std::sort(tl_ram_misses.begin(), tl_ram_misses.end(),
                                      [](const scratch_miss_t & a, const scratch_miss_t & b) {
                                          return a.tok_hits > b.tok_hits;
                                      });
                            const size_t max_k = std::min<size_t>(
                                tl_ram_misses.size(),
                                static_cast<size_t>(kPrefillScratchMaxWaves) * static_cast<size_t>(target_sp->n_scratch));
                            size_t selected = 0;
                            for (size_t j = 0; j < max_k; ++j) {
                                double d_dma = 0.0, d_dev = 0.0, d_cpu = 0.0;
                                if (!sched.predict_prefill_scratch_costs_ns(
                                        target_pool, static_cast<uint32_t>(layer),
                                        static_cast<double>(tl_ram_misses[j].tok_hits), d_dma, d_dev, d_cpu)) {
                                    break;
                                }
                                if (d_dev >= d_cpu || (d_dma + d_dev) >= d_cpu) break;
                                if (t_gpu_tot_ns + d_dma + d_dev >= t_cpu_tot_ns) break;
                                t_gpu_tot_ns += (d_dma + d_dev);
                                t_cpu_tot_ns -= d_cpu;
                                ++selected;
                            }
                            tl_ram_misses.resize(selected);
                            scratch_eligible = (selected > 0);
                        }
                    }
                }
                if (scratch_eligible) {
                    if (!target_sp->scratch_busy->exchange(true, std::memory_order_acquire)) {
                        if (is_prefill_scratch) {
                            sched.record_prefill_scratch_experts(static_cast<uint32_t>(tl_ram_misses.size()));
                        }
                        scratch_guard.busy   = target_sp->scratch_busy.get();
                        scratch_guard.be     = target_dv->be;
                        scratch_guard.synced = false;
                        use_scratch_dma      = true;
                        scratch_target_sp    = target_sp;
                        scratch_target_pool  = target_pool;
                        tl_scratch_local_slot.assign(n_expert, -1);

                        const uint32_t n_scratch_cap = target_sp->n_scratch;
                        size_t total_scratch_bytes = 0;
                        for (size_t ci = 0; ci < target_sp->cols.size(); ++ci) {
                            total_scratch_bytes += target_sp->cols[ci].stride;
                        }
                        total_scratch_bytes *= tl_ram_misses.size();
                        // Skip pinned staging buffer + host memcpy when the RAM expert pool
                        // is already CUDA page-locked (m.ram_slot stays pinned until post-sync unpin).
                        const bool ram_already_pinned = sched.ram_pool_pinned();
                        ggml_backend_dev_t target_dev = ggml_backend_get_device(target_dv->be);
                        uint8_t * p_scratch_stage = (!ram_already_pinned && target_dev && total_scratch_bytes > 0)
                            ? static_cast<uint8_t *>(g_pinned_scratch_h2d.ensure(target_dev, total_scratch_bytes))
                            : nullptr;
                        size_t stage_off = 0;

                        for (size_t j = 0; j < tl_ram_misses.size(); ++j) {
                            const auto & m = tl_ram_misses[j];
                            const uint32_t wave_idx     = static_cast<uint32_t>(j / n_scratch_cap);
                            const uint32_t slot_in_wave = static_cast<uint32_t>(j % n_scratch_cap);
                            const uint32_t local_slot   = target_sp->n_slots + slot_in_wave;
                            tl_scratch_local_slot[m.expert] = static_cast<int32_t>(local_slot);
                            expert_pool[m.expert]   = static_cast<int32_t>(target_pool);
                            if (wave_idx == 0u) {
                                expert_bucket[m.expert] = target_bid;
                            } else {
                                const size_t ew_idx = static_cast<size_t>(wave_idx - 1u);
                                while (tl_extra_waves.size() <= ew_idx) {
                                    scratch_extra_wave_t ew{};
                                    ew.bucket_id = static_cast<uint32_t>(buckets.size());
                                    buckets.push_back({ target_pool, target_sp });
                                    tl_extra_waves.push_back(std::move(ew));
                                }
                                expert_bucket[m.expert] = static_cast<int32_t>(tl_extra_waves[ew_idx].bucket_id);
                            }
                            for (size_t ci = 0; ci < target_sp->cols.size(); ++ci) {
                                const auto & dst_col = target_sp->cols[ci];
                                const auto & src_col = m.ram_sp->cols[ci];
                                const size_t dst_off = dst_col.off + static_cast<size_t>(local_slot) * dst_col.stride;
                                const uint8_t * src_ptr = m.ram_sp->col_slice(src_col, static_cast<uint32_t>(m.ram_slot));
                                ggml_tensor dst_slice{};
                                dst_slice.type   = GGML_TYPE_I8;
                                dst_slice.ne[0]  = static_cast<int64_t>(dst_col.stride);
                                dst_slice.ne[1]  = 1;
                                dst_slice.ne[2]  = 1;
                                dst_slice.ne[3]  = 1;
                                dst_slice.nb[0]  = 1;
                                dst_slice.nb[1]  = dst_col.stride;
                                dst_slice.nb[2]  = dst_col.stride;
                                dst_slice.nb[3]  = dst_col.stride;
                                dst_slice.buffer = dst_buf;
                                dst_slice.data   = stmoe_buffer_offset(dst_buf, dst_off);
                                uint8_t * stage_dst = nullptr;
                                if (p_scratch_stage != nullptr) {
                                    stage_dst = p_scratch_stage + stage_off;
                                    stage_off += dst_col.stride;
                                }
                                if (wave_idx == 0u) {
                                    const uint8_t * dma_src = src_ptr;
                                    if (stage_dst != nullptr) {
                                        std::memcpy(stage_dst, src_ptr, dst_col.stride);
                                        dma_src = stage_dst;
                                    }
                                    ggml_backend_tensor_set_async(target_dv->be, &dst_slice, dma_src, 0, dst_col.stride);
                                } else {
                                    // Defer host staging memcpy until after Wave 0 GPU compute is submitted
                                    // so Waves 1..N staging overlaps with Wave 0 execution instead of stalling launch.
                                    tl_extra_waves[static_cast<size_t>(wave_idx - 1u)].h2d_ops.push_back(
                                        { dst_slice, src_ptr, stage_dst, dst_col.stride });
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    const uint32_t n_buckets = buckets.empty() ? n_pools : (uint32_t) buckets.size();

    // Round list: real build_mix_plan rounds (single RAM pool degenerates to one
    // full round); STREAM_MOE_TEMP may force the test-only scattered split.
    // Flat storage lives in the per-layer scratch (grow-only, no per-round alloc).
    exec_scratch_t & sc = g_scratch;
    sc.reset();
    mix_plan_t plan;
#ifdef STREAM_MOE_TEMP
    static const char * split_env = std::getenv("STREAM_MOE_TMP_BUCKET_ROUNDS");
    if (split_env && *split_env) {
        plan = test_split_rounds(ids_compact.data(), n_k, n_t, expert_bucket.data(),
                                 n_expert, n_buckets, sc);
    } else
#endif
    {
        plan = build_mix_plan(ids_compact.data(), n_k, n_t, expert_bucket.data(),
                              n_expert, n_buckets, sc.plan_ids, sc.plan_scatter, sc.plan_rounds);
    }
    // Defer virtual (pool, subpool) bucket -> physical pool remapping until after
    // round coalescing so multi-chunk device subpools never merge across buffers.
    auto phys_pool_of = [&](uint32_t b_id) -> uint32_t {
        return (!buckets.empty() && b_id < buckets.size()) ? buckets[b_id].first : b_id;
    };
    const mix_round_t * rounds   = plan.rounds;
    uint32_t            n_rounds = plan.n_rounds;

    if (n_rounds == 0) {
        LOG_ERROR("stream_moe: chain_buckets empty round list L" << layer);
#ifdef STREAM_MOE_TEMP
        {
            size_t id_bad = 0, pool_bad = 0, valid = 0, total = (size_t) n_k * n_t;
            int32_t id_min = 0, id_max = 0;
            bool first = true;
            for (uint32_t t = 0; t < n_t; ++t) {
                for (uint32_t k = 0; k < n_k; ++k) {
                    const int32_t e = ids_compact[(size_t) t * n_k + k];
                    if (first) { id_min = id_max = e; first = false; }
                    if (e < id_min) id_min = e;
                    if (e > id_max) id_max = e;
                    if (e < 0 || e >= (int32_t) n_expert) { ++id_bad; continue; }
                    const int32_t p = expert_pool[e];
                    if (p < 0 || p >= (int32_t) n_pools) { ++pool_bad; continue; }
                    ++valid;
                }
            }
            int n_pins = (int) pins.size(), n_pins_pool = 0;
            for (const auto & h : pins)
                if ((int) h.pool >= 0 && (int) h.pool < (int) n_pools) ++n_pins_pool;
            fprintf(stderr, "[chain_buckets] EMPTY L%d: n_k=%u n_t=%u n_expert=%u n_pools=%u "
                    "total=%zu id[min=%d max=%d bad=%zu] pool_bad=%zu valid=%zu pins=%d pins_pool=%d\n",
                    layer, n_k, n_t, n_expert, n_pools, total, id_min, id_max, id_bad,
                    pool_bad, valid, n_pins, n_pins_pool);
            for (const auto * cn : ex->compute) {
                if (!cn || cn->op != GGML_OP_MUL_MAT_ID) continue;
                const ggml_tensor * i2 = cn->src[2];
                fprintf(stderr, "[chain_buckets]   MMID '%s' w='%s' ne=[%lld,%lld,%lld] "
                        "ids ne=[%lld,%lld,%lld] nb=[%zu,%zu,%zu] data=%p\n",
                        cn->name ? cn->name : "?",
                        cn->src[0] && cn->src[0]->name ? cn->src[0]->name : "?",
                        (long long) cn->ne[0], (long long) cn->ne[1], (long long) cn->ne[2],
                        i2 ? (long long) i2->ne[0] : -1, i2 ? (long long) i2->ne[1] : -1,
                        i2 ? (long long) i2->ne[2] : -1,
                        i2 ? i2->nb[0] : (size_t) 0, i2 ? i2->nb[1] : (size_t) 0,
                        i2 ? i2->nb[2] : (size_t) 0, i2 ? i2->data : nullptr);
            }
        }
#endif
        return GGML_STATUS_FAILED;
    }
#ifdef STREAM_MOE_TEMP
    if ([]() { static const bool v = std::getenv("STREAM_MOE_TMP_CHAIN_DEBUG") != nullptr; return v; }()) {
        fprintf(stderr, "[chain_buckets] L%d: n_k=%u n_t=%u -> %u rounds\n",
                layer, n_k, n_t, n_rounds);
    }
#endif

    // ---- targets: CPU (pool 0) + flat thread_local device targets (H3/H4/H5) ----
    const int64_t d_out = cmeta->d_out;
    const int64_t d_in  = cmeta->d_in;
    if (d_out <= 0) return GGML_STATUS_FAILED;

    chain_ctx_t c;
    c.ctx   = ctx;   c.cpu   = cpu;   c.sched = &sched;
    c.topo  = &sched.topology();
    c.layer = layer; c.pins  = &pins; c.ex    = ex;
    c.scratch = &sc;
    c.fold_repl = true;
    c.w_b = n_k; c.n_t = n_t; c.d_out = d_out;
    c.cpu_buft = ggml_backend_get_default_buffer_type(cpu);
    // Free the per-round temporary buffers once the layer's graphs have run.
    struct owned_guard_t {
        chain_ctx_t & cc;
        ~owned_guard_t() {
            for (ggml_backend_buffer_t b : cc.owned) ggml_backend_buffer_free(b);
            cc.owned.clear();
        }
    } _owned_guard{ c };
    struct p3a_temp_ctx_guard_t {
        std::vector<ggml_context *> ctxs;
        std::vector<std::shared_ptr<p3a_graph_cache_t::raw_buf_t>> mems;
        ~p3a_temp_ctx_guard_t() {
            for (ggml_context * pc : ctxs) {
                if (pc) ggml_free(pc);
            }
            mems.clear();
        }
    } p3a_temp_ctxs;

    bucket_build_t b;
    b.c = &c; b.ex = ex; b.ids = ids; b.ids_data = ids;
    b.ids_ne0 = n_k; b.ids_ne1 = n_t;

    // Resolve each distinct non-RAM pool to a device target (flat thread_local vector).
    static thread_local std::vector<device_target_t> tl_dev_targets;
    auto & dev_targets = tl_dev_targets;
    dev_targets.clear();
    auto find_dev_target = [&](uint32_t pool) -> device_target_t * {
        if (pool == 0) return nullptr;
        for (auto & dt : dev_targets) {
            if (dt.pool == pool) return &dt;
        }
        return nullptr;
    };
#ifdef STREAM_MOE_TEMP
    static const bool force_cpu_dev = std::getenv("STREAM_MOE_TMP_FORCE_CPU") != nullptr;
#else
    const bool force_cpu_dev = false;
#endif
    for (uint32_t ri = 0; ri < n_rounds; ++ri) {
        const mix_round_t & r = rounds[ri];
        if (force_cpu_dev) break;
        const uint32_t pp = phys_pool_of(r.pool);
        if (pp == 0 || r.width == 0 || r.n_active == 0) continue;
        if (find_dev_target(pp)) continue;
        device_exec_ctx_t * dv = stream_moe_backend_device_exec(pp);
        if (!dv || !dv->be) continue;
        device_target_t t;
        t.pool = pp;
        t.be   = dv->be;
        ggml_backend_dev_t bdev = ggml_backend_get_device(t.be);
        t.supports_set_rows = dev_supports_set_rows(bdev, ctx, d_out);
        dev_targets.push_back(t);
    }

    // Pool-level round coalescing:
    // - Device pools: group all hits by token t (ascending, unique) with width rounded up
    //   to ggml-cuda mm_ids_helper fast-path specializations {2,4,6,8,10,16,32} and unused
    //   slots padded with id = -1 (skipped in mmvq/mmq/cuBLAS, zero-filled dst, dedup_bcast=true).
    // - CPU pool: flatten all hits into width = 1, n_active = total_cells (zero-copy fold +
    //   direct C++ scatter-add into acc_d).
    static thread_local std::vector<uint8_t>       tl_round_is_coalesced;
    static thread_local std::vector<uint8_t>       tl_round_is_flat_cpu;
    static thread_local std::vector<uint32_t>      tl_round_wave_idx;
    static thread_local std::vector<int32_t>       tl_coal_ids;
    static thread_local std::vector<mix_scatter_t> tl_coal_scatter;
    static thread_local std::vector<mix_round_t>   tl_coal_rounds;
    static thread_local std::vector<uint32_t>      tl_tok_cnt;
    static thread_local std::vector<uint32_t>      tl_tok_pos;
    static thread_local std::vector<uint32_t>      tl_tok_cur;
    auto & round_is_coalesced = tl_round_is_coalesced;
    auto & round_is_flat_cpu  = tl_round_is_flat_cpu;
    round_is_coalesced.clear();
    round_is_flat_cpu.clear();
    static thread_local std::vector<uint32_t>      tl_bucket_order;
    static thread_local std::vector<uint32_t>      tl_bucket_rcnt;
    {
        tl_bucket_order.clear();
        tl_bucket_rcnt.clear();
        auto find_bucket_idx = [&](uint32_t bucket_id) -> int {
            for (size_t i = 0; i < tl_bucket_order.size(); ++i) {
                if (tl_bucket_order[i] == bucket_id) return static_cast<int>(i);
            }
            return -1;
        };
        for (uint32_t ri = 0; ri < n_rounds; ++ri) {
            const mix_round_t & r = rounds[ri];
            if (r.width == 0 || r.n_active == 0) continue;
            int idx = find_bucket_idx(r.pool);
            if (idx < 0) {
                idx = static_cast<int>(tl_bucket_order.size());
                tl_bucket_order.push_back(r.pool);
                tl_bucket_rcnt.push_back(0);
            }
            ++tl_bucket_rcnt[static_cast<size_t>(idx)];
        }
        auto pick_dev_width = [](uint32_t max_w) -> uint32_t {
            static constexpr uint32_t kFastW[] = { 2, 4, 6, 8, 10, 16, 32 };
            for (uint32_t w : kFastW) {
                if (max_w <= w) return w;
            }
            return max_w;
        };
        auto can_coalesce_bucket = [&](uint32_t bucket_id) -> bool {
            const int idx = find_bucket_idx(bucket_id);
            return idx >= 0 && tl_bucket_rcnt[static_cast<size_t>(idx)] >= 2;
        };
        bool any_coalesced = false;
        for (size_t pi = 0; pi < tl_bucket_rcnt.size(); ++pi) {
            if (tl_bucket_rcnt[pi] >= 2) { any_coalesced = true; break; }
        }
        if (any_coalesced) {
            auto & coal_ids     = tl_coal_ids;
            auto & coal_scatter = tl_coal_scatter;
            auto & coal_rounds  = tl_coal_rounds;
            auto & tok_cnt      = tl_tok_cnt;
            auto & tok_pos      = tl_tok_pos;
            auto & tok_cur      = tl_tok_cur;
            coal_ids.clear();
            coal_scatter.clear();
            coal_rounds.clear();
            if (coal_ids.capacity() < (size_t) n_k * n_t + 64) {
                coal_ids.reserve((size_t) n_k * n_t + 64);
                coal_scatter.reserve((size_t) n_k * n_t + 64);
            }
            for (size_t pi = 0; pi < tl_bucket_order.size(); ++pi) {
                const uint32_t p = tl_bucket_order[pi];
                if (!can_coalesce_bucket(p)) {
                    for (uint32_t ri = 0; ri < n_rounds; ++ri) {
                        const mix_round_t & r = rounds[ri];
                        if (r.pool != p || r.width == 0 || r.n_active == 0) continue;
                        const uint32_t base_off = static_cast<uint32_t>(coal_ids.size());
                        const size_t cells = (size_t) r.width * r.n_active;
                        coal_ids.insert(coal_ids.end(),
                                        sc.plan_ids.begin() + r.off,
                                        sc.plan_ids.begin() + r.off + cells);
                        coal_scatter.insert(coal_scatter.end(),
                                            sc.plan_scatter.begin() + r.off,
                                            sc.plan_scatter.begin() + r.off + cells);
                        mix_round_t nr = r;
                        nr.off = base_off;
                        coal_rounds.push_back(nr);
                        round_is_coalesced.push_back(0);
                        round_is_flat_cpu.push_back(0);
                    }
                    continue;
                }
                const uint32_t phys_p = phys_pool_of(p);
                const bool is_cpu = (phys_p == 0) || !find_dev_target(phys_p);
                const uint32_t base_off = static_cast<uint32_t>(coal_ids.size());
                if (is_cpu) {
                    for (uint32_t ri = 0; ri < n_rounds; ++ri) {
                        const mix_round_t & r = rounds[ri];
                        if (r.pool != p || r.width == 0 || r.n_active == 0) continue;
                        for (uint32_t s = 0; s < r.width; ++s) {
                            for (uint32_t a = 0; a < r.n_active; ++a) {
                                const size_t idx = (size_t) r.off + (size_t) a * r.width + s;
                                coal_ids.push_back(sc.plan_ids[idx]);
                                coal_scatter.push_back(sc.plan_scatter[idx]);
                            }
                        }
                    }
                    const uint32_t total_cells = static_cast<uint32_t>(coal_ids.size()) - base_off;
                    mix_round_t cr{};
                    cr.pool     = p;
                    cr.width    = 1;
                    cr.n_active = total_cells;
                    cr.off      = base_off;
                    coal_rounds.push_back(cr);
                    round_is_coalesced.push_back(1);
                    round_is_flat_cpu.push_back(1);
                } else {
                    tok_cnt.assign(n_t, 0u);
                    for (uint32_t ri = 0; ri < n_rounds; ++ri) {
                        const mix_round_t & r = rounds[ri];
                        if (r.pool != p || r.width == 0 || r.n_active == 0) continue;
                        for (uint32_t a = 0; a < r.n_active; ++a) {
                            const uint32_t t = sc.plan_scatter[(size_t) r.off + (size_t) a * r.width].t;
                            tok_cnt[t] += r.width;
                        }
                    }
                    uint32_t n_tok_active = 0;
                    uint32_t max_w = 0;
                    tok_pos.assign(n_t, UINT32_MAX);
                    for (uint32_t t = 0; t < n_t; ++t) {
                        if (tok_cnt[t] > 0) {
                            tok_pos[t] = n_tok_active++;
                            if (tok_cnt[t] > max_w) max_w = tok_cnt[t];
                        }
                    }
                    const uint32_t coal_w = pick_dev_width(max_w);
                    const size_t pad_cells = (size_t) n_tok_active * coal_w;
                    coal_ids.resize(base_off + pad_cells, -1);
                    coal_scatter.resize(base_off + pad_cells);
                    for (uint32_t t = 0; t < n_t; ++t) {
                        const uint32_t row = tok_pos[t];
                        if (row == UINT32_MAX) continue;
                        for (uint32_t s = 0; s < coal_w; ++s) {
                            coal_scatter[base_off + (size_t) row * coal_w + s] = { t, 0u };
                        }
                    }
                    tok_cur.assign(n_tok_active, 0u);
                    for (uint32_t ri = 0; ri < n_rounds; ++ri) {
                        const mix_round_t & r = rounds[ri];
                        if (r.pool != p || r.width == 0 || r.n_active == 0) continue;
                        for (uint32_t a = 0; a < r.n_active; ++a) {
                            const uint32_t t = sc.plan_scatter[(size_t) r.off + (size_t) a * r.width].t;
                            const uint32_t row = tok_pos[t];
                            uint32_t & dst_s = tok_cur[row];
                            for (uint32_t s = 0; s < r.width; ++s) {
                                const size_t src_idx = (size_t) r.off + (size_t) a * r.width + s;
                                const size_t dst_idx = base_off + (size_t) row * coal_w + dst_s++;
                                coal_ids[dst_idx]     = sc.plan_ids[src_idx];
                                coal_scatter[dst_idx] = sc.plan_scatter[src_idx];
                            }
                        }
                    }
                    mix_round_t cr{};
                    cr.pool     = p;
                    cr.width    = coal_w;
                    cr.n_active = n_tok_active;
                    cr.off      = base_off;
                    coal_rounds.push_back(cr);
                    round_is_coalesced.push_back(1);
                    round_is_flat_cpu.push_back(0);
                }
            }
            sc.plan_ids.swap(coal_ids);
            sc.plan_scatter.swap(coal_scatter);
            sc.plan_rounds.swap(coal_rounds);
        }
        // Tag each round with its Phase 3b wave index (0 = main graph, 1+ = extra wave)
        // before remapping virtual bucket ids back to physical pool ids.
        tl_round_wave_idx.assign(sc.plan_rounds.size(), 0u);
        if (!tl_extra_waves.empty()) {
            for (size_t ri = 0; ri < sc.plan_rounds.size(); ++ri) {
                const uint32_t bid = sc.plan_rounds[ri].pool;
                for (size_t wi = 0; wi < tl_extra_waves.size(); ++wi) {
                    if (bid == tl_extra_waves[wi].bucket_id) {
                        tl_round_wave_idx[ri] = static_cast<uint32_t>(wi + 1u);
                        break;
                    }
                }
            }
        }
        // Remap virtual (pool, subpool) bucket ids back to physical pool ids now
        // that per-bucket round coalescing is complete.
        for (auto & r : sc.plan_rounds) {
            r.pool = phys_pool_of(r.pool);
        }
        rounds   = sc.plan_rounds.data();
        n_rounds = static_cast<uint32_t>(sc.plan_rounds.size());
    }
    auto is_round_flat_cpu = [&](uint32_t ri) -> bool {
        return ri < round_is_flat_cpu.size() && round_is_flat_cpu[ri] != 0;
    };
    auto is_round_coalesced = [&](uint32_t ri) -> bool {
        return ri < round_is_coalesced.size() && round_is_coalesced[ri] != 0;
    };

    const size_t acc_sz = (size_t)(d_out * n_t);
    const size_t acc_bytes = acc_sz * sizeof(float);
    size_t stage_est = 32u * 1024 * 1024;
    for (uint32_t ri = 0; ri < n_rounds; ++ri) {
        const mix_round_t & r = rounds[ri];
        if (r.width == 0 || r.n_active == 0) continue;
        const size_t cells = (size_t) r.width * r.n_active;
        stage_est += (size_t) d_in * n_t * sizeof(float)   // cur full source
                   + (size_t) n_k * n_t * sizeof(float)    // routing-weight flat source
                   + (size_t) n_expert * sizeof(float)     // per-expert scale table
                   + cells * sizeof(int32_t) * 6 + 8192;   // ids + idx leaves + rank slices
    }
    // External leaves uploaded to the device staging (bucket_ext_leaf ->
    // bucket_upload_leaf): every closure-node src whose unwrapped producer is
    // outside the closure and is not a per-slot gather leaf. Each reference
    // uploads a fresh copy, and every round re-uploads, so the sum over
    // references x rounds is an upper bound. (Missed before -> a gating leaf such
    // as gemma `ffn_moe_gate` overran the staging buffer.) Over-estimation is
    // safe: the staging buffer is grow-only and persists across layers.
    //
    // Note: append_op_bucket only executes non-MUL_MAT_ID and non-fold ops.
    // MUL_MAT_ID operands (weight, cur, ids) are staged/bound specially and
    // already accounted for above. Fold nodes (is_out and anonymous ADD nodes)
    // are replaced by append_expert_fold / acc, so their src views (cur_experts[i])
    // are never uploaded.
    const size_t ext_ref              = cmeta->ext_ref;
    const int    n_per_slot           = cmeta->n_per_slot;
    const size_t extra_per_active_f32 = cmeta->extra_per_active_f32;
    stage_est += ext_ref * (n_rounds ? n_rounds : 1);

    uint32_t n_cpu_rounds = 0;
    for (uint32_t ri = 0; ri < n_rounds; ++ri) {
        const mix_round_t & r = rounds[ri];
        if (r.width == 0 || r.n_active == 0) continue;
        if (r.pool == 0 || !find_dev_target(r.pool)) ++n_cpu_rounds;
    }
    bool has_cpu_round = (n_cpu_rounds > 0);
    ggml_cgraph * gf_cpu = has_cpu_round ? ggml_new_graph_custom(ctx, (n_t <= 8u) ? 512 : 4096, false) : nullptr;
    // Executor scratch (P1-c): reserve the layer's exact i32/f32 need once so
    // the bump never reallocates a leaf's data pointer mid-build. CPU targets
    // fold into f32; device targets use their arena bump.
    {
        size_t i32_need = 0, f32_need = 0;
        for (uint32_t ri = 0; ri < n_rounds; ++ri) {
            const mix_round_t & r = rounds[ri];
            if (r.width == 0 || r.n_active == 0) continue;
            const size_t cells = (size_t) r.width * r.n_active;
            i32_need += 2 * cells + 4 * r.n_active + (size_t) n_per_slot * cells;
            device_target_t * dt = find_dev_target(r.pool);
            if (!dt) {
                // CPU target: when width == 1 && n_cpu_rounds == 1, append_expert_fold
                // is zero-copy (no pc/s/acc buffers needed).
                const bool zc_fold = (r.width == 1 && n_cpu_rounds == 1);
                if (!zc_fold) {
                    f32_need += cells * (size_t) d_out + 2 * (size_t) d_out * r.n_active;
                }
                if (r.n_active > n_t && extra_per_active_f32 > 0) {
                    f32_need += extra_per_active_f32 * r.n_active + 64;
                }
                f32_need += (size_t) d_in * r.n_active + (size_t) n_per_slot * cells + 256;
            }
        }
        if (!ex->layout_ok) {
            // twins fall back to the f32 scratch when verify had no layout
            for (const auto * cn : ex->compute) f32_need += (ggml_nbytes(cn) + 3) / 4 + 16;
        }
        const size_t i32_want = i32_need + 64;
        if (sc.i32.size() < i32_want) sc.i32.resize(i32_want);
        const size_t f32_want = f32_need + 64;
        if (sc.f32.size() < f32_want) sc.f32.resize(f32_want);
        // Device-source leaves read on CPU rounds include cur [d_in, n_t], routing weights,
        // and non-MMID external leaves. Prefer one persistent pinned slab; fall back to
        // grow-only sc.leaf_host so we never VirtualAlloc/page-fault 16 MB per layer.
        const size_t leaf_want = ext_ref * 2
            + static_cast<size_t>(d_in) * static_cast<size_t>(n_t) * sizeof(float)
            + static_cast<size_t>(n_per_slot) * static_cast<size_t>(n_k) * static_cast<size_t>(n_t) * sizeof(float)
            + 65536u;
        if (has_cpu_round && !dev_targets.empty() && dev_targets[0].be) {
            ggml_backend_dev_t pdev = ggml_backend_get_device(dev_targets[0].be);
            if (void * p = g_pinned_cpu_leaf_d2h.ensure(pdev, leaf_want)) {
                c.cpu_leaf_pinned_base = static_cast<uint8_t *>(p);
                c.cpu_leaf_pinned_cap  = leaf_want;
                c.cpu_leaf_pinned_used = 0;
            }
        }
        if (!c.cpu_leaf_pinned_base && sc.leaf_host.size() < leaf_want) {
            sc.leaf_host.resize(leaf_want);
        }
    }
    auto align128 = [](size_t x) { return (x + 127u) & ~size_t(127u); };
    size_t extra_wave_max_bump = 0;
    for (uint32_t ri = 0; ri < n_rounds; ++ri) {
        const mix_round_t & r = rounds[ri];
        if (r.width == 0 || r.n_active == 0) continue;
        device_target_t * dt = find_dev_target(r.pool);
        if (!dt) continue;
        const size_t cells = (size_t) r.width * r.n_active;
        size_t b = 0;
        if (r.width > 1) {
            b += align128(cells * (size_t) d_out * sizeof(float))            // pc [w,d,nt]
               + align128((size_t) d_out * r.n_active * sizeof(float))       // s  [1,d,nt] / accA
               + align128((size_t) d_out * r.n_active * sizeof(float));      // acc[d,nt]   / accB
        }
        if (r.n_active > n_t && extra_per_active_f32 > 0) {
            b += align128(extra_per_active_f32 * r.n_active * sizeof(float));
        }
        b += align128((size_t) d_out * n_t * sizeof(float))                  // old_rows scatter
           + align128((size_t) d_in * r.n_active * sizeof(float))            // cur gather
           + (size_t) n_per_slot * align128(cells * sizeof(float));          // per-slot gathers
        const uint32_t widx = (ri < tl_round_wave_idx.size()) ? tl_round_wave_idx[ri] : 0u;
        if (widx >= 1u && r.pool == scratch_target_pool) {
            if (b > extra_wave_max_bump) extra_wave_max_bump = b;
        } else {
            dt->pool_bump_bytes += b;
        }
    }
    if (extra_wave_max_bump > 0) {
        if (device_target_t * sdt = find_dev_target(scratch_target_pool)) {
            if (extra_wave_max_bump > sdt->pool_bump_bytes) sdt->pool_bump_bytes = extra_wave_max_bump;
        }
    }
    {
        uint64_t nr = 0, ndev = 0, ncpu = 0;
        for (uint32_t ri = 0; ri < n_rounds; ++ri) {
            const mix_round_t & r = rounds[ri];
            if (r.width == 0 || r.n_active == 0) continue;
            ++nr;
            if (find_dev_target(r.pool)) ++ndev; else ++ncpu;
        }
        g_perf_layers.fetch_add(1, std::memory_order_relaxed);
        g_perf_rounds.fetch_add(nr, std::memory_order_relaxed);
        g_perf_dev_rounds.fetch_add(ndev, std::memory_order_relaxed);
        g_perf_cpu_rounds.fetch_add(ncpu, std::memory_order_relaxed);
    }
    const bool single_dev_target = (dev_targets.size() == 1 && !has_cpu_round);
    const bool single_target = (n_rounds == 1 && !is_round_coalesced(0) &&
                                rounds[0].n_active == n_t && rounds[0].width == n_k);
    ggml_tensor * moe_out      = cmeta->moe_out;
    const bool moe_out_host    = cmeta->moe_out_host;
    const bool direct_out      = single_target && moe_out && cmeta->moe_out_contiguous;

    // P3-A eligibility (n_t <= 8, single device subpool): pin pool_bump to the
    // full [n_k, n_t] envelope before arena sizing so can_carve_rb stays stable
    // across pure-GPU and ~80% mixed-layer steps.
    bool p3a_eligible = (n_t >= 1u && n_t <= 8u && !force_cpu_dev && !scratch_test_split_env &&
                         dev_targets.size() == 1u);
    device_target_t * p3a_dt = p3a_eligible ? &dev_targets[0] : nullptr;
    uint32_t p3a_gpu_pool = p3a_dt ? p3a_dt->pool : 0;
    const expert_scheduler::subpool_t * p3a_gpu_sp = nullptr;
    if (p3a_eligible) {
        for (const auto & bk : buckets) {
            if (bk.first != p3a_gpu_pool) continue;
            if (!bk.second) { p3a_eligible = false; break; }
            if (!p3a_gpu_sp) p3a_gpu_sp = bk.second;
            else if (p3a_gpu_sp != bk.second) { p3a_eligible = false; break; }
        }
        if (!p3a_gpu_sp || !p3a_gpu_sp->dev_buf) p3a_eligible = false;
        if (p3a_eligible && has_cpu_round && !cmeta->zero_safe) p3a_eligible = false;
    }
    if (p3a_eligible && p3a_dt) {
        const size_t full_cells = static_cast<size_t>(n_k) * n_t;
        size_t p3a_bump = 0;
        if (n_k > 1) {
            p3a_bump += align128(full_cells * static_cast<size_t>(d_out) * sizeof(float))
                      + align128(static_cast<size_t>(d_out) * n_t * sizeof(float))
                      + align128(static_cast<size_t>(d_out) * n_t * sizeof(float));
        }
        p3a_bump += align128(static_cast<size_t>(d_out) * n_t * sizeof(float))
                  + align128(static_cast<size_t>(d_in) * n_t * sizeof(float))
                  + static_cast<size_t>(n_per_slot) * align128(full_cells * sizeof(float));
        p3a_dt->pool_bump_bytes = std::max(p3a_dt->pool_bump_bytes, p3a_bump);
    }

    for (device_target_t & t : dev_targets) {
        bool moe_out_same_dev = false;
        if (moe_out && moe_out->buffer) {
            ggml_backend_dev_t m_dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(moe_out->buffer));
            ggml_backend_dev_t t_dev = ggml_backend_get_device(t.be);
            if (m_dev && t_dev && m_dev == t_dev) moe_out_same_dev = true;
        }
        t.moe_out_same_dev = moe_out_same_dev;

        device_exec_ctx_t * dv = stream_moe_backend_device_exec(t.pool);
        const size_t base = ex->layout_ok ? ((ex->result_bytes + 127u) & ~size_t(127u)) : 0;
        const size_t acc_reserve = direct_out ? 0 : acc_bytes;
        const size_t moe_arena_bytes = base + acc_reserve + t.pool_bump_bytes;

        // 3-in-1 shared device scratch arena: if the active route_b_chain plan's
        // within-layer scratch window has enough unused dead tail after layer L's
        // live scratch [0..base), carve MoE t.arena directly out of plan.buf with
        // zero extra device allocation.
        ggml_backend_buffer_t rb_buf = nullptr;
        size_t rb_off_scratch = 0, rb_scratch_size = 0;
        const char * dev_name = (dv && dv->dev) ? ggml_backend_dev_name(dv->dev) : nullptr;
        const bool can_carve_rb = dev_name &&
            route_b_device_scratch_window(dev_name, &rb_buf, &rb_off_scratch, &rb_scratch_size) &&
            rb_buf != nullptr && dv && ggml_backend_buffer_get_type(rb_buf) == dv->arena_buft &&
            rb_scratch_size >= base + moe_arena_bytes;

        ggml_backend_buffer_t rb_moe_buf = nullptr;
        size_t rb_moe_off = 0, rb_moe_size = 0;
        const bool has_rb_moe_base = !can_carve_rb && dev_name &&
            route_b_device_moe_arena_window(dev_name, &rb_moe_buf, &rb_moe_off, &rb_moe_size) &&
            rb_moe_buf != nullptr && dv && ggml_backend_buffer_get_type(rb_moe_buf) == dv->arena_buft;
        ggml_backend_buffer_t rb_bump_buf = nullptr;
        size_t rb_bump_off = 0, rb_bump_size = 0;
        const bool has_rb_moe_bump = !can_carve_rb && dev_name &&
            route_b_device_moe_bump_window(dev_name, &rb_bump_buf, &rb_bump_off, &rb_bump_size) &&
            rb_bump_buf != nullptr && dv && ggml_backend_buffer_get_type(rb_bump_buf) == dv->arena_buft;

        const size_t bump_need = acc_reserve + t.pool_bump_bytes;
        const bool can_use_rb_moe_split = has_rb_moe_bump && rb_bump_size >= bump_need &&
            (base == 0 || (has_rb_moe_base && rb_moe_size >= base));
        const bool can_use_rb_moe_unified = !can_use_rb_moe_split && has_rb_moe_base && rb_moe_size >= moe_arena_bytes;
        if ((has_rb_moe_base || has_rb_moe_bump) && !can_use_rb_moe_split && !can_use_rb_moe_unified) {
            static bool s_logged_moe_short = false;
            if (!s_logged_moe_short) {
                s_logged_moe_short = true;
                fprintf(stderr,
                        "[stream_moe] prefill borrow moe_exec window too small on %s: base %.1f/%.1f MiB bump %.1f/%.1f MiB; "
                        "falling back to dv->arena\n",
                        dev_name, rb_moe_size / (1024.0 * 1024.0), base / (1024.0 * 1024.0),
                        rb_bump_size / (1024.0 * 1024.0), bump_need / (1024.0 * 1024.0));
            }
        }

        if (can_carve_rb) {
            if (!stream_moe_backend_device_ensure(t.pool, 0, stage_est)) {
                LOG_ERROR("stream_moe: device stage alloc failed pool " << t.pool);
                return GGML_STATUS_FAILED;
            }
            const size_t safe_tail_off = rb_off_scratch + base;
            t.arena          = rb_buf;
            t.bump_arena     = rb_buf;
            t.arena_base_off = safe_tail_off;
            t.acc_off        = safe_tail_off + base;
            t.arena_used     = safe_tail_off + base + acc_reserve;
            t.arena_size     = rb_off_scratch + rb_scratch_size;
            t.arena_map      = static_cast<uint8_t *>(stmoe_dev_buffer_host_ptr(rb_buf));
            t.bump_arena_map = t.arena_map;
        } else if (can_use_rb_moe_split) {
            if (!stream_moe_backend_device_ensure(t.pool, 0, stage_est)) {
                LOG_ERROR("stream_moe: device stage alloc failed pool " << t.pool);
                return GGML_STATUS_FAILED;
            }
            t.arena          = (base > 0) ? rb_moe_buf : rb_bump_buf;
            t.bump_arena     = rb_bump_buf;
            t.arena_base_off = (base > 0) ? rb_moe_off : rb_bump_off;
            t.acc_off        = rb_bump_off;
            t.arena_used     = rb_bump_off + acc_reserve;
            t.arena_size     = rb_bump_off + rb_bump_size;
            t.arena_map      = static_cast<uint8_t *>(stmoe_dev_buffer_host_ptr(t.arena));
            t.bump_arena_map = static_cast<uint8_t *>(stmoe_dev_buffer_host_ptr(rb_bump_buf));
        } else if (can_use_rb_moe_unified) {
            if (!stream_moe_backend_device_ensure(t.pool, 0, stage_est)) {
                LOG_ERROR("stream_moe: device stage alloc failed pool " << t.pool);
                return GGML_STATUS_FAILED;
            }
            t.arena          = rb_moe_buf;
            t.bump_arena     = rb_moe_buf;
            t.arena_base_off = rb_moe_off;
            t.acc_off        = rb_moe_off + base;
            t.arena_used     = rb_moe_off + base + acc_reserve;
            t.arena_size     = rb_moe_off + rb_moe_size;
            t.arena_map      = static_cast<uint8_t *>(stmoe_dev_buffer_host_ptr(rb_moe_buf));
            t.bump_arena_map = t.arena_map;
        } else {
            if (!stream_moe_backend_device_ensure(t.pool, moe_arena_bytes, stage_est)) {
                LOG_ERROR("stream_moe: device arena/stage alloc failed pool " << t.pool);
                return GGML_STATUS_FAILED;
            }
            t.arena          = dv->arena;
            t.bump_arena     = dv->arena;
            t.arena_base_off = 0;
            t.acc_off        = base;
            t.arena_used     = base + acc_reserve;
            t.arena_size     = dv->arena ? ggml_backend_buffer_get_size(dv->arena) : 0;
            t.arena_map      = dv->arena_map;
            t.bump_arena_map = dv->arena_map;
        }
        t.stage      = dv->stage;
        t.stage_map  = dv->stage_map;
        t.stage_size = dv->stage ? ggml_backend_buffer_get_size(dv->stage) : 0;
        t.stage_can_async = (t.stage != nullptr && t.be != nullptr &&
                             ggml_backend_buffer_get_type(t.stage) == ggml_backend_get_default_buffer_type(t.be));
        if (t.stage_can_async) {
            static constexpr size_t kAsyncStageCap = 4u * 1024u * 1024u;
            void * hp = g_pinned_stage_h2d.ensure(ggml_backend_get_device(t.be), kAsyncStageCap);
            t.stage_host_buf = static_cast<uint8_t *>(hp);
            t.stage_host_cap = hp ? kAsyncStageCap : 0;
            t.stage_host_dirty_begin = 0;
            t.stage_host_dirty_end   = 0;
        }
        const bool p3a_will_run = p3a_eligible && t.pool == p3a_gpu_pool &&
                                  t.stage_can_async && t.stage_host_buf != nullptr;
        if (p3a_eligible && t.pool == p3a_gpu_pool && !p3a_will_run) {
            p3a_eligible = false;
        }
        t.gf = p3a_will_run ? nullptr : ggml_new_graph_custom(ctx, (n_t <= 8) ? 512 : 4096, false);
        if (direct_out) {
            t.acc_buf  = nullptr;
            t.acc_data = nullptr;
            t.acc      = nullptr;
            t.acc_cur  = nullptr;
        } else {
            if (single_dev_target && moe_out_same_dev && cmeta->moe_out_contiguous) {
                t.acc_buf  = moe_out->buffer;
                t.acc_data = moe_out->data;
            } else {
                t.acc_buf  = t.bump_arena;
                t.acc_data = stmoe_buffer_offset(t.bump_arena, t.acc_off);
            }
            if (!p3a_will_run) {
                t.acc = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, n_t);
                t.acc->nb[0] = 4; t.acc->nb[1] = (size_t) d_out * 4;
                t.acc->buffer = t.acc_buf;
                t.acc->data   = t.acc_data;
                if (t.bump_arena_map && t.acc_buf == t.bump_arena) {
                    std::memset(t.bump_arena_map + t.acc_off, 0, acc_bytes);
                } else if (acc_bytes <= 256u * 1024u && t.be && t.acc_buf &&
                           ggml_backend_buffer_get_type(t.acc_buf) == ggml_backend_get_default_buffer_type(t.be)) {
                    const void * zptr = g_pinned_zero.get(ggml_backend_get_device(t.be), acc_bytes);
                    if (zptr) {
                        ggml_backend_tensor_set_async(t.be, t.acc, zptr, 0, acc_bytes);
                    } else {
                        ggml_backend_tensor_memset(t.acc, 0, 0, acc_bytes);
                    }
                } else {
                    ggml_backend_tensor_memset(t.acc, 0, 0, acc_bytes);
                }
                t.acc_cur = t.acc;
            } else {
                t.acc     = nullptr;
                t.acc_cur = nullptr;
            }
        }
    }

    // CPU acc_d zeroing is deferred until after GPU Wave 0 submit to overlap with GPU compute.

#ifdef STREAM_MOE_TEMP
    // ACC / SUM_ROWS micro-bench (STREAM_MOE_TMP_ACC_BENCH=1), min of 5, on the
    // device: ACC [d,k] += [d,k]; SUM_ROWS sums the k axis ([k,d] -> [1,d], the
    // real expert-fold shape). Shows fixed vs proportional cost in k.
    static const bool acc_bench_env = std::getenv("STREAM_MOE_TMP_ACC_BENCH") != nullptr;
    if (acc_bench_env && !dev_targets.empty()) {
        static bool acc_benched = false;
        if (!acc_benched) {
            acc_benched = true;
            device_target_t & dt = dev_targets[0];
            const int64_t d = 2048;
            const int64_t ks[] = { 1, 2, 4, 8, 16, 32, 64, 128, 256, 512 };
            auto run = [&](ggml_context * bctx, ggml_cgraph * gf) -> double {
                double best = 1e9;
                for (int rep = 0; rep < 5; ++rep) {
                    const auto t0 = std::chrono::steady_clock::now();
                    ggml_backend_graph_compute_async(dt.be, gf);
                    ggml_backend_synchronize(dt.be);
                    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    if (ms < best) best = ms;
                }
                (void) bctx;
                return best;
            };
            for (int64_t k : ks) {
                {   // ACC [d,k] += [d,k]
                    ggml_init_params ip = { 8u * 1024u * 1024u, nullptr, true };
                    ggml_context * bctx = ggml_init(ip);
                    ggml_tensor * a = ggml_new_tensor_2d(bctx, GGML_TYPE_F32, d, k);
                    ggml_tensor * b = ggml_new_tensor_2d(bctx, GGML_TYPE_F32, d, k);
                    a->buffer = dt.arena; a->data = stmoe_buffer_offset(dt.arena, 0);
                    b->buffer = dt.arena; b->data = stmoe_buffer_offset(dt.arena, (size_t) (d * k) * 4);
                    ggml_tensor * node = ggml_acc_inplace(bctx, a, b, (size_t) d * 4, (size_t) d * k * 4, (size_t) d * k * 4, 0);
                    ggml_cgraph * gf = ggml_new_graph(bctx);
                    ggml_build_forward_expand(gf, node);
                    std::fprintf(stderr, "[accbench] ACC      d=%lld k=%-4lld min_ms=%.4f\n", (long long) d, (long long) k, run(bctx, gf));
                    ggml_free(bctx);
                }
                {   // SUM_ROWS over k: [k,d] -> [1,d]
                    ggml_init_params ip = { 8u * 1024u * 1024u, nullptr, true };
                    ggml_context * bctx = ggml_init(ip);
                    ggml_tensor * b = ggml_new_tensor_2d(bctx, GGML_TYPE_F32, k, d);
                    b->buffer = dt.arena; b->data = stmoe_buffer_offset(dt.arena, 0);
                    ggml_tensor * node = ggml_sum_rows(bctx, b);
                    ggml_cgraph * gf = ggml_new_graph(bctx);
                    ggml_build_forward_expand(gf, node);
                    std::fprintf(stderr, "[accbench] SUMROWS  k=%-4lld d=%lld min_ms=%.4f\n", (long long) k, (long long) d, run(bctx, gf));
                    ggml_free(bctx);
                }
            }
        }
    }
#endif

#ifdef STREAM_MOE_TEMP
    static tmr_acc_t g_rounds_dec{ "chain_rounds_dec" }, g_rounds_pre{ "chain_rounds_pre" },
                      g_tail_dec{ "chain_tail_dec" }, g_tail_pre{ "chain_tail_pre" };
    tmr_acc_t & _rt = (n_t >= 1 && n_t <= 8) ? g_rounds_dec : g_rounds_pre;
    tmr_acc_t & _tt = (n_t >= 1 && n_t <= 8) ? g_tail_dec : g_tail_pre;
    auto _ch_t0 = std::chrono::steady_clock::now();
#endif
    static thread_local std::vector<int32_t> tl_slot_by_exp;
    auto & slot_by_exp = tl_slot_by_exp;
    slot_by_exp.assign(n_expert, -1);
    for (const auto & h : pins) {
        if (h.pinned && h.layer == static_cast<uint32_t>(layer) && h.expert < n_expert) {
            slot_by_exp[h.expert] = h.slot;
        }
    }
    struct cpu_scatter_entry_t {
        ggml_tensor *   per_token;
        const int32_t * t_sorted;
        uint32_t        n_active;
    };
    static thread_local std::vector<cpu_scatter_entry_t> tl_cpu_scatters;
    auto & cpu_scatters = tl_cpu_scatters;
    cpu_scatters.clear();

    const moe_layer_plan_t * plan_tail = moe_chain_layer_plan(layer);
    const moe_layer_plan_t * plan_head_next = (next_layer == layer + 1) ? moe_chain_layer_plan(next_layer) : nullptr;
    device_target_t * single_dt = nullptr;
    std::string single_dev_name;
    std::shared_ptr<const p3a_tier2_meta_t> p3a_tier2;
    bool t_gf_views_fixed = false;
    const bool p3a_active    = p3a_eligible;
    const bool p3a_pure_gpu  = p3a_active && single_dev_target;

    // Non-P3A (prefill) or mixed CPU+GPU rounds still read weights from flex_w_leaf;
    // pure-GPU P3A uploads compacted weights asynchronously via P3A_UP_W_NEW instead.
    if (flex_w_host != nullptr && flex_w_leaf != nullptr && !p3a_pure_gpu) {
        const size_t w_bytes = static_cast<size_t>(n_t) * n_k * sizeof(float);
        if (flex_w_leaf->buffer && !ggml_backend_buft_is_host(ggml_backend_buffer_get_type(flex_w_leaf->buffer))) {
            ggml_backend_tensor_set(flex_w_leaf, flex_w_host, 0, w_bytes);
        } else {
            std::memcpy(flex_w_leaf->data, flex_w_host, w_bytes);
        }
    }

    if (p3a_active) {
        device_target_t & t = *p3a_dt;
        const size_t full_cells = static_cast<size_t>(n_k) * n_t;
        int32_t * raw_exp  = c.scratch->a32(full_cells);
        int32_t * raw_slot = c.scratch->a32(full_cells);
        for (uint32_t tok = 0; tok < n_t; ++tok) {
            for (uint32_t k = 0; k < n_k; ++k) {
                const size_t q = static_cast<size_t>(tok) * n_k + k;
                const int32_t e = ids_compact[q];
                if (e == -1 && flex_route_enabled()) {
                    raw_exp[q]  = 0;
                    raw_slot[q] = -1;
                    continue;
                }
                if (e < 0 || e >= static_cast<int32_t>(n_expert)) {
                    LOG_ERROR("stream_moe: p3a invalid expert id L" << layer);
                    return GGML_STATUS_FAILED;
                }
                if (expert_pool[static_cast<size_t>(e)] == static_cast<int32_t>(p3a_gpu_pool)) {
                    int32_t local_slot = -1;
                    if (use_scratch_dma && tl_scratch_local_slot[static_cast<size_t>(e)] >= 0) {
                        local_slot = tl_scratch_local_slot[static_cast<size_t>(e)];
                    } else {
                        const int32_t gslot = slot_by_exp[static_cast<size_t>(e)];
                        if (gslot < 0) {
                            LOG_ERROR("stream_moe: p3a missing slot L" << layer);
                            return GGML_STATUS_FAILED;
                        }
                        local_slot = gslot - static_cast<int32_t>(p3a_gpu_sp->slot_begin);
                    }
                    raw_exp[q]  = e;
                    raw_slot[q] = local_slot;
                } else {
                    raw_exp[q]  = 0;
                    raw_slot[q] = -1;
                }
            }
        }

        // Keep fixed full width n_k with -1 sentinels in raw_slot on Decode P3-A so
        // mixed layers collapse to a single cached CUDA graph per (layer, mode, n_t)
        // instead of cycling through w_eff x p3a_w_mode and triggering repeated
        // cudaGraphInstantiate stalls, while also avoiding w_idx H2D + k_get_rows_float.
        const uint32_t w_eff           = n_k;
        const bool     p3a_full_width  = true;
        const bool     use_host_w      = (flex_w_host != nullptr);
        const bool     use_prefix_view = false;
        const uint8_t  p3a_w_mode      = use_host_w ? 2u : 0u;

        int32_t * p3a_ids_exp  = raw_exp;
        int32_t * p3a_ids_slot = raw_slot;
        int32_t * p3a_w_idx    = nullptr;
        float *   p3a_w_data   = nullptr;
        if (use_host_w) {
            p3a_w_data = reinterpret_cast<float *>(c.scratch->a32(full_cells));
            for (size_t q = 0; q < full_cells; ++q) {
                p3a_w_data[q] = (raw_slot[q] >= 0) ? flex_w_host[q] : 0.0f;
            }
        }

        tier2_fusion_check_t tier2{};
        uint8_t p3a_mode = P3A_MIXED_MOE;
        if (p3a_pure_gpu) {
            ggml_backend_dev_t bdev = ggml_backend_get_device(t.be);
            const char * dev_name_c = bdev ? ggml_backend_dev_name(bdev) : "";
            const std::string gpu_dev_name = dev_name_c ? dev_name_c : "";
            p3a_tier2 = get_or_build_tier2_meta(
                layer, next_layer, 0, t.be, gpu_dev_name, t.moe_out_same_dev,
                plan_tail, plan_head_next, 0, 4096);
            tier2 = p3a_tier2->tier2;
            p3a_mode = tier2.can_fuse_tail
                ? (tier2.can_fuse_head ? P3A_PURE_MOE_TAIL_HEAD : P3A_PURE_MOE_TAIL)
                : P3A_PURE_MOE_ONLY;
            single_dt = &t;
            single_dev_name = gpu_dev_name;
        }

        const p3a_slot_id_t slot_id{
            route_b_active_chain_key(), layer, p3a_mode, static_cast<uint8_t>(n_t),
            static_cast<uint8_t>(w_eff), p3a_w_mode
        };
        p3a_moe_key_t mkey{};
        mkey.build_id         = route_b_build_id();
        mkey.layer            = layer;
        mkey.next_layer       = (p3a_mode == P3A_PURE_MOE_TAIL_HEAD) ? next_layer : -1;
        mkey.mode             = p3a_mode;
        mkey.pool             = t.pool;
        mkey.be               = t.be;
        mkey.subpool_dev_buf  = p3a_gpu_sp->dev_buf;
        mkey.sp_stride_slots  = p3a_gpu_sp->n_slots + p3a_gpu_sp->n_scratch;
        mkey.n_k              = n_k;
        mkey.w_eff            = w_eff;
        mkey.n_t              = n_t;
        mkey.arena            = t.arena;
        mkey.bump_arena       = t.bump_arena;
        mkey.arena_base_off   = t.arena_base_off;
        mkey.acc_off          = t.acc_off;
        mkey.stage            = t.stage;
        mkey.moe_out_data     = moe_out ? moe_out->data : nullptr;
        mkey.ex               = ex;
        mkey.direct_out       = direct_out;
        mkey.moe_out_same_dev = t.moe_out_same_dev;
        mkey.w_mode           = p3a_w_mode;

        p3a_moe_entry_t hit;
        bool p3a_hit_ok = false;
        if (g_p3a_cache.find_moe(slot_id, mkey, hit)) {
            size_t dirty_begin = SIZE_MAX, dirty_end = 0;
            bool stage_ok = true;
            for (uint8_t ui = 0; ui < hit.n_uploads; ++ui) {
                const auto & u = hit.uploads[ui];
                if (u.stage_off + u.nbytes > t.stage_host_cap ||
                    (t.stage_size > 0 && u.stage_off + u.nbytes > t.stage_size)) {
                    stage_ok = false;
                    break;
                }
                const void * src_ptr = nullptr;
                if (u.kind == P3A_UP_IDS_SLOT) src_ptr = p3a_ids_slot;
                else if (u.kind == P3A_UP_IDS_EXP) src_ptr = p3a_ids_exp;
                else if (u.kind == P3A_UP_W_IDX) src_ptr = p3a_w_idx;
                else if (u.kind == P3A_UP_W_NEW) src_ptr = p3a_w_data;
                else if (u.kind == P3A_UP_HOST_SRC && u.host_src) src_ptr = u.host_src->data;
                if (!src_ptr) { stage_ok = false; break; }
                std::memcpy(t.stage_host_buf + u.stage_off, src_ptr, u.nbytes);
                dirty_begin = std::min(dirty_begin, u.stage_off);
                dirty_end   = std::max(dirty_end, u.stage_off + u.nbytes);
            }
            if (stage_ok) {
                if (dirty_end > dirty_begin) {
                    t.stage_host_dirty_begin = dirty_begin;
                    t.stage_host_dirty_end   = dirty_end;
                    t.stage_used             = dirty_end;
                }
                t.gf = hit.gf;
                if (direct_out) t.result = hit.result_tensor;
                t_gf_views_fixed = true;
                p3a_hit_ok = true;
            }
        }

        if (!p3a_hit_ok) {
            const size_t gf_cap = std::max<size_t>(512u, 256u + tier2.tail_need + tier2.head_need);
            const size_t pctx_bytes =
                ggml_graph_overhead_custom(gf_cap, false) + 256u * ggml_tensor_overhead() + 4096u;
            auto moe_mem = g_p3a_cache.prepare_moe_backing(slot_id, pctx_bytes);
            ggml_context * pctx = ggml_init({ moe_mem->size(), moe_mem->data(), true });
            if (!pctx) {
                LOG_ERROR("stream_moe: p3a ggml_init failed L" << layer);
                return GGML_STATUS_ALLOC_FAILED;
            }
            ggml_cgraph * pgf = ggml_new_graph_custom(pctx, gf_cap, false);
            if (!pgf) {
                ggml_free(pctx);
                LOG_ERROR("stream_moe: p3a new_graph failed L" << layer);
                return GGML_STATUS_ALLOC_FAILED;
            }
            if (pgf->use_counts && pgf->visited_hash_set.size > 0) {
                std::memset(pgf->use_counts, 0, pgf->visited_hash_set.size * sizeof(int32_t));
            }
            pgf->uid = 0;

            std::array<p3a_stage_upload_t, chain_ctx_t::k_p3a_upload_cap> uploads{};
            uint8_t n_uploads = 0;
            bool cacheable = true;
            c.ctx = pctx;
            c.dev = &t;
            c.gf  = pgf;
            c.p3a_uploads   = uploads.data();
            c.p3a_n_uploads = &n_uploads;
            c.p3a_cacheable = &cacheable;

            b.r               = nullptr;
            b.w_b             = w_eff;
            b.n_active        = n_t;
            b.tok_full        = true;
            b.cell_full       = p3a_full_width && !use_host_w;
            b.p3a_prefix_view = use_prefix_view;
            b.t_round         = nullptr;
            b.order           = nullptr;
            b.ids_exp         = p3a_ids_exp;
            b.ids_slot        = p3a_ids_slot;
            b.ids_w_idx       = p3a_w_idx;
            b.w_data          = p3a_w_data;
            b.round_sp        = p3a_gpu_sp;
            b.clear_round();
            b.n_arena = 0; b.n_heap = 0;

            ggml_tensor * last = append_bucket_chain_compact(b);
            if (!last) {
                b.p3a_prefix_view = false; b.ids_w_idx = nullptr; b.w_data = nullptr;
                c.ctx = ctx; c.dev = nullptr; c.gf = nullptr;
                c.p3a_uploads = nullptr; c.p3a_n_uploads = nullptr; c.p3a_cacheable = nullptr;
                ggml_free(pctx);
                LOG_ERROR("stream_moe: p3a chain append failed L" << layer);
                return GGML_STATUS_FAILED;
            }
            ggml_tensor acc_dest_shell{};
            acc_dest_shell.buffer = t.acc_buf;
            acc_dest_shell.data   = t.acc_data;
            ggml_tensor * out_dest = nullptr;
            if (p3a_pure_gpu) {
                if (direct_out) {
                    if (t.moe_out_same_dev) out_dest = moe_out;
                } else if (t.acc_data) {
                    out_dest = &acc_dest_shell;
                }
            } else if (t.acc_data) {
                out_dest = &acc_dest_shell;
            }
            ggml_tensor * per_token = append_expert_fold(b, last, out_dest, true);
            b.p3a_prefix_view = false; b.ids_w_idx = nullptr; b.w_data = nullptr;
            c.ctx = ctx; c.dev = nullptr; c.gf = nullptr;
            c.p3a_uploads = nullptr; c.p3a_n_uploads = nullptr; c.p3a_cacheable = nullptr;
            if (!per_token || per_token->ne[1] != static_cast<int64_t>(n_t)) {
                ggml_free(pctx);
                LOG_ERROR("stream_moe: p3a fold failed L" << layer);
                return GGML_STATUS_FAILED;
            }
            if (direct_out) {
                t.result = per_token;
            }
            if (p3a_pure_gpu && tier2.can_fuse_tail && plan_tail) {
                if (tier2.can_fuse_head) {
                    if (const moe_layer_exec_t * ex_head = moe_chain_layer_exec(next_layer)) {
                        fix_layer_input_layouts(ex_head);
                    }
                }
                append_non_alias_nodes(pgf, plan_tail->tail, t.be);
                if (tier2.can_fuse_head && plan_head_next) {
                    append_non_alias_nodes(pgf, plan_head_next->head, t.be);
                }
            }
            fix_view_buffers(pgf);
            seed_fusion_use_counts(pgf);

            if (cacheable && c.owned.empty()) {
                pgf->uid = next_p3a_graph_uid();
                p3a_moe_entry_t entry;
                entry.key           = mkey;
                entry.pctx          = pctx;
                entry.gf            = pgf;
                entry.result_tensor = direct_out ? per_token : nullptr;
                entry.uploads       = uploads;
                entry.n_uploads     = n_uploads;
                g_p3a_cache.store_moe(slot_id, std::move(entry));
            } else {
                p3a_temp_ctxs.ctxs.push_back(pctx);
                p3a_temp_ctxs.mems.push_back(std::move(moe_mem));
            }
            t.gf = pgf;
            t_gf_views_fixed = true;
        }
        if (p3a_pure_gpu && tier2.can_fuse_tail && p3a_tier2) {
            if (tier2.can_fuse_head) {
                if (const moe_layer_exec_t * ex_head = moe_chain_layer_exec(next_layer)) {
                    fix_layer_input_layouts(ex_head);
                }
            }
            dispatch_tier2_relays_from_list(p3a_tier2->incoming_relays, executed_relays, cpu, single_dev_name);
            out_fused_tail = true;
            out_fused_head_next = tier2.can_fuse_head;
        }
    }

    // Overlap mixed-layer GPU compute with CPU round graph construction:
    // p3a_dt->gf is already built and independent of gf_cpu (CPU device-leaf
    // D2H is deferred until after submit via c.deferred_d2h).
    bool p3a_early_submitted = false;
    if (p3a_active && has_cpu_round && p3a_dt && p3a_dt->gf && p3a_dt->gf->n_nodes > 0 && tl_extra_waves.empty()) {
        device_target_t & t = *p3a_dt;
        if (c.sched && t.be) {
            sched_register_pool_fast(*c.sched, t.pool, t.be);
        }
        flush_stage_host(&t);
        t.hw_submit_t0 = std::chrono::steady_clock::now();
        if (ggml_backend_graph_compute_async(t.be, t.gf) != GGML_STATUS_SUCCESS) {
            LOG_ERROR("stream_moe: device graph submit failed pool " << t.pool);
            if (t.be) ggml_backend_synchronize(t.be);
            return GGML_STATUS_FAILED;
        }
        p3a_early_submitted = true;
    }

    ggml_tensor * cpu_result = nullptr;
    for (uint32_t ri = 0; ri < n_rounds; ++ri) {
        const mix_round_t & r = rounds[ri];
        if (r.width == 0 || r.n_active == 0) continue;
        device_target_t * dt = find_dev_target(r.pool);
        if (p3a_active && dt != nullptr) continue;
        if (!dt) {
            if (!gf_cpu) {
                gf_cpu = ggml_new_graph_custom(ctx, (n_t <= 8u) ? 512 : 4096, false);
            }
            has_cpu_round = true;
        }
        const uint32_t r_wave_idx = (ri < tl_round_wave_idx.size()) ? tl_round_wave_idx[ri] : 0u;
        const bool is_extra_wave = (dt != nullptr && r_wave_idx >= 1u &&
                                    static_cast<size_t>(r_wave_idx - 1u) < tl_extra_waves.size());
        ggml_tensor * saved_dt_acc_cur = nullptr;
        size_t        saved_arena_used = 0;
        c.dev = dt;
        if (is_extra_wave) {
            auto & ew = tl_extra_waves[static_cast<size_t>(r_wave_idx - 1u)];
            if (!ew.gf) ew.gf = ggml_new_graph_custom(ctx, 1024, false);
            // Extra waves execute strictly after t.gf on the same device stream, so
            // bump arena after t.acc can be reused and acc_cur resets to leaf t.acc
            // to avoid re-expanding t.gf's subgraph into ew.gf.
            saved_arena_used = dt->arena_used;
            dt->arena_used   = dt->acc_off + (direct_out ? 0 : acc_bytes);
            saved_dt_acc_cur = dt->acc_cur;
            dt->acc_cur      = dt->acc;
            c.gf             = ew.gf;
        } else {
            c.gf = dt ? dt->gf : gf_cpu;
        }
        const bool r_coalesced = is_round_coalesced(ri);
        const bool r_flat_cpu  = is_round_flat_cpu(ri);
        b.r = &r;
        b.w_b = r.width; b.n_active = r.n_active;
        b.tok_full  = (!r_flat_cpu) && (r.n_active == n_t);
        b.cell_full = b.tok_full && (!r_coalesced) && (r.width == n_k);

        // Build tight column order: coalesced rounds keep identity order so
        // rank-slice boundaries stay contiguous; non-coalesced fast scatter paths
        // sort ascending by token index; backends without SET_ROWS use scatter_plan.
        b.t_round = reinterpret_cast<uint32_t *>(c.scratch->a32(r.n_active));
        for (uint32_t a = 0; a < r.n_active; ++a) {
            b.t_round[a] = b.scat(a, 0).t;
        }
        const bool use_fast_scatter = (!dt) || dt->supports_set_rows || direct_out || b.tok_full;
        scatter_plan_t sp{};
        if (r_coalesced) {
            c.scratch->sp_order.resize(r.n_active);
            for (uint32_t i = 0; i < r.n_active; ++i) {
                c.scratch->sp_order[i] = i;
            }
            b.order = c.scratch->sp_order.data();
        } else if (use_fast_scatter) {
            c.scratch->sp_order.resize(r.n_active);
            bool sorted = true;
            for (uint32_t i = 0; i < r.n_active; ++i) {
                c.scratch->sp_order[i] = i;
                if (i > 0 && b.t_round[i - 1] > b.t_round[i]) sorted = false;
            }
            if (!sorted) {
                std::sort(c.scratch->sp_order.begin(), c.scratch->sp_order.end(),
                          [&](uint32_t a, uint32_t b_idx) { return b.t_round[a] < b.t_round[b_idx]; });
            }
            b.order = c.scratch->sp_order.data();
        } else {
            sp = build_scatter_plan(b.t_round, r.n_active, n_t,
                                    c.scratch->sp_order, c.scratch->sp_segs);
            if (sp.n_order != r.n_active) {
                LOG_ERROR("stream_moe: chain_buckets scatter_plan failed L" << layer
                          << " round " << ri << " (n_active " << r.n_active << ")");
                return GGML_STATUS_FAILED;
            }
            b.order = sp.order;
        }

        // tight-order ids (expert id + pool-local slot id).
        const size_t n_cells = (size_t) r.width * r.n_active;
        b.ids_exp  = c.scratch->a32(n_cells);
        b.ids_slot = c.scratch->a32(n_cells);
        std::fill(b.ids_exp,  b.ids_exp  + n_cells, 0);
        std::fill(b.ids_slot, b.ids_slot + n_cells, 0);
        bool ok = true;
        const expert_scheduler::subpool_t * round_sp = nullptr;
        for (uint32_t i = 0; i < r.n_active && ok; ++i) {
            const uint32_t a = b.order[i];
            for (uint32_t s = 0; s < r.width; ++s) {
                const int32_t e = b.rid(a, s);
                const size_t idx = (size_t) i * r.width + s;
                if (e == -1 && r_coalesced && dt != nullptr) {
                    b.ids_exp[idx]  = 0;
                    b.ids_slot[idx] = -1;
                    continue;
                }
                if (e < 0 || e >= static_cast<int32_t>(n_expert)) { ok = false; break; }
                if (use_scratch_dma && dt != nullptr && tl_scratch_local_slot[static_cast<size_t>(e)] >= 0) {
                    const expert_scheduler::subpool_t * osp = scratch_target_sp;
                    if (!osp) { ok = false; break; }
                    if (!round_sp) round_sp = osp;
                    else if (osp != round_sp) {
                        LOG_ERROR("stream_moe: mixed subpool in round L" << layer);
                        ok = false; break;
                    }
                    b.ids_exp[idx]  = e;
                    b.ids_slot[idx] = tl_scratch_local_slot[static_cast<size_t>(e)];
                    continue;
                }
                const int32_t slot = slot_by_exp[static_cast<size_t>(e)];
                if (slot < 0) { ok = false; break; }
                const expert_scheduler::subpool_t * osp = c.sched->subpool_of_slot(slot);
                if (!osp) { ok = false; break; }
                if (!round_sp) round_sp = osp;
                else if (osp != round_sp) {
                    LOG_ERROR("stream_moe: mixed subpool in round L" << layer);
                    ok = false; break;
                }
                b.ids_exp[idx]  = e;
                b.ids_slot[idx] = slot - static_cast<int32_t>(osp->slot_begin);
            }
        }
        if (!ok) { LOG_ERROR("stream_moe: chain_buckets ids staging failed L" << layer); return GGML_STATUS_FAILED; }
#ifdef STREAM_MOE_TEMP
        if ([]() { static const bool v = std::getenv("STREAM_MOE_TMP_CHAIN_DEBUG") != nullptr; return v; }()) {
            fprintf(stderr, "[chain_buckets]   r%zu: pool=%u dev=%d w_b=%u n_active=%u segs=%u\n",
                    ri, r.pool, dt ? 1 : 0, r.width, r.n_active, sp.n_segs);
        }
#endif
        b.clear_round();
        b.round_sp = round_sp;
        b.n_arena = 0; b.n_heap = 0;
        ggml_tensor * last = append_bucket_chain_compact(b);
        if (!last) { LOG_ERROR("stream_moe: chain_buckets append failed L" << layer); return GGML_STATUS_FAILED; }
        ggml_tensor * out_dest = nullptr;
        if (direct_out) {
            if (dt && dt->moe_out_same_dev) {
                out_dest = moe_out;
            } else if (!dt && moe_out_host) {
                out_dest = moe_out;
            }
        }
        const bool allow_zc_fold = (dt != nullptr) || (n_cpu_rounds == 1);
        ggml_tensor * per_token = append_expert_fold(b, last, out_dest, allow_zc_fold);
        if (!per_token) return GGML_STATUS_FAILED;
        if (per_token->ne[1] != (int64_t) r.n_active) {
            LOG_ERROR("stream_moe: chain_buckets fold width " << per_token->ne[1]
                      << " != n_active " << r.n_active << " L" << layer);
            return GGML_STATUS_FAILED;
        }
        if (direct_out) {
            // Single target: per_token is the whole answer -> write moe_out
            // directly (in-place if out_dest is set, otherwise bind fresh).
            if (dt) {
                dt->result = per_token;
            } else {
                cpu_result = per_token;
                if (!out_dest) {
                    b.bind_fresh(per_token, (size_t)(c.d_out * c.n_t) * sizeof(float), false);
                }
            }
        } else if (!dt) {
            // CPU round: expand per_token once and scatter-add into c.acc_d directly
            // on the host after gf_cpu completes (eliminates thousands of GGML_OP_ACC
            // graph nodes and OpenMP barriers per layer).
            int32_t * t_sorted = c.scratch->a32(r.n_active);
            for (uint32_t i = 0; i < r.n_active; ++i) {
                t_sorted[i] = static_cast<int32_t>(b.t_round[b.order[i]]);
            }
            ggml_build_forward_expand(c.gf, per_token);
            cpu_scatters.push_back({ per_token, t_sorted, r.n_active });
        } else if (b.tok_full) {
            // Device round covering all n_t tokens in ascending order 0..n_t-1.
            ggml_tensor * a = ggml_add_inplace(c.ctx, dt->acc_cur, per_token);
            dt->acc_cur = a;
            ggml_build_forward_expand(c.gf, a);
        } else if (dt->supports_set_rows) {
            int32_t * t_sorted = c.scratch->a32(r.n_active);
            for (uint32_t i = 0; i < r.n_active; ++i) {
                t_sorted[i] = static_cast<int32_t>(b.t_round[b.order[i]]);
            }
            // Device sparse scatter-add in 3 ops: GET_ROWS + ADD_INPLACE + SET_ROWS.
            int64_t ine[4] = { (int64_t) r.n_active, 1, 1, 1 };
            size_t  inb[4] = { 4, (size_t) r.n_active * 4, (size_t) r.n_active * 4,
                               (size_t) r.n_active * 4 };
            ggml_tensor * idx_leaf = bucket_upload_leaf(c, GGML_TYPE_I32, ine, inb, t_sorted);
            ggml_tensor * old_rows = ggml_get_rows(c.ctx, dt->acc_cur, idx_leaf);
            b.bind_fresh(old_rows, static_cast<size_t>(c.d_out) * r.n_active * sizeof(float), false);
            ggml_tensor * sum_rows = ggml_add_inplace(c.ctx, old_rows, per_token);
            ggml_tensor * sr = ggml_set_rows(c.ctx, dt->acc_cur, sum_rows, idx_leaf);
            dt->acc_cur = sr;
            ggml_build_forward_expand(c.gf, sr);
        } else {
            // Fallback for device backends without GGML_OP_SET_ROWS: acc_inplace per run.
            ggml_tensor * acc = dt->acc;
            const size_t col = (size_t)(c.d_out) * 4;
            for (uint32_t si = 0; si < sp.n_segs; ++si) {
                const scatter_seg_t & seg = sp.segs[si];
                if (seg.len == 0) continue;
                ggml_tensor * pv = ggml_view_2d(c.ctx, per_token, c.d_out, seg.len,
                                                per_token->nb[1], (size_t) seg.src * per_token->nb[1]);
                ggml_tensor * a = ggml_acc_inplace(c.ctx, acc, pv,
                                                   (size_t) seg.delta * col, acc_bytes, acc_bytes,
                                                   (size_t) seg.dst * col);
                ggml_build_forward_expand(c.gf, a);
            }
        }
        if (is_extra_wave) {
            dt->acc_cur    = saved_dt_acc_cur;
            dt->arena_used = saved_arena_used;
        }
    }
    c.dev = nullptr;

    // Opportunistic single-device MoE + Tail(L) [+ Head(L+1)] graph fusion (Tier 2).
    // If all active expert tokens for layer L compute on a single device,
    // and Tail(L) (and optionally Head(L+1)) reside on this same device,
    // chain them directly into t.gf so the hardware queue executes them in a
    // single queue submission ("single break per layer").
    if (!p3a_pure_gpu && single_dev_target && dev_targets.size() == 1 && tl_extra_waves.empty()) {
        single_dt = &dev_targets[0];
        ggml_backend_dev_t bdev = ggml_backend_get_device(single_dt->be);
        const char * dev_name_c = bdev ? ggml_backend_dev_name(bdev) : "";
        single_dev_name = dev_name_c ? dev_name_c : "";

        bool tail_overflow = false;
        const tier2_fusion_check_t tier2 = check_tier2_fusion(
            layer, single_dt->be, single_dev_name, single_dt->moe_out_same_dev,
            plan_tail, plan_head_next, single_dt->gf->n_nodes, single_dt->gf->size, &tail_overflow);
        if (tail_overflow) {
            fprintf(stderr, "[tier2] tail overflow L%d: need %zu nodes, capacity %d\n",
                    layer, static_cast<size_t>(single_dt->gf->n_nodes) + tier2.tail_need, single_dt->gf->size);
            return GGML_STATUS_FAILED;
        }

        const bool can_fuse_tail = tier2.can_fuse_tail;
        const bool can_fuse_head = tier2.can_fuse_head;
        bool can_fuse_head_next = false;
        if (can_fuse_tail) {
            dispatch_tier2_incoming_relays(layer, next_layer, can_fuse_head, single_dev_name,
                                           plan_tail, plan_head_next, executed_relays, cpu, single_dt->be);
            append_non_alias_nodes(single_dt->gf, plan_tail->tail, single_dt->be);
            out_fused_tail = true;
            if (can_fuse_head) {
                append_non_alias_nodes(single_dt->gf, plan_head_next->head, single_dt->be);
                out_fused_head_next = true;
            }
            can_fuse_head_next = can_fuse_head;
        }
#ifdef STREAM_MOE_TEMP
        if (std::getenv("STREAM_MOE_TIER2_DEBUG") || std::getenv("STREAM_MOE_TMP_DENSE_DEBUG")) {
            fprintf(stderr, "[fuse_tier2] L%d: dev='%s' can_tail=%d fused_tail=%d can_head=%d fused_head_next=%d (next_L=%d)\n",
                    layer, single_dev_name.c_str(), can_fuse_tail ? 1 : 0, out_fused_tail ? 1 : 0,
                    can_fuse_head_next ? 1 : 0, out_fused_head_next ? 1 : 0, next_layer);
        }
#endif
    } else if (!p3a_pure_gpu) {
#ifdef STREAM_MOE_TEMP
        if (std::getenv("STREAM_MOE_TIER2_DEBUG")) {
            fprintf(stderr, "[fuse_tier2_skip] L%d: single_dev_target=%d n_devs=%zu has_cpu_round=%d\n",
                    layer, single_dev_target ? 1 : 0, dev_targets.size(), has_cpu_round ? 1 : 0);
        }
#endif
    }

    // Phase 2 hardware profiling: accumulate per-pool token-expert work and submit timestamps.
    double hw_cpu_tok_hits = 0.0;
    double hw_total_tok_hits = 0.0;
    for (uint32_t ri = 0; ri < n_rounds; ++ri) {
        const mix_round_t & r = rounds[ri];
        if (r.width == 0 || r.n_active == 0) continue;
        const double hits = static_cast<double>(r.width) * static_cast<double>(r.n_active);
        hw_total_tok_hits += hits;
        if (device_target_t * dt = find_dev_target(r.pool)) {
            dt->hw_tok_hits += hits;
        } else {
            hw_cpu_tok_hits += hits;
        }
    }
    static thread_local std::vector<uint8_t> tl_hw_exp_seen;
    tl_hw_exp_seen.assign(n_expert, 0u);
    uint32_t hw_cpu_n_exp = 0;
    for (size_t q = 0; q < static_cast<size_t>(n_k) * n_t; ++q) {
        const int32_t e = ids_compact[q];
        if (e < 0 || e >= static_cast<int32_t>(n_expert)) continue;
        if (tl_hw_exp_seen[static_cast<size_t>(e)]) continue;
        tl_hw_exp_seen[static_cast<size_t>(e)] = 1u;
        const int32_t ep = expert_pool[static_cast<size_t>(e)];
        if (ep > 0) {
            if (device_target_t * dt = find_dev_target(static_cast<uint32_t>(ep))) {
                dt->hw_n_exp++;
            }
        } else if (ep == 0) {
            hw_cpu_n_exp++;
        }
    }

    // Submit device graphs async (overlap with the CPU graph), run the CPU
    // graph on the calling thread, then converge: sync devices, read each acc_d
    // back via DMA, and fold every target's partial sum into moe_out.
    for (device_target_t & t : dev_targets) {
        if (!t.gf || t.gf->n_nodes == 0) continue;
        if (!(p3a_early_submitted && &t == p3a_dt)) {
        if (!t_gf_views_fixed) {
            fix_view_buffers(t.gf);
            seed_fusion_use_counts(t.gf);
        }
#ifdef STREAM_MOE_TEMP
        if (const char * dg = std::getenv("STREAM_MOE_TMP_DEVGRAPH_DUMP")) {
            static bool dumped = false;
            if (!dumped) {
                dumped = true;
                char fn[512]; std::snprintf(fn, sizeof(fn), "%s.txt", dg);
                if (FILE * f = std::fopen(fn, "w")) {
                    std::fprintf(f, "# device graph: pool=%u n_nodes=%d\n", t.pool, t.gf->n_nodes);
                    for (int i = 0; i < t.gf->n_nodes; ++i) {
                        const ggml_tensor * nd = t.gf->nodes[i];
                        std::fprintf(f, "%3d %-16s %-44s ne=[%lld,%lld,%lld,%lld] bytes=%zu\n", i,
                                ggml_op_name(nd->op), nd->name ? nd->name : "?",
                                (long long) nd->ne[0], (long long) nd->ne[1], (long long) nd->ne[2], (long long) nd->ne[3],
                                ggml_nbytes(nd));
                    }
                    std::fclose(f);
                }
            }
        }
#endif
        int submit_n = 1;
#ifdef STREAM_MOE_TEMP
        if (const char * sn = std::getenv("STREAM_MOE_TMP_SUBMIT_N")) {
            const int v = std::atoi(sn);
            if (v > 0) submit_n = v;
        }
#endif
        if (c.sched && t.be) {
            sched_register_pool_fast(*c.sched, t.pool, t.be);
        }
        flush_stage_host(&t);
        t.hw_submit_t0 = std::chrono::steady_clock::now();
        for (int si = 0; si < submit_n; ++si) {
            if (ggml_backend_graph_compute_async(t.be, t.gf) != GGML_STATUS_SUCCESS) {
                LOG_ERROR("stream_moe: device graph submit failed pool " << t.pool);
                if (t.be) ggml_backend_synchronize(t.be);
                return GGML_STATUS_FAILED;
            }
            if (t.pool == scratch_target_pool && !tl_extra_waves.empty()) {
                for (auto & ew : tl_extra_waves) {
                    if (!ew.gf || ew.gf->n_nodes == 0) continue;
                    fix_view_buffers(ew.gf);
                    seed_fusion_use_counts(ew.gf);
                    for (auto & op : ew.h2d_ops) {
                        const uint8_t * dma_src = op.src_ptr;
                        if (op.stage_dst != nullptr) {
                            if (si == 0) {
                                std::memcpy(op.stage_dst, op.src_ptr, op.nbytes);
                            }
                            dma_src = op.stage_dst;
                        }
                        ggml_backend_tensor_set_async(t.be, &op.dst_slice, dma_src, 0, op.nbytes);
                    }
                    if (ggml_backend_graph_compute_async(t.be, ew.gf) != GGML_STATUS_SUCCESS) {
                        LOG_ERROR("stream_moe: scratch wave graph submit failed pool " << t.pool);
                        if (t.be) ggml_backend_synchronize(t.be);
                        return GGML_STATUS_FAILED;
                    }
                }
            }
        }
        } // !p3a_early_submitted
        // Low-frequency isolated GPU timing probe (1/16 during cold calibration, 1/128 steady):
        // syncs this device once before CPU compute so hw_profile gets exact GPU compute_ns_per_tok_mb
        // even when GPU finishes faster than CPU (<0.1% wall-time overhead).
        if (c.sched && gf_cpu && gf_cpu->n_nodes > 0 && hw_total_tok_hits > 0.0 && !use_scratch_dma && !out_fused_tail) {
            if (t.hw_tok_hits > 0.0) {
                const uint32_t dev_n_exp = std::max<uint32_t>(1u, t.hw_n_exp);
                const double avg_tok = t.hw_tok_hits / static_cast<double>(dev_n_exp);
                const bool is_comp = (t.hw_tok_hits >= 16.0 && avg_tok > 4.0);
                if (c.sched->should_probe_device_compute(t.pool, is_comp)) {
                    ggml_backend_synchronize(t.be);
                    if (t.be == scratch_guard.be) scratch_guard.synced = true;
                    const double exact_ns = std::chrono::duration<double, std::nano>(
                        std::chrono::steady_clock::now() - t.hw_submit_t0).count();
                    c.sched->record_compute_sample(t.pool, exact_ns, dev_n_exp, t.hw_tok_hits, layer, false);
                    t.hw_probed = true;
                }
            }
        }
        // Overlap: submit async and let the CPU graph run concurrently on the
        // calling thread. Verified stable: per-layer acc and final output are
        // IDENTICAL to the serialized variant (WIP O). STREAM_MOE_TMP_NO_OVERLAP
        // serializes for debugging.
#ifdef STREAM_MOE_TEMP
        if (std::getenv("STREAM_MOE_TMP_NO_OVERLAP")) ggml_backend_synchronize(t.be);
#endif
    }
#ifdef STREAM_MOE_TEMP
    { _rt.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _ch_t0).count();
      _rt.n++; _ch_t0 = std::chrono::steady_clock::now(); }
#endif
#ifdef STREAM_MOE_TEMP
    static tmr_acc_t g_tsync{ "tail_sync" }, g_tread{ "tail_read" }, g_tfold{ "tail_fold" };
    auto _tt0 = std::chrono::steady_clock::now();
#endif
    // Flush deferred CPU-round device-source leaf D2H (pinned, cudaStreamPerThread)
    // and zero the grow-only CPU accumulator now that GPU Wave 0..N are already in flight.
    for (size_t di_d2h = 0; di_d2h < c.deferred_d2h_n; ++di_d2h) {
        const auto & d = c.deferred_d2h[di_d2h];
        if (d.src && d.dst && d.nbytes > 0) {
            tensor_read_host(d.src, d.dst, 0, d.nbytes);
        }
    }
    if (!direct_out && !single_dev_target) {
        if (sc.acc_d.size() < acc_sz) sc.acc_d.resize(acc_sz);
        std::memset(sc.acc_d.data(), 0, acc_bytes);
    }
    if (gf_cpu && gf_cpu->n_nodes > 0) {
#ifdef STREAM_MOE_TEMP
        static tmr_acc_t g_cpu_moe_dec{ "cpu_moe_dec" }, g_cpu_moe_pre{ "cpu_moe_pre" };
#endif
        const auto hw_cpu_t0 = std::chrono::steady_clock::now();
        if (ggml_backend_graph_compute(cpu, gf_cpu) != GGML_STATUS_SUCCESS) {
            LOG_ERROR("stream_moe: CPU chain graph compute failed L" << layer);
            return GGML_STATUS_FAILED;
        }
        for (const auto & cs : cpu_scatters) {
            const uint8_t * src_base = static_cast<const uint8_t *>(cs.per_token->data);
            if (!src_base) continue;
            const size_t src_nb1 = cs.per_token->nb[1];
            for (uint32_t i = 0; i < cs.n_active; ++i) {
                float * dst = sc.acc_d.data() + static_cast<size_t>(cs.t_sorted[i]) * c.d_out;
                const float * row = reinterpret_cast<const float *>(src_base + static_cast<size_t>(i) * src_nb1);
                for (int64_t j = 0; j < c.d_out; ++j) {
                    dst[j] += row[j];
                }
            }
        }
#ifdef STREAM_MOE_TEMP
        {
            tmr_acc_t & _cm = (n_t >= 1u && n_t <= 8u) ? g_cpu_moe_dec : g_cpu_moe_pre;
            _cm.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - hw_cpu_t0).count();
            _cm.n++;
        }
#endif
        if (c.sched && hw_cpu_tok_hits > 0.0 && hw_total_tok_hits > 0.0) {
            const double cpu_ns = std::chrono::duration<double, std::nano>(
                std::chrono::steady_clock::now() - hw_cpu_t0).count();
            const uint32_t cpu_n_exp = std::max<uint32_t>(1u, hw_cpu_n_exp);
            c.sched->record_compute_sample(0, cpu_ns, cpu_n_exp, hw_cpu_tok_hits, layer, false);
        }
    }
    if (cpu_result && !moe_out_host && moe_out) {
        tensor_write_host(moe_out, cpu_result->data, 0, (size_t)(c.d_out * c.n_t) * sizeof(float));
    }
    static thread_local std::vector<std::vector<float>> tl_dev_accs;
    static thread_local std::vector<const float *> tl_accs;
    tl_dev_accs.resize(dev_targets.size());
    tl_accs.clear();
    if (tl_accs.capacity() < 1u + dev_targets.size()) {
        tl_accs.reserve(1u + dev_targets.size());
    }
    auto & dev_accs = tl_dev_accs;
    auto & accs     = tl_accs;
    if (!direct_out) accs.push_back(sc.acc_d.data());
    bool gpu_folded = false;
    size_t di = 0;
    for (device_target_t & t : dev_targets) {
#ifdef STREAM_MOE_TEMP
        if (const char * sp = std::getenv("STREAM_MOE_TMP_SYNC_SPIN")) {
            const long spin_us = std::atol(sp);
            if (spin_us > 0) {
                const auto t_spin = std::chrono::steady_clock::now();
                while (std::chrono::duration_cast<std::chrono::microseconds>(
                           std::chrono::steady_clock::now() - t_spin).count() < spin_us) {}
            }
        }
        _tt0 = std::chrono::steady_clock::now();
#endif
        const bool moe_out_same_dev = t.moe_out_same_dev;
        const bool can_async_gpu_fold = (!direct_out && !single_dev_target && dev_targets.size() == 1 &&
            moe_out_same_dev && cmeta->moe_out_contiguous && t.acc_data && t.acc_data != moe_out->data);
        const auto hw_sync_t0 = std::chrono::steady_clock::now();
        if (!can_async_gpu_fold) {
#ifdef STREAM_MOE_TEMP
            static tmr_acc_t g_gpu_pure_sync_dec{ "gpu_pure_sync_dec" }, g_gpu_pure_sync_pre{ "gpu_pure_sync_pre" };
#endif
            const bool prefetched_next_ids =
                (out_fused_head_next && single_dt == &t)
                    ? prefetch_next_layer_ids_async(t.be, next_layer)
                    : false;
            ggml_backend_synchronize(t.be);
            if (prefetched_next_ids) mark_next_layer_ids_prefetch_synced();
#ifdef STREAM_MOE_TEMP
            {
                tmr_acc_t & _gs = (n_t >= 1u && n_t <= 8u) ? g_gpu_pure_sync_dec : g_gpu_pure_sync_pre;
                _gs.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - hw_sync_t0).count();
                _gs.n++;
            }
#endif
            if (t.be == scratch_guard.be) scratch_guard.synced = true;
            if (!use_scratch_dma && !out_fused_tail && c.sched && hw_total_tok_hits > 0.0 && !t.hw_probed && t.hw_tok_hits > 0.0) {
                const auto hw_sync_t1 = std::chrono::steady_clock::now();
                const double sync_wait_ns = std::chrono::duration<double, std::nano>(hw_sync_t1 - hw_sync_t0).count();
                const double dev_wall_ns  = std::chrono::duration<double, std::nano>(hw_sync_t1 - t.hw_submit_t0).count();
                const bool exact_sample   = (!gf_cpu || gf_cpu->n_nodes == 0) || (sync_wait_ns >= 200'000.0);
                const uint32_t dev_n_exp  = std::max<uint32_t>(1u, t.hw_n_exp);
                c.sched->record_compute_sample(t.pool, dev_wall_ns, dev_n_exp, t.hw_tok_hits, layer, !exact_sample);
            }
        }
#ifdef STREAM_MOE_TEMP
        { g_tsync.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _tt0).count(); g_tsync.n++; _tt0 = std::chrono::steady_clock::now(); }
#endif
        if (direct_out) {
            // single target: the device result IS the layer output
            if (t.result) {
                if (moe_out_same_dev) {
                    // ELIDED: computed directly into moe_out in-place on same device
                } else if (moe_out_host) {
                    // Direct CPU read from WC PCIe BAR (arena_map) is only faster than
                    // DMA readback for small decode buffers (<= 64 KB); large prefill
                    // buffers must use DMA tensor_get to avoid ~50 MB/s uncached WC reads.
                    if (t.arena_map && t.result->buffer == t.arena && acc_bytes <= 65536) {
                        const size_t off = static_cast<size_t>(
                            static_cast<const uint8_t *>(t.result->data) -
                            static_cast<const uint8_t *>(ggml_backend_buffer_get_base(t.arena)));
                        ggml_backend_tensor_set(moe_out, t.arena_map + off, 0, acc_bytes);
                    } else {
                        ggml_backend_tensor_get(t.result, moe_out->data, 0, acc_bytes);
                    }
                } else {
                    copy_tensor_d2d(t.result, moe_out);
                }
            }
        } else if (single_dev_target) {
            // Single device target with all rounds: t.acc_data holds the complete result.
            // Avoid roundtrip through host!
            if (t.acc_data) {
                if (moe_out_same_dev && cmeta->moe_out_contiguous) {
                    // ELIDED: accumulated directly into moe_out in-place on same device
                } else {
                    ggml_tensor acc_shell{};
                    acc_shell.type   = GGML_TYPE_F32;
                    acc_shell.ne[0]  = d_out;
                    acc_shell.ne[1]  = n_t;
                    acc_shell.ne[2]  = 1;
                    acc_shell.ne[3]  = 1;
                    acc_shell.nb[0]  = sizeof(float);
                    acc_shell.nb[1]  = static_cast<size_t>(d_out) * sizeof(float);
                    acc_shell.nb[2]  = acc_bytes;
                    acc_shell.nb[3]  = acc_bytes;
                    acc_shell.buffer = t.acc_buf;
                    acc_shell.data   = t.acc_data;
                    ggml_tensor * acc_ptr = t.acc ? t.acc : &acc_shell;
                    if (moe_out_host) {
                        if (t.bump_arena_map && t.acc_buf == t.bump_arena && acc_bytes <= 65536) {
                            ggml_backend_tensor_set(moe_out, t.bump_arena_map + t.acc_off, 0, acc_bytes);
                        } else {
                            ggml_backend_tensor_get(acc_ptr, moe_out->data, 0, acc_bytes);
                        }
                    } else {
                        copy_tensor_d2d(acc_ptr, moe_out);
                    }
                }
            }
        } else {
            if (dev_targets.size() == 1 && moe_out_same_dev && cmeta->moe_out_contiguous &&
                t.acc_data && t.acc_data != moe_out->data) {
                // Fast GPU-side fold: upload CPU acc directly into moe_out (1 H2D)
                // and run GPU add_inplace(moe_out, t.acc) [+ Tail(L) [+ Head(L+1)]].
                void * fold_pinned = (t.be && acc_bytes > 0)
                    ? g_pinned_fold_h2d.ensure(ggml_backend_get_device(t.be), acc_bytes)
                    : nullptr;
                const void * fold_src_ptr = sc.acc_d.data();
                if (fold_pinned) {
                    std::memcpy(fold_pinned, sc.acc_d.data(), acc_bytes);
                    fold_src_ptr = fold_pinned;
                }

                if (n_t >= 1u && n_t <= 8u) {
#ifdef STREAM_MOE_TEMP
                    static tmr_acc_t g_fold_prep_dec{ "gpu_fold_th_prep_dec" };
                    static tmr_acc_t g_fold_exec_dec{ "gpu_fold_th_exec_dec" };
                    auto _fp_t0 = std::chrono::steady_clock::now();
#endif
                    ggml_backend_dev_t fdev = ggml_backend_get_device(t.be);
                    const char * fdev_name_c = fdev ? ggml_backend_dev_name(fdev) : "";
                    const std::string fdev_name = fdev_name_c ? fdev_name_c : "";
                    p3a_tier2 = get_or_build_tier2_meta(
                        layer, next_layer, 1, t.be, fdev_name, true,
                        plan_tail, plan_head_next, 1, 4096);
                    const tier2_fusion_check_t & ftier2 = p3a_tier2->tier2;
                    const uint8_t fuse_mode = ftier2.can_fuse_tail
                        ? (ftier2.can_fuse_head ? 2u : 1u) : 0u;

                    const p3a_slot_id_t fslot_id{ route_b_active_chain_key(), layer, fuse_mode, static_cast<uint8_t>(n_t), 0u, 0u };
                    p3a_fold_key_t fkey{};
                    fkey.build_id   = route_b_build_id();
                    fkey.layer      = layer;
                    fkey.next_layer = (fuse_mode == 2u) ? next_layer : -1;
                    fkey.fuse_mode  = fuse_mode;
                    fkey.be         = t.be;
                    fkey.moe_buf    = moe_out->buffer;
                    fkey.moe_data   = moe_out->data;
                    fkey.acc_buf    = t.acc_buf;
                    fkey.acc_data   = t.acc_data;
                    fkey.d_out      = d_out;
                    fkey.n_t        = n_t;

                    p3a_fold_entry_t fentry;
                    if (!g_p3a_cache.find_fold(fslot_id, fkey, fentry)) {
                        const size_t gf_cap = std::max<size_t>(256u, 64u + ftier2.tail_need + ftier2.head_need);
                        const size_t pctx_bytes =
                            ggml_graph_overhead_custom(gf_cap, false) + 64u * ggml_tensor_overhead() + 4096u;
                        auto fold_mem = g_p3a_cache.prepare_fold_backing(fslot_id, pctx_bytes);
                        ggml_context * pctx = ggml_init({ fold_mem->size(), fold_mem->data(), true });
                        if (!pctx) {
                            LOG_ERROR("stream_moe: p3a fold ggml_init failed L" << layer);
                            return GGML_STATUS_ALLOC_FAILED;
                        }
                        ggml_cgraph * gf_fold = ggml_new_graph_custom(pctx, gf_cap, false);
                        if (!gf_fold) {
                            ggml_free(pctx);
                            LOG_ERROR("stream_moe: p3a fold new_graph failed L" << layer);
                            return GGML_STATUS_ALLOC_FAILED;
                        }
                        if (gf_fold->use_counts && gf_fold->visited_hash_set.size > 0) {
                            std::memset(gf_fold->use_counts, 0, gf_fold->visited_hash_set.size * sizeof(int32_t));
                        }
                        gf_fold->uid = next_p3a_graph_uid();

                        ggml_tensor * moe_leaf = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, d_out, n_t);
                        moe_leaf->nb[0]  = sizeof(float);
                        moe_leaf->nb[1]  = static_cast<size_t>(d_out) * sizeof(float);
                        moe_leaf->buffer = moe_out->buffer;
                        moe_leaf->data   = moe_out->data;

                        ggml_tensor * acc_leaf = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, d_out, n_t);
                        acc_leaf->nb[0]  = sizeof(float);
                        acc_leaf->nb[1]  = static_cast<size_t>(d_out) * sizeof(float);
                        acc_leaf->buffer = t.acc_buf;
                        acc_leaf->data   = t.acc_data;

                        ggml_tensor * fold_add = ggml_add_inplace(pctx, moe_leaf, acc_leaf);
                        ggml_build_forward_expand(gf_fold, fold_add);
                        if (fuse_mode >= 1u && plan_tail) {
                            if (fuse_mode == 2u) {
                                if (const moe_layer_exec_t * ex_head = moe_chain_layer_exec(next_layer)) {
                                    fix_layer_input_layouts(ex_head);
                                }
                            }
                            append_non_alias_nodes(gf_fold, plan_tail->tail, t.be);
                            if (fuse_mode == 2u && plan_head_next) {
                                append_non_alias_nodes(gf_fold, plan_head_next->head, t.be);
                            }
                        }
                        fix_view_buffers(gf_fold);
                        seed_fusion_use_counts(gf_fold);

                        fentry.key      = fkey;
                        fentry.pctx     = pctx;
                        fentry.gf       = gf_fold;
                        fentry.moe_leaf = moe_leaf;
                        fentry.acc_leaf = acc_leaf;
                        p3a_fold_entry_t to_store = fentry;
                        g_p3a_cache.store_fold(fslot_id, std::move(to_store));
                    }
                    if (ftier2.can_fuse_tail && p3a_tier2) {
                        if (ftier2.can_fuse_head) {
                            if (const moe_layer_exec_t * ex_head = moe_chain_layer_exec(next_layer)) {
                                fix_layer_input_layouts(ex_head);
                            }
                        }
                        dispatch_tier2_relays_from_list(p3a_tier2->incoming_relays, executed_relays, cpu, fdev_name);
                        single_dt           = &t;
                        single_dev_name     = fdev_name;
                        out_fused_tail      = true;
                        out_fused_head_next = ftier2.can_fuse_head;
                    }
#ifdef STREAM_MOE_TEMP
                    g_fold_prep_dec.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _fp_t0).count();
                    g_fold_prep_dec.n++;
                    auto _fe_t0 = std::chrono::steady_clock::now();
#endif

                    ggml_backend_tensor_set_async(t.be, fentry.moe_leaf, fold_src_ptr, 0, acc_bytes);
                    const ggml_status fst = ggml_backend_graph_compute_async(t.be, fentry.gf);
                    if (fst != GGML_STATUS_SUCCESS) {
                        LOG_ERROR("stream_moe: gpu mixed fold failed L" << layer);
                        ggml_backend_synchronize(t.be);
                        return fst;
                    }
                    const bool prefetched_next_ids =
                        (out_fused_head_next && single_dt == &t)
                            ? prefetch_next_layer_ids_async(t.be, next_layer)
                            : false;
                    ggml_backend_synchronize(t.be);
                    if (prefetched_next_ids) mark_next_layer_ids_prefetch_synced();
#ifdef STREAM_MOE_TEMP
                    g_fold_exec_dec.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _fe_t0).count();
                    g_fold_exec_dec.n++;
#endif
                    if (t.be == scratch_guard.be) scratch_guard.synced = true;
                    gpu_folded = true;
                } else {
                    ggml_tensor * moe_leaf = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, n_t);
                    moe_leaf->nb[0]  = sizeof(float);
                    moe_leaf->nb[1]  = static_cast<size_t>(d_out) * sizeof(float);
                    moe_leaf->buffer = moe_out->buffer;
                    moe_leaf->data   = moe_out->data;
                    ggml_backend_tensor_set_async(t.be, moe_leaf, fold_src_ptr, 0, acc_bytes);

                    ggml_tensor * acc_leaf = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, n_t);
                    acc_leaf->nb[0]  = sizeof(float);
                    acc_leaf->nb[1]  = static_cast<size_t>(d_out) * sizeof(float);
                    acc_leaf->buffer = t.acc_buf;
                    acc_leaf->data   = t.acc_data;

                    ggml_tensor * fold_add = ggml_add_inplace(ctx, moe_leaf, acc_leaf);
                    ggml_cgraph * gf_fold  = ggml_new_graph_custom(ctx, 16, false);
                    ggml_build_forward_expand(gf_fold, fold_add);
                    fix_view_buffers(gf_fold);
                    seed_fusion_use_counts(gf_fold);
                    const ggml_status fst = ggml_backend_graph_compute_async(t.be, gf_fold);
                    if (fst != GGML_STATUS_SUCCESS) {
                        LOG_ERROR("stream_moe: gpu mixed fold failed L" << layer);
                        return fst;
                    }
                    ggml_backend_synchronize(t.be);
                    if (t.be == scratch_guard.be) scratch_guard.synced = true;
                    gpu_folded = true;
                }
            } else {
                dev_accs[di].assign(acc_sz, 0.0f);
                if (t.bump_arena_map && t.acc_buf == t.bump_arena && acc_bytes <= 65536) {
                    std::memcpy(dev_accs[di].data(), t.bump_arena_map + t.acc_off, acc_bytes);
                } else if (t.acc_data) {
                    ggml_tensor acc_shell{};
                    acc_shell.type   = GGML_TYPE_F32;
                    acc_shell.ne[0]  = d_out;
                    acc_shell.ne[1]  = n_t;
                    acc_shell.ne[2]  = 1;
                    acc_shell.ne[3]  = 1;
                    acc_shell.nb[0]  = sizeof(float);
                    acc_shell.nb[1]  = static_cast<size_t>(d_out) * sizeof(float);
                    acc_shell.nb[2]  = acc_bytes;
                    acc_shell.nb[3]  = acc_bytes;
                    acc_shell.buffer = t.acc_buf;
                    acc_shell.data   = t.acc_data;
                    ggml_backend_tensor_get(t.acc ? t.acc : &acc_shell, dev_accs[di].data(), 0, acc_bytes);
                }
                accs.push_back(dev_accs[di].data());
            }
        }
#ifdef STREAM_MOE_TEMP
        { g_tread.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _tt0).count(); g_tread.n++; _tt0 = std::chrono::steady_clock::now(); }
#endif
        ++di;
    }
#ifdef STREAM_MOE_TEMP
    if (const char * ad = direct_out ? nullptr : std::getenv("STREAM_MOE_TMP_ACC_DUMP")) {
        char fn[512];
        snprintf(fn, sizeof(fn), "%s/acc_L%d_cpu.bin", ad, layer);
        if (FILE * f = fopen(fn, "wb")) { fwrite(sc.acc_d.data(), sizeof(float), acc_sz, f); fclose(f); }
        size_t q = 0;
        for (const auto & t : dev_targets) {
            snprintf(fn, sizeof(fn), "%s/acc_L%d_p%u.bin", ad, layer, t.pool);
            if (FILE * f = fopen(fn, "wb")) { fwrite(dev_accs[q].data(), sizeof(float), acc_sz, f); fclose(f); }
            ++q;
        }
    }
#endif
#ifdef STREAM_MOE_TEMP
    if (!direct_out && std::getenv("STREAM_MOE_TMP_DEVDBG")) {
        auto nrm = [](const std::vector<float> & v) {
            double s = 0; for (float x : v) s += (double) x * x; return std::sqrt(s);
        };
        fprintf(stderr, "[devdbg] L%d d_out=%lld n_t=%u cpu_nodes=%d devs=%zu cpu_acc=%.5g\n",
                layer, (long long) d_out, n_t, gf_cpu ? gf_cpu->n_nodes : 0, dev_targets.size(), nrm(sc.acc_d));
        for (const auto & t : dev_targets) {
            double sa = 0;
            if (t.arena_map) {
                const float * am = (const float *) t.arena_map;
                for (int i = 0; i < 262144; ++i) sa += (double) am[i] * am[i];
            }
            int n_acc = 0;
            if (t.gf) {
                for (int i = 0; i < t.gf->n_nodes; ++i) {
                    if (t.gf->nodes[i]->op == GGML_OP_ACC) ++n_acc;
                }
            }
            fprintf(stderr, "[devdbg]   pool%u gf_nodes=%d acc_nodes=%d arena[0..1MB]=%.5g\n",
                    t.pool, t.gf ? t.gf->n_nodes : -1, n_acc, std::sqrt(sa));
            if (layer == 0 && t.gf) {
                for (int i = t.gf->n_nodes - 4; i < t.gf->n_nodes; ++i) {
                    if (i < 0) continue;
                    ggml_tensor * n = t.gf->nodes[i];
                    fprintf(stderr, "[devdbg]     node[%d] op=%s ne=[%lld,%lld] buf=%p data=%p\n",
                            i, ggml_op_name(n->op), (long long) n->ne[0], (long long) n->ne[1],
                            (void *) n->buffer, n->data);
                }
            }
        }
        for (size_t q = 0; q < dev_accs.size(); ++q) {
            fprintf(stderr, "[devdbg]   dev%zu acc=%.5g\n", q, nrm(dev_accs[q]));
        }
    }
#endif
#ifdef STREAM_MOE_TEMP
    _tt0 = std::chrono::steady_clock::now();
#endif
    if (!direct_out && !single_dev_target && !gpu_folded) {
        if (!layer_fold(ex, d_out, n_t, accs)) return GGML_STATUS_FAILED;
    }
#ifdef STREAM_MOE_TEMP
    { g_tfold.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _tt0).count(); g_tfold.n++; }
#endif
#ifdef STREAM_MOE_TEMP
    // Numeric gate dump: moe_out per layer (same tmp_dump_node harness as the
    // single-bucket path) so an offline diff gates acc_d results.
    if (std::getenv("STREAM_MOE_TMP_DUMP")) {
        size_t seq = 0;
        for (const auto * cn : ex->compute) {
            const ggml_tensor * m = cn;
            if (m && m->name && strstr(m->name, "ffn_moe_out") != nullptr) {
                tmp_dump_node(sched, *c.topo, pins, layer, seq, const_cast<ggml_tensor*>(cn));
            }
            ++seq;
        }
    }
#endif
#ifdef STREAM_MOE_TEMP
    { _tt.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _ch_t0).count(); _tt.n++; }
#endif
    // Dispatch outgoing boundary copies for the fused segment (tail + optional head).
    if (out_fused_tail && single_dt) {
        if (p3a_tier2) {
            dispatch_tier2_relays_from_list(p3a_tier2->outgoing_relays, executed_relays, cpu, "");
        } else {
            std::unordered_set<const ggml_tensor*> tail_nodes;
            for (const auto * nd : plan_tail->tail) {
                if (nd) tail_nodes.insert(nd);
            }
            relay_scope_t rs;
            rs.layer = layer;
            rs.layer_head = out_fused_head_next ? next_layer : -1;
            rs.seg_has_tail = true;
            rs.seg_has_head = out_fused_head_next;
            rs.incoming = false;
            rs.dev = single_dev_name;
            rs.tail_nodes = &tail_nodes;
            rs.stage = "tail";
            std::vector<const route_b_relay_t *> outgoing = select_relays(rs, executed_relays);
            dispatch_relay_batch(outgoing, cpu);
        }
#ifdef STREAM_MOE_TEMP
        if (plan_tail) {
            dump_node_hash(layer, "tail", plan_tail->tail);
            dump_all_layer_nodes_debug(layer);
        }
        if (out_fused_head_next && plan_head_next) {
            dump_node_hash(next_layer, "head", plan_head_next->head);
            dump_all_layer_nodes_debug(next_layer);
            trace_stage(next_layer, "head");
        }
#endif
    }

#ifdef STREAM_MOE_TEMP
    trace_stage(layer, "closure");
#endif
    return GGML_STATUS_SUCCESS;
}


static void fix_layer_input_layouts(const moe_layer_exec_t * ex) {
    if (!ex) return;
    for (const auto * lt : ex->input_layouts) {
        if (!lt || !lt->src[0] || !lt->src[0]->data) continue;
        ggml_tensor * mut = const_cast<ggml_tensor*>(lt);
        const ggml_tensor * src = lt->src[0];
        mut->data = lt->op == GGML_OP_VIEW
                    ? static_cast<char*>(src->data) + lt->view_offs
                    : src->data;
        if (src->buffer) mut->buffer = src->buffer;
    }
}

#ifdef STREAM_MOE_TEMP
// ==== per-ubatch per-layer trace (c1c2 nondeterminism hunt, 2026-10-28) ====
// Env:
//   STREAM_MOE_TMP_TRACE_DIR=<dir>     enable; appends <dir>/trace.log
//   STREAM_MOE_TMP_TRACE_LAYERS=all|0,3  layer filter (bitmask, layers < 32)
//   STREAM_MOE_TMP_TRACE_UB_MAX=<n>     stop after n ubatches (0 = no limit)
//   STREAM_MOE_TMP_TRACE_UB_RANGES=a-b,c-d  only trace ubatches in these ranges
//   STREAM_MOE_TMP_TRACE_BIN=1          write full node bytes under <dir>/ubNNNN/
//   STREAM_MOE_TMP_TRACE_PREFILL=1      trace n_t>1 ubatches too (default: decode only)
// One line per node: ub, nt, layer, index, src, name, op, FNV hash, first value.
// Routing: one "ids" line per layer (MUL_MAT_ID src[2], the top-k expert ids).
// Logits: one "argmax" line for result_output (the greedy token).
static int      g_trace_ub = 0;
static int64_t  g_trace_nt = 0;
static bool     g_trace_init = false;
static bool     g_trace_on = false;
static bool     g_trace_done = false;
static uint32_t g_trace_mask = 0xFFFFFFFFu;
static int      g_trace_ub_max = 0;
static bool     g_trace_bin = false;
static bool     g_trace_prefill = false;
static std::vector<std::pair<int,int>> g_trace_ranges;
static FILE *   g_trace_fp = nullptr;
static std::string g_trace_dir;

static uint64_t trace_hash(const void * p, size_t n) {
    const unsigned char * b = (const unsigned char *) p;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

static void trace_init() {
    if (g_trace_init) return;
    g_trace_init = true;
    const char * dir = std::getenv("STREAM_MOE_TMP_TRACE_DIR");
    if (!dir || !*dir) return;
    g_trace_dir = dir;
    std::error_code ec;
    std::filesystem::create_directories(g_trace_dir, ec);
    const std::string log = g_trace_dir + "/trace.log";
    g_trace_fp = std::fopen(log.c_str(), "ab");
    if (!g_trace_fp) return;
    g_trace_on = true;
    if (const char * s = std::getenv("STREAM_MOE_TMP_TRACE_UB_MAX")) g_trace_ub_max = std::atoi(s);
    if (const char * s = std::getenv("STREAM_MOE_TMP_TRACE_BIN")) g_trace_bin = std::atoi(s) != 0;
    if (const char * s = std::getenv("STREAM_MOE_TMP_TRACE_PREFILL")) g_trace_prefill = std::atoi(s) != 0;
    if (const char * s = std::getenv("STREAM_MOE_TMP_TRACE_UB_RANGES")) {
        const char * p = s;
        while (*p) {
            char * end = nullptr;
            const long a = std::strtol(p, &end, 10);
            if (end == p) break;
            p = end;
            long b = a;
            if (*p == '-') { b = std::strtol(p + 1, &end, 10); if (end == p + 1) break; p = end; }
            if (a >= 0 && b >= a) g_trace_ranges.emplace_back((int) a, (int) b);
            if (*p == ',') ++p;
        }
    }
    if (const char * s = std::getenv("STREAM_MOE_TMP_TRACE_LAYERS")) {
        if (std::strcmp(s, "all") != 0) {
            g_trace_mask = 0;
            const char * p = s;
            while (*p) {
                char * end = nullptr;
                const long v = std::strtol(p, &end, 10);
                if (end == p) break;
                if (v >= 0 && v < 32) g_trace_mask |= (1u << (unsigned) v);
                p = end;
                if (*p == ',') ++p;
            }
            if (g_trace_mask == 0) g_trace_mask = 0xFFFFFFFFu;
        }
    }
    std::fprintf(g_trace_fp, "# trace start %s\n", g_trace_dir.c_str());
    std::fflush(g_trace_fp);
}

static void trace_begin_ubatch(int64_t nt) {
    trace_init();
    if (!g_trace_on || g_trace_done) return;
    ++g_trace_ub;
    g_trace_nt = nt;
    if (g_trace_ub_max > 0 && g_trace_ub > g_trace_ub_max) g_trace_done = true;
}

#ifdef STREAM_MOE_TEMP
static void dbg_leaf6(const char * where, int32_t layer) {
    if (!std::getenv("STREAM_MOE_TIER2_DEBUG")) return;
    if (layer < 0 || layer >= 32) return;
    const ggml_tensor * seen = nullptr;
    for (const auto & r : route_b_relays()) {
        if (r.layer != layer || !r.src || !r.src->name) continue;
        if (std::strcmp(r.src->name, "leaf_6") != 0) continue;
        if (r.src == seen || !r.src->data) continue;
        seen = r.src;
        int32_t v0 = -1, v1 = -1;
        tensor_read_host(r.src, &v0, 0, 4);
        if (ggml_nbytes(r.src) >= 8) tensor_read_host(r.src, &v1, 4, 4);
        fprintf(stderr, "[leafdbg] %-26s L%d ptr=%p data=%p v=%d,%d nb=%zu\n",
                where, layer, (const void *) r.src, r.src->data, v0, v1, ggml_nbytes(r.src));
    }
}
#endif

static void trace_layer(int32_t layer) {
    if (std::getenv("STREAM_MOE_TMP_STAGE_TRACE")) return;   // stage mode: no full-layer scan
    trace_init();
    if (!g_trace_on || g_trace_done) return;
    if (layer < 0 || layer >= 32 || !(g_trace_mask & (1u << (unsigned) layer))) return;
    if (g_trace_nt != 1 && !g_trace_prefill) return;
    if (!g_trace_ranges.empty()) {
        bool in = false;
        for (const auto & r : g_trace_ranges) if (g_trace_ub >= r.first && g_trace_ub <= r.second) { in = true; break; }
        if (!in) return;
    }
    const std::vector<ggml_tensor*> * all = moe_chain_layer_nodes_all(layer);
    if (!all || all->empty()) return;

    std::unordered_map<const ggml_tensor*, char> nodeset;
    nodeset.reserve(all->size() * 2);
    for (auto * t : *all) if (t) nodeset[t] = 1;

    std::string ubdir;
    if (g_trace_bin) {
        char b[64];
        std::snprintf(b, sizeof(b), "/ub%04d", g_trace_ub);
        ubdir = g_trace_dir + b;
        std::error_code ec;
        std::filesystem::create_directories(ubdir, ec);
    }

    auto dump_one = [&](const ggml_tensor * t, size_t idx, int src) {
        if (!t || !t->data) return;
        const size_t nb = ggml_nbytes(t);
        if (nb == 0) return;
        std::vector<uint8_t> host(nb);
        tensor_read_host(t, host.data(), 0, nb);
        const uint64_t h = trace_hash(host.data(), nb);
        double v0 = 0.0;
        if (t->type == GGML_TYPE_F32 && nb >= 4) v0 = *(const float *) host.data();
        else if (t->type == GGML_TYPE_I32 && nb >= 4) v0 = (double) *(const int32_t *) host.data();
        std::fprintf(g_trace_fp, "ub=%d nt=%lld L=%d n=%zu src=%d %-28s %-12s h=%016llx v0=%.6g nb=%zu\n",
                     g_trace_ub, (long long) g_trace_nt, layer, idx, src,
                     t->name ? t->name : "?", ggml_op_name(t->op),
                     (unsigned long long) h, v0, nb);
        if (g_trace_bin && src < 0) {
            std::string nm = t->name ? t->name : "anon";
            for (char & c : nm) if (c == '/' || c == '\\' || c == ':' || c == ' ' || c == '*') c = '_';
            char stem[640];
            std::snprintf(stem, sizeof(stem), "%s/L%02d_%03zu_%s", ubdir.c_str(), layer, idx, nm.c_str());
            if (FILE * f = std::fopen((std::string(stem) + ".bin").c_str(), "wb")) {
                std::fwrite(host.data(), 1, nb, f);
                std::fclose(f);
            }
            if (FILE * f = std::fopen((std::string(stem) + ".meta").c_str(), "w")) {
                std::fprintf(f, "ub=%d nt=%lld layer=%d index=%zu name=%s op=%s type=%d ne0=%lld ne1=%lld nb=%zu\n",
                             g_trace_ub, (long long) g_trace_nt, layer, idx,
                             t->name ? t->name : "?", ggml_op_name(t->op), (int) t->type,
                             (long long) t->ne[0], (long long) t->ne[1], nb);
                std::fclose(f);
            }
        }
    };

    bool ids_done = false;
    for (size_t ni = 0; ni < all->size(); ++ni) {
        ggml_tensor * nd = (*all)[ni];
        if (!nd || is_alias_op(nd) || !nd->data) continue;
        dump_one(nd, ni, -1);
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = nd->src[s];
            if (!src || !src->data || nodeset.count(src)) continue;
            if (src->op == GGML_OP_NONE) continue;   // weights / token inputs: constant, huge
            dump_one(src, ni, s);
        }
        // Routing: one line per layer (gate/up/down share the same ids tensor).
        if (!ids_done && nd->op == GGML_OP_MUL_MAT_ID && nd->src[2] && nd->src[2]->data) {
            const ggml_tensor * ids = nd->src[2];
            const int64_t k = ids->ne[0];
            if (k > 0 && k <= 64 && ggml_nbytes(ids) >= (size_t) k * 4) {
                std::vector<int32_t> v((size_t) k);
                tensor_read_host(ids, v.data(), 0, (size_t) k * 4);
                std::fprintf(g_trace_fp, "ub=%d nt=%lld L=%d ids n=%zu", g_trace_ub, (long long) g_trace_nt, layer, ni);
                for (int64_t j = 0; j < k; ++j) std::fprintf(g_trace_fp, " %d", v[(size_t) j]);
                std::fputc('\n', g_trace_fp);
                ids_done = true;
            }
        }
        // Greedy token: argmax of the output logits (decode only).
        if (g_trace_nt == 1 && nd->name && std::strstr(nd->name, "result_output") &&
            nd->type == GGML_TYPE_F32 && nd->data && nd->ne[0] > 0 && nd->ne[1] == 1) {
            const size_t n = (size_t) nd->ne[0];
            std::vector<float> v(n);
            tensor_read_host(nd, v.data(), 0, n * sizeof(float));
            size_t best = 0;
            float bv = v[0];
            for (size_t j = 1; j < n; ++j) if (v[j] > bv) { bv = v[j]; best = j; }
            std::fprintf(g_trace_fp, "ub=%d nt=1 L=%d argmax id=%zu v=%.6g\n",
                         g_trace_ub, layer, best, (double) bv);
        }
    }
    std::fflush(g_trace_fp);
}
// ==== end per-ubatch per-layer trace ====

// Stage trace: read only the tensors that are valid immediately after a stage,
// so later scratch reuse cannot masquerade as a divergence.
//   head(L):    ffn_inp-L, ffn_norm-L, ids, and the head input l_out-(L-1)
//   closure(L): ffn_moe_out-L
//   tail(L):    l_out-L
// Enabled by STREAM_MOE_TMP_STAGE_TRACE=1 (with TRACE_DIR + TRACE_LAYERS).
// One-shot plan dump for the target layer: which nodes are head/tail/closure,
// their device, and the relays whose consumer layer is this layer.
static void trace_plan_dump(int32_t layer) {
    static int last_build = -1;
    const int build = route_b_build_id();
    if (build == last_build) return;
    last_build = build;
    const moe_layer_plan_t * lp = moe_chain_layer_plan(layer);
    const moe_layer_exec_t * ex = moe_chain_layer_exec(layer);
    auto dev = [](const ggml_tensor * t) -> std::string {
        const char * d = t ? route_b_node_device(t) : nullptr;
        return d ? std::string(d) : std::string("");
    };
    std::fprintf(g_trace_fp, "# plan build=%d nt=%lld L%d\n", build, (long long) g_trace_nt, layer);
    if (lp) {
        for (const auto * nd : lp->head) std::fprintf(g_trace_fp, "# H %-28s dev=%s\n", nd && nd->name ? nd->name : "?", dev(nd).c_str());
        for (const auto * nd : lp->tail) std::fprintf(g_trace_fp, "# T %-28s dev=%s\n", nd && nd->name ? nd->name : "?", dev(nd).c_str());
    }
    if (ex) for (const auto * nd : ex->compute) std::fprintf(g_trace_fp, "# C %-28s dev=%s\n", nd && nd->name ? nd->name : "?", dev(nd).c_str());
    const char * keys[] = { "l_out-14", "ffn_moe_out-14", "ffn_inp-14", "ffn_norm-14" };
    for (const char * nm : keys) {
        const ggml_tensor * t = nullptr;
        if (const auto * all = moe_chain_layer_nodes_all(layer))
            for (const auto * x : *all) if (x && x->name && std::strcmp(x->name, nm) == 0) { t = x; break; }
        std::fprintf(g_trace_fp, "# K %-20s dev=%s data=%p\n", nm, dev(t).c_str(), t ? t->data : nullptr);
    }
    for (const auto & r : route_b_relays()) {
        if (r.layer != layer && r.layer != layer + 1) continue;
        std::fprintf(g_trace_fp, "# R layer=%d stage=%d src=%s(%s) dst=%s(%s) dst_data=%p\n", r.layer, r.stage,
                     r.src && r.src->name ? r.src->name : "?", dev(r.src).c_str(),
                     r.dst && r.dst->name ? r.dst->name : "?", dev(r.dst).c_str(),
                     r.dst ? r.dst->data : nullptr);
    }
    std::fflush(g_trace_fp);
    // Decode build: who shares the L14 tail shell's address range?
    if (g_trace_nt == 1) {
        const ggml_tensor * shell_t = nullptr;
        for (const auto & r : route_b_relays()) {
            if (r.layer == layer && r.stage == ROUTE_B_XFER_TAIL && r.dst) { shell_t = r.dst; break; }
        }
        if (shell_t && shell_t->data) {
            const char * sp = (const char *) shell_t->data;
            const size_t sn = ggml_nbytes(shell_t);
            std::fprintf(g_trace_fp, "# SHELL L%d %s data=%p nb=%zu\n", layer,
                         shell_t->name ? shell_t->name : "?", (void *) sp, sn);
            for (const auto & r : route_b_relays()) {
                if (!r.dst || !r.dst->data) continue;
                const char * dp = (const char *) r.dst->data;
                const size_t dn = ggml_nbytes(r.dst);
                if (dp <= sp && sp < dp + dn) {
                    std::fprintf(g_trace_fp, "# OVERLAP relay layer=%d stage=%d dst=%s data=%p nb=%zu src=%s\n",
                                 r.layer, r.stage, r.dst->name ? r.dst->name : "?", (void *) dp, dn,
                                 r.src && r.src->name ? r.src->name : "?");
                }
            }
            for (int L = 0; L < 32; ++L) {
                const auto * all = moe_chain_layer_nodes_all(L);
                if (!all) continue;
                for (const auto * t : *all) {
                    if (!t || !t->data) continue;
                    const char * tp = (const char *) t->data;
                    const size_t tn = ggml_nbytes(t);
                    if (tp <= sp && sp < tp + tn) {
                        std::fprintf(g_trace_fp, "# OVERLAP node L=%d %s op=%s data=%p nb=%zu\n", L,
                                     t->name ? t->name : "?", ggml_op_name(t->op), (void *) tp, tn);
                    }
                }
            }
            std::fflush(g_trace_fp);
        }
    }
}

static void trace_stage(int32_t layer, const char * stage) {
    trace_init();
    if (!g_trace_on || g_trace_done) return;
    if (layer < 0 || layer >= 32 || !(g_trace_mask & (1u << (unsigned) layer))) return;
    trace_plan_dump(layer);
    if (g_trace_nt != 1) return;
    const std::vector<ggml_tensor*> * all = moe_chain_layer_nodes_all(layer);
    if (!all) return;
    auto find = [&](const std::string & nm) -> const ggml_tensor * {
        for (const auto * t : *all) if (t && t->name && nm == t->name) return t;
        return nullptr;
    };
    auto dump = [&](const char * which, const ggml_tensor * t) {
        if (!t || !t->data) return;
        const size_t nb = ggml_nbytes(t);
        if (nb == 0) return;
        std::vector<uint8_t> host(nb);
        tensor_read_host(t, host.data(), 0, nb);
        const uint64_t h = trace_hash(host.data(), nb);
        double v0 = 0.0;
        if (t->type == GGML_TYPE_F32 && nb >= 4) v0 = *(const float *) host.data();
        else if (t->type == GGML_TYPE_I32 && nb >= 4) v0 = (double) *(const int32_t *) host.data();
        std::fprintf(g_trace_fp, "stage=%s ub=%d nt=%lld L=%d %s %-24s h=%016llx v0=%.6g nb=%zu\n",
                     stage, g_trace_ub, (long long) g_trace_nt, layer, which,
                     t->name ? t->name : "?", (unsigned long long) h, v0, nb);
        if (g_trace_bin) {
            bool in_range = g_trace_ranges.empty();
            for (const auto & rr : g_trace_ranges)
                if (g_trace_ub >= rr.first && g_trace_ub <= rr.second) { in_range = true; break; }
            if (in_range) {
            char nbuf[32];
            std::snprintf(nbuf, sizeof(nbuf), "ub%04d", g_trace_ub);
            const std::string bdir = g_trace_dir + "/" + nbuf;
            std::error_code ec;
            std::filesystem::create_directories(bdir, ec);
            const std::string bn = bdir + "/L" + std::to_string(layer) + "_" + stage + "_" + which + "_" + (t->name ? t->name : "?") + ".bin";
            if (FILE * bf = std::fopen(bn.c_str(), "wb")) {
                std::fwrite(host.data(), 1, nb, bf);
                std::fclose(bf);
            }
            }
        }
    };
    const std::string L = std::to_string(layer);
    if (std::strcmp(stage, "head") == 0) {
        if (layer > 0) dump("in", find("l_out-" + std::to_string(layer - 1)));
        dump("attn", find("ffn_inp-" + L));
        dump("cur", find("ffn_norm-" + L));
        for (const auto * nd : *all) {
            if (!nd || nd->op != GGML_OP_MUL_MAT_ID || !nd->src[2] || !nd->src[2]->data) continue;
            const ggml_tensor * ids = nd->src[2];
            const int64_t k = ids->ne[0];
            if (k <= 0 || k > 64 || ggml_nbytes(ids) < (size_t) k * 4) break;
            std::vector<int32_t> v((size_t) k);
            tensor_read_host(ids, v.data(), 0, (size_t) k * 4);
            std::fprintf(g_trace_fp, "stage=head ub=%d nt=%lld L=%d ids", g_trace_ub, (long long) g_trace_nt, layer);
            for (int64_t j = 0; j < k; ++j) std::fprintf(g_trace_fp, " %d", v[(size_t) j]);
            std::fputc('\n', g_trace_fp);
            break;
        }
    } else if (std::strcmp(stage, "closure") == 0) {
        dump("moe", find("ffn_moe_out-" + L));
    } else if (std::strcmp(stage, "tail") == 0) {
        dump("out", find("l_out-" + L));
        // The tail graph reads moe_out through the H2D xfer shell; compare the
        // shell's bytes with the host moe_out captured at the closure stage.
        for (const auto & r : route_b_relays()) {
            if (r.layer != layer || r.stage != ROUTE_B_XFER_TAIL || !r.dst) continue;
            const ggml_tensor * t = r.dst;
            if (!t->data) break;
            const size_t nb = ggml_nbytes(t);
            std::vector<uint8_t> host(nb);
            tensor_read_host(t, host.data(), 0, nb);
            double v0 = 0.0;
            if (t->type == GGML_TYPE_F32 && nb >= 4) v0 = *(const float *) host.data();
            std::fprintf(g_trace_fp, "stage=%s ub=%d nt=%lld L=%d relay dst_data=%p h=%016llx v0=%.6g nb=%zu\n",
                         stage, g_trace_ub, (long long) g_trace_nt, layer, t->data,
                         (unsigned long long) trace_hash(host.data(), nb), v0, nb);
            break;
        }
    }
    std::fflush(g_trace_fp);
}

static void dump_all_layer_nodes_debug(int32_t layer) {
    trace_layer(layer);
    if (std::getenv("STREAM_MOE_TMP_DENSE_DEBUG") && layer >= 0) {
        const std::vector<ggml_tensor*> * all = moe_chain_layer_nodes_all(layer);
        if (all) {
            std::unordered_map<const ggml_tensor*, char> nodeset;
            for (auto * t : *all) if (t) nodeset[t] = 1;
            auto dump_one = [&](const ggml_tensor * t, const char * tag) {
                if (!t || !t->data) return;
                const size_t nb = ggml_nbytes(t);
                std::vector<uint8_t> host(nb);
                tensor_read_host(t, host.data(), 0, nb);
                char nm[160];
                std::snprintf(nm, sizeof(nm), "L%d_%s_%s", layer, tag, t->name ? t->name : "?");
                route_b_dump_node_bin(layer, nm, ggml_op_name(t->op), (int) t->type,
                                      t->ne[0], t->ne[1], host.data(), nb);
                uint64_t h = 1469598103934665603ull;
                for (size_t bi = 0; bi < nb; ++bi) { h ^= host[bi]; h *= 1099511628211ull; }
                double v0 = 0.0;
                if (t->type == GGML_TYPE_F32) v0 = *(const float *) host.data();
                else if (t->type == GGML_TYPE_I32) v0 = (double) *(const int32_t *) host.data();
                fprintf(stderr, "[node] L%d %-40s %-12s %016llx v0=%.6g\n", layer,
                        nm, ggml_op_name(t->op), (unsigned long long) h, v0);
            };
            for (size_t ni = 0; ni < all->size(); ++ni) {
                auto * nd = (*all)[ni];
                if (!nd || is_alias_op(nd) || !nd->data) continue;
                char tag[32]; std::snprintf(tag, sizeof(tag), "%03zu", ni);
                dump_one(nd, tag);
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    const ggml_tensor * src = nd->src[s];
                    if (!src || !src->data || nodeset.count(src)) continue;
                    char stag[40]; std::snprintf(stag, sizeof(stag), "%03zu_src%d", ni, s);
                    dump_one(src, stag);
                }
            }
        }
    }
}
#endif

// Execute the dense head of a layer (attention, pre/post norms, router).
static enum ggml_status exec_dense_head(int32_t layer, ggml_context * ctx,
                                        ggml_backend_t cpu,
                                        std::unordered_set<const route_b_relay_t *> & executed_relays) {
#ifdef STREAM_MOE_TEMP
    static tmr_acc_t g_head_dec{ "head_dec" }, g_head_pre{ "head_pre" };
    tmr_scope_guard_t _hguard{ (g_ubatch_nt >= 1 && g_ubatch_nt <= 8) ? g_head_dec : g_head_pre };
#endif
    const moe_layer_exec_t * ex = moe_chain_layer_exec(layer);
#ifdef STREAM_MOE_TEMP
    if (layer == 0 && std::getenv("STREAM_MOE_TMP_BIN_DIR")) route_b_begin_ubatch();
    static int g_ubatch = 0;
    if (std::getenv("STREAM_MOE_TMP_DENSE_DEBUG") && layer == 0) {
        if (++g_ubatch > 3) { std::fflush(stderr); std::exit(0); }
    }
#endif

    if (ex) fix_layer_input_layouts(ex);

    static const std::vector<ggml_tensor*> k_empty_head;
    const moe_layer_plan_t * plan = moe_chain_layer_plan(layer);
    const std::vector<ggml_tensor*> & dense_head = plan ? plan->head : k_empty_head;
#ifdef STREAM_MOE_TEMP
    if (plan && std::getenv("STREAM_MOE_TMP_DENSE_DEBUG") && layer == 0) {
        const std::vector<ggml_tensor*> * lns = moe_chain_layer_nodes(layer);
        fprintf(stderr, "[split] L%d lns=%zu head=%zu tail=%zu closure=%zu\n", layer,
                lns ? lns->size() : 0, dense_head.size(), plan->tail.size(),
                ex ? ex->compute.size() : 0);
        for (auto * nd : dense_head) fprintf(stderr, "[split]  H %s\n", nd->name ? nd->name : "?");
        for (auto * nd : plan->tail) fprintf(stderr, "[split]  T %s\n", nd->name ? nd->name : "?");
        if (ex) for (auto * nd : ex->compute) fprintf(stderr, "[split]  C %s\n", nd->name ? nd->name : "?");
    }
#endif
    if (dense_head.empty()) return GGML_STATUS_SUCCESS;

    const enum ggml_status hst = topo_segment_execute(ctx, cpu, dense_head, layer, "head", executed_relays);
    if (hst != GGML_STATUS_SUCCESS) {
        LOG_ERROR("stream_moe: dense head failed L" << layer);
        return hst;
    }
#ifdef STREAM_MOE_TEMP
    dbg_leaf6("head-done", layer);
#endif
#ifdef STREAM_MOE_TEMP
    trace_stage(layer, "head");
#endif
#ifdef STREAM_MOE_TEMP
    dump_node_hash(layer, "head", dense_head);
#endif
#ifdef STREAM_MOE_TEMP
    if (std::getenv("STREAM_MOE_TMP_DENSE_DEBUG") && layer == 0 && ex) {
        auto read3f = [](const ggml_tensor * t, float v[3]) {
            v[0] = v[1] = v[2] = 0.0f;
            if (!t || !t->data) return;
            float buf[4] = { 0, 0, 0, 0 };
            const size_t n = std::min<size_t>(3, (size_t) ggml_nelements(t));
            tensor_read_host(t, buf, 0, n * sizeof(float));
            v[0] = buf[0]; v[1] = buf[1]; v[2] = buf[2];
        };
        for (const auto * cn : ex->compute) {
            if (cn && cn->op == GGML_OP_MUL_MAT_ID && cn->src[1] && cn->src[1]->data) {
                float v[3]; read3f(cn->src[1], v);
                const ggml_tensor * vs = cn->src[1]->view_src;
                fprintf(stderr, "[cur] %s data=%p off=%zu view_src=%s(%p) v=%.6f %.6f %.6f\n",
                        cn->src[1]->name ? cn->src[1]->name : "?", cn->src[1]->data,
                        cn->src[1]->view_offs,
                        vs ? (vs->name ? vs->name : "?") : "-", vs ? vs->data : nullptr,
                        v[0], v[1], v[2]);
                break;
            }
        }
        for (auto * nd : dense_head) {
            if (nd->name && strncmp(nd->name, "norm-0", 6) == 0 && nd->op == GGML_OP_RMS_NORM &&
                nd->src[0] && nd->src[0]->data) {
                float v[3]; read3f(nd->src[0], v);
                fprintf(stderr, "[embd] %s %.6f %.6f %.6f\n",
                        nd->src[0]->name ? nd->src[0]->name : "?", v[0], v[1], v[2]);
                break;
            }
        }
        for (const auto & el : ex->external_leaves) {
            const ggml_tensor * t = el.tensor;
            if (!t || !t->data) continue;
            if (t->type == GGML_TYPE_F32) {
                float v[3]; read3f(t, v);
                fprintf(stderr, "[ext] %-6s %-26s f32 %.6f %.6f %.6f\n",
                        el.role ? el.role : "?", t->name ? t->name : "?", v[0], v[1], v[2]);
            } else if (t->type == GGML_TYPE_I32) {
                int32_t buf[4] = { 0, 0, 0, 0 };
                tensor_read_host(t, buf, 0, std::min<size_t>(3, (size_t) ggml_nelements(t)) * sizeof(int32_t));
                fprintf(stderr, "[ext] %-6s %-26s i32 %d %d %d\n",
                        el.role ? el.role : "?", t->name ? t->name : "?", buf[0], buf[1], buf[2]);
            }
        }
    }
#endif
    return GGML_STATUS_SUCCESS;
}

// Execute the MoE closure (pins experts, runs bucket chain, unpins).
static enum ggml_status exec_moe_closure(int32_t layer, ggml_context * ctx,
                                         ggml_backend_t cpu, expert_scheduler& sched,
                                         std::unordered_set<const route_b_relay_t *> & executed_relays,
                                         int32_t next_layer,
                                         bool & out_fused_tail, bool & out_fused_head_next) {
    out_fused_tail = false;
    out_fused_head_next = false;
    const moe_layer_exec_t * ex = moe_chain_layer_exec(layer);
    if (!ex || ex->compute.empty()) return GGML_STATUS_SUCCESS;

#ifdef STREAM_MOE_TEMP
    dbg_leaf6("closure-start", layer);
    dbg_leaf6("closure-start-next", next_layer);
#endif

#ifdef STREAM_MOE_TEMP
    int64_t _n_t = 0;
    for (const auto * cn : ex->compute)
        if (cn && cn->op == GGML_OP_MUL_MAT_ID && cn->src[2]) { _n_t = cn->src[2]->ne[1]; break; }
    static tmr_acc_t g_burst_dec{ "burst_dec" }, g_burst_pre{ "burst_pre" },
                      g_pin_dec{ "pin_dec" }, g_pin_pre{ "pin_pre" },
                      g_unpin_dec{ "unpin_dec" }, g_unpin_pre{ "unpin_pre" };
    tmr_acc_t & _bt = (_n_t >= 1 && _n_t <= 8) ? g_burst_dec : g_burst_pre;
    tmr_acc_t & _pt = (_n_t >= 1 && _n_t <= 8) ? g_pin_dec : g_pin_pre;
    tmr_acc_t & _ut = (_n_t >= 1 && _n_t <= 8) ? g_unpin_dec : g_unpin_pre;
    auto _burst_t0 = std::chrono::steady_clock::now();
    struct _burst_guard_t { tmr_acc_t & a; std::chrono::steady_clock::time_point t0;
        _burst_guard_t(tmr_acc_t & a_, std::chrono::steady_clock::time_point t0_) : a(a_), t0(t0_) {}
        ~_burst_guard_t() { a.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); a.n++; } } _burst_guard(_bt, _burst_t0);
#endif
    const moe_model_topology_t& topo = sched.topology();

#ifdef STREAM_MOE_TEMP
    if (std::getenv("STREAM_MOE_TMP_PREWARM")) {
        static bool prewarmed = false;
        if (!prewarmed) {
            prewarmed = true;
            size_t total = 0;
            for (uint32_t L = 0; L < topo.n_layer; ++L) {
                uint64_t all[BITMAP_WORDS] = { 0 };
                for (uint32_t e = 0; e < topo.n_expert; ++e) expert_scheduler::bit_set(all, e);
                batch_await_t aw;
                std::vector<expert_handle_t> pp(topo.n_expert);
                const int32_t np = sched.pin_layer(L, all, aw, pp.data(), static_cast<uint32_t>(pp.size()));
                if (np > 0) { for (int32_t i = 0; i < np; ++i) sched.unpin(pp[i]); total += static_cast<size_t>(np); }
            }
            if (std::getenv("STREAM_MOE_TMR"))
                std::fprintf(stderr, "[TMR] prewarm pinned %zu experts\n", total);
        }
    }
#endif
#ifdef STREAM_MOE_TEMP
    {
        static bool dumped = false;
        const char * en = std::getenv("STREAM_MOE_TMP_CHAIN_DUMP_STRUCT");
        int want = 0;
        const char * wl = std::getenv("STREAM_MOE_TMP_CHAIN_DUMP_LAYER");
        if (wl && *wl) want = atoi(wl);
        if (en && std::string(en) == "1" && !dumped && layer == want) {
            dumped = true;
            tmp_dump_chain_struct(ex);
        }
    }
#endif

    // Find the single routing ids tensor for this MoE layer.
    const ggml_tensor * ids = nullptr;
    for (const auto * cn : ex->compute) {
        if (cn && cn->op == GGML_OP_MUL_MAT_ID && cn->src[2]) { ids = cn->src[2]; break; }
    }
    if (!ids) return GGML_STATUS_FAILED;
    const uint32_t n_k = static_cast<uint32_t>(ids->ne[0]);
    const uint32_t n_t = static_cast<uint32_t>(ids->ne[1]);
    if (n_t == 0 || n_k == 0) return GGML_STATUS_SUCCESS;
    if (!ids->data) return GGML_STATUS_FAILED;

    const void * active_chain = route_b_active_chain_key();
    const int    build_id     = route_b_build_id();
    const p3a_closure_slot_id_t cslot{ active_chain, layer };
    std::shared_ptr<const p3a_closure_meta_t> cmeta =
        g_p3a_cache.find_closure_meta(cslot, build_id, ex, n_k, n_t);
    if (!cmeta) {
        auto meta = std::make_shared<p3a_closure_meta_t>();
        meta->build_id = build_id;
        meta->ex       = ex;
        meta->n_k      = n_k;
        meta->n_t      = n_t;
        meta->ids      = ids;

        size_t lsum = 0;
        int64_t d_out = 0;
        int64_t d_in = 0;
        ggml_tensor * moe_out = nullptr;
        size_t ext_ref = 0;
        size_t extra_per_active_f32 = 0;
        auto in_compute = [&](const ggml_tensor * p) -> bool {
            for (const auto * cn : ex->compute) if (cn == p) return true;
            return false;
        };
        for (const auto * cn : ex->compute) {
            if (!cn) continue;
            d_out = std::max(d_out, static_cast<int64_t>(cn->ne[0]));
            const bool is_out = cn->name && std::strstr(cn->name, "ffn_moe_out") != nullptr;
            if (!is_out) lsum += ggml_nbytes(cn);
            if (!moe_out && is_out) moe_out = const_cast<ggml_tensor *>(cn);
            if (cn->op == GGML_OP_MUL_MAT_ID) {
                if (cn->src[1] && !in_compute(cn->src[1])) {
                    d_in = std::max(d_in, static_cast<int64_t>(cn->src[1]->ne[0]));
                }
                continue;
            }
            if (is_out || (cn->op == GGML_OP_ADD && !(cn->name && std::strstr(cn->name, "ffn_moe_")))) {
                continue;
            }
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * t = cn->src[s];
                if (!t) continue;
                const ggml_tensor * p = t;
                while (p && (p->op == GGML_OP_VIEW || p->op == GGML_OP_RESHAPE ||
                             p->op == GGML_OP_TRANSPOSE || p->op == GGML_OP_PERMUTE ||
                             p->op == GGML_OP_CONT)) {
                    p = p->src[0];
                }
                if (!p || in_compute(p)) continue;
                if (p->ne[0] == 1 && p->ne[1] == static_cast<int64_t>(n_k)) continue;
                ext_ref += ggml_nbytes(p) + 4096u;
            }
            if (cn->ne[2] == static_cast<int64_t>(n_t) &&
                !(cn->ne[1] == static_cast<int64_t>(n_k) && cn->ne[0] != static_cast<int64_t>(n_k))) {
                extra_per_active_f32 += static_cast<size_t>(cn->ne[0]) *
                                        static_cast<size_t>(cn->ne[1]) *
                                        static_cast<size_t>(cn->ne[3]);
            }
        }

        int n_per_slot = 0;
        {
            std::vector<const ggml_tensor *> seen;
            for (const auto & el : ex->external_leaves) {
                const ggml_tensor * et = el.tensor;
                if (!et || et->ne[0] != 1 || et->ne[1] != static_cast<int64_t>(n_k)) continue;
                bool dup = false;
                for (const auto * s : seen) if (s == et) { dup = true; break; }
                if (!dup) { seen.push_back(et); ++n_per_slot; }
            }
            if (n_per_slot < 2) n_per_slot = 2;
        }

        size_t max_out = ex->layout_ok ? ex->result_bytes : 0;
        if (ex->layout_ok) {
            for (size_t i = 0; i < ex->compute.size(); ++i) {
                if (i < ex->out_off.size() && ex->out_off[i] >= 0 && ex->compute[i]) {
                    max_out = std::max(max_out, static_cast<size_t>(ex->out_off[i]) + ggml_nbytes(ex->compute[i]));
                }
            }
        }

        const bool moe_out_host = moe_out && moe_out->data &&
            (!moe_out->buffer ||
             ggml_backend_buft_is_host(ggml_backend_buffer_get_type(moe_out->buffer)));
        const bool moe_out_contiguous = moe_out && moe_out->data &&
            moe_out->nb[0] == sizeof(float) && moe_out->nb[1] == static_cast<size_t>(d_out) * sizeof(float);

        meta->lsum                 = lsum;
        meta->max_out              = max_out;
        meta->d_out                = d_out;
        meta->d_in                 = d_in;
        meta->ext_ref              = ext_ref;
        meta->n_per_slot           = n_per_slot;
        meta->extra_per_active_f32 = extra_per_active_f32;
        meta->moe_out              = moe_out;
        meta->moe_out_host         = moe_out_host;
        meta->moe_out_contiguous   = moe_out_contiguous;
        meta->zero_safe            = closure_zero_safe(ex);
        g_p3a_cache.store_closure_meta(cslot, meta);
        cmeta = meta;
    }

    static thread_local std::vector<uint8_t> tl_ids_host;
    auto & ids_host = tl_ids_host;
#ifdef STREAM_MOE_TEMP
    static tmr_acc_t g_rread_dec{ "router_read_dec" }, g_rread_pre{ "router_read_pre" };
    auto _rr_t0 = std::chrono::steady_clock::now();
#endif
    const uint8_t * ids_bytes = host_image(ids, ids_host);
#ifdef STREAM_MOE_TEMP
    {
        tmr_acc_t & _rr = (n_t >= 1u && n_t <= 8u) ? g_rread_dec : g_rread_pre;
        _rr.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _rr_t0).count();
        _rr.n++;
    }
#endif
    static thread_local std::vector<int32_t> tl_ids_compact;
    auto & ids_compact = tl_ids_compact;
    ids_compact.resize(static_cast<size_t>(n_k) * n_t);
    for (uint32_t t = 0; t < n_t; ++t) {
        for (uint32_t k = 0; k < n_k; ++k) {
            ids_compact[static_cast<size_t>(t) * n_k + k] = moe_id_at(ids_bytes, ids, static_cast<int>(t), static_cast<int>(k));
        }
    }
    const float * flex_w_host = nullptr;
    ggml_tensor * flex_w_leaf = nullptr;
    if (flex_route_enabled()) {
        const auto & fc = get_flex_route_cfg();
        // Locate contiguous routing weights external leaf ([n_k, n_t] or [1, n_k, n_t] F32).
        // Because all flex_route selection and normalization formulas are scale-invariant
        // (homogeneous of degree 0 in p_sel), reading w_leaf directly avoids capturing the
        // full [n_exp, n_t] ffn_moe_probs tensor and preserves Tier-2 head fusion.
        ggml_tensor * w_leaf = nullptr;
        for (const auto & el : ex->external_leaves) {
            ggml_tensor * et = el.tensor;
            const bool shape_2d = (et && et->ne[0] == static_cast<int64_t>(n_k) &&
                                   et->ne[1] == static_cast<int64_t>(n_t) && et->ne[2] == 1 &&
                                   et->nb[0] == sizeof(float) &&
                                   et->nb[1] == static_cast<size_t>(n_k) * sizeof(float));
            const bool shape_3d = (et && et->ne[0] == 1 && et->ne[1] == static_cast<int64_t>(n_k) &&
                                   et->ne[2] == static_cast<int64_t>(n_t) &&
                                   et->nb[0] == sizeof(float) && et->nb[1] == sizeof(float) &&
                                   et->nb[2] == static_cast<size_t>(n_k) * sizeof(float));
            if (et && et->data && et->type == GGML_TYPE_F32 && (shape_2d || shape_3d) &&
                std::strncmp(et->name, "ffn_moe_weights", 15) == 0) {
                w_leaf = et;
                break;
            }
        }
        if (w_leaf) {
            flex_w_leaf = w_leaf;
            const int32_t nk_cap = static_cast<int32_t>(n_k);
            const int32_t k_train_raw = (fc.k_train > 0)
                ? fc.k_train
                : (topo.n_expert_used > 0 ? static_cast<int32_t>(topo.n_expert_used) : nk_cap);
            const int32_t k_train = std::max<int32_t>(1, std::min<int32_t>(k_train_raw, nk_cap));
            const bool is_mtp = (topo.n_layer > 0 && layer >= static_cast<int32_t>(topo.n_layer));
            const bool is_static_r = is_mtp ||
                                     fc.mode == flex_route_cfg_t::MODE_STATIC ||
                                     fc.mode == flex_route_cfg_t::MODE_LAYER;
            int32_t r_static = nk_cap;
            if (is_mtp) {
                r_static = k_train;
            } else if (fc.mode == flex_route_cfg_t::MODE_STATIC) {
                r_static = std::max<int32_t>(1, std::min<int32_t>(fc.k_static, nk_cap));
            } else if (fc.mode == flex_route_cfg_t::MODE_LAYER) {
                const int32_t lk = (layer >= 0 && static_cast<size_t>(layer) < fc.layer_k.size() &&
                                    fc.layer_k[static_cast<size_t>(layer)] > 0)
                    ? fc.layer_k[static_cast<size_t>(layer)]
                    : k_train;
                r_static = std::max<int32_t>(1, std::min<int32_t>(lk, nk_cap));
            }
            // Zero-roundtrip fast path: when r is static for this layer and llama-graph already
            // normalized w_leaf over top-k_train (nk_cap == k_train), eq4 and clip (r <= k_train)
            // keep w_leaf[0..r-1] bit-identical -> skip both w_leaf D2H and H2D completely.
            const bool w_is_normed = (std::strncmp(w_leaf->name, "ffn_moe_weights_norm", 20) == 0 ||
                                      std::strncmp(w_leaf->name, "ffn_moe_weights_scaled", 22) == 0 ||
                                      std::strncmp(w_leaf->name, "ffn_moe_weights_softmax", 23) == 0);
            const auto eff_norm = is_mtp ? flex_route_cfg_t::NORM_SUM1 : fc.norm;
            const bool w_unchanged = is_static_r && w_is_normed && (nk_cap == k_train) &&
                                     ((eff_norm == flex_route_cfg_t::NORM_EQ4) ||
                                      (eff_norm == flex_route_cfg_t::NORM_CLIP && r_static <= k_train) ||
                                      (eff_norm == flex_route_cfg_t::NORM_SUM1 && r_static == k_train));
            if (w_unchanged) {
                for (uint32_t t = 0; t < n_t; ++t) {
                    for (uint32_t j = static_cast<uint32_t>(r_static); j < n_k; ++j) {
                        ids_compact[static_cast<size_t>(t) * n_k + j] = -1;
                    }
                }
                if (!is_mtp) {
                    g_flex_stat_tok_layers.fetch_add(n_t, std::memory_order_relaxed);
                    g_flex_stat_experts_sum.fetch_add(static_cast<uint64_t>(n_t) * static_cast<uint64_t>(r_static),
                                                      std::memory_order_relaxed);
                }
            } else {
                static thread_local std::vector<float> tl_orig_w;
                static thread_local std::vector<float> tl_new_w;
                const size_t w_count = static_cast<size_t>(n_t) * n_k;
                const size_t w_bytes_in = w_count * sizeof(float);
                tl_orig_w.resize(w_count);
                tensor_read_host(w_leaf, tl_orig_w.data(), 0, w_bytes_in);
                tl_new_w.assign(w_count, 0.0f);
                const float w_scale = (std::strncmp(w_leaf->name, "ffn_moe_weights_scaled", 22) == 0 &&
                                       topo.expert_weights_scale > 0.0f)
                    ? topo.expert_weights_scale
                    : 1.0f;
                uint64_t exp_sum_batch = 0;
                for (uint32_t t = 0; t < n_t; ++t) {
                    const float * p_sel = tl_orig_w.data() + static_cast<size_t>(t) * n_k;
                    int32_t r = r_static;
                    if (!is_static_r) {
                        if (fc.mode == flex_route_cfg_t::MODE_DYN_REL) {
                            // Use max(p_sel) and scan without early break so biased routers (DeepSeek exp_probs_b)
                            // with non-monotonic unbiased probs are handled identically to monotonic softmax routers.
                            const int32_t kmax = std::min<int32_t>(fc.k_max, nk_cap);
                            float p_max = 0.0f;
                            for (int32_t j = 0; j < kmax; ++j) {
                                if (p_sel[j] > p_max) p_max = p_sel[j];
                            }
                            const float thr = fc.thresh * p_max;
                            int32_t cnt = 0;
                            for (int32_t j = 0; j < kmax; ++j) {
                                if (p_sel[j] >= thr) ++cnt;
                            }
                            r = std::max<int32_t>(fc.k_min, std::min<int32_t>(cnt, kmax));
                        } else if (fc.mode == flex_route_cfg_t::MODE_DYN_TOPP) {
                            // Cumulative mass relative to top-k_max mass so threshold is well-scaled on flat routers
                            const int32_t kmax = std::min<int32_t>(fc.k_max, nk_cap);
                            float tot = 0.0f;
                            for (int32_t j = 0; j < kmax; ++j) tot += p_sel[j];
                            const float target = fc.thresh * tot;
                            float acc = 0.0f;
                            int32_t cnt = 0;
                            for (int32_t j = 0; j < kmax; ++j) {
                                acc += p_sel[j];
                                ++cnt;
                                if (cnt >= fc.k_min && acc >= target) break;
                            }
                            r = std::max<int32_t>(fc.k_min, std::min<int32_t>(cnt, kmax));
                        }
                    }
                    r = std::max<int32_t>(1, std::min<int32_t>(r, nk_cap));
                    if (!is_mtp) exp_sum_batch += static_cast<uint64_t>(r);

                    float denom = 0.0f;
                    if (is_mtp || fc.norm == flex_route_cfg_t::NORM_SUM1) {
                        for (int32_t j = 0; j < r; ++j) denom += p_sel[j];
                    } else if (fc.norm == flex_route_cfg_t::NORM_CLIP) {
                        const int32_t d_end = std::max(r, k_train);
                        for (int32_t j = 0; j < d_end; ++j) denom += p_sel[j];
                    } else {
                        for (int32_t j = 0; j < k_train; ++j) denom += p_sel[j];
                    }
                    const float scale = w_scale / std::max(denom, 1e-8f);
                    float * wdst = tl_new_w.data() + static_cast<size_t>(t) * n_k;
                    for (int32_t j = 0; j < r; ++j) {
                        wdst[j] = p_sel[j] * scale;
                    }
                    for (uint32_t j = static_cast<uint32_t>(r); j < n_k; ++j) {
                        wdst[j] = 0.0f;
                        ids_compact[static_cast<size_t>(t) * n_k + j] = -1;
                    }
                }
                if (!is_mtp) {
                    g_flex_stat_tok_layers.fetch_add(n_t, std::memory_order_relaxed);
                    g_flex_stat_experts_sum.fetch_add(exp_sum_batch, std::memory_order_relaxed);
                }
                flex_w_host = tl_new_w.data();
            }
        }
    }

    // Stack-only sparse count table (zero heap allocs) for full-layer telemetry.
    uint16_t exp_count_map[MAX_EXPERTS_PER_LAYER] = { 0 };
    uint16_t tel_experts[MAX_EXPERTS_PER_LAYER];
    uint16_t tel_counts[MAX_EXPERTS_PER_LAYER];
    uint16_t tel_n_active = 0;

    static thread_local std::vector<keyed_expert_t> tl_keys;
    auto & keys = tl_keys;
    keys.clear();
    if (keys.capacity() < std::min<size_t>(ids_compact.size(), topo.n_expert)) {
        keys.reserve(std::min<size_t>(ids_compact.size(), topo.n_expert));
    }
    for (int32_t e : ids_compact) {
        if (e >= 0 && e < static_cast<int32_t>(topo.n_expert)) {
            const uint32_t ue = static_cast<uint32_t>(e);
            if (ue < MAX_EXPERTS_PER_LAYER) {
                if (exp_count_map[ue] == 0) {
                    keys.push_back({ static_cast<uint32_t>(layer), ue });
                    tel_experts[tel_n_active++] = static_cast<uint16_t>(ue);
                }
                if (exp_count_map[ue] < UINT16_MAX) {
                    ++exp_count_map[ue];
                }
            } else {
                bool exists = false;
                for (const auto & x : keys) {
                    if (x.expert == ue) { exists = true; break; }
                }
                if (!exists) keys.push_back({ static_cast<uint32_t>(layer), ue });
            }
        }
    }
    for (uint16_t i = 0; i < tel_n_active; ++i) {
        tel_counts[i] = exp_count_map[tel_experts[i]];
    }
    if (!keys.empty() && keys[0].layer != static_cast<uint32_t>(layer)) {
        LOG_ERROR("stream_moe: burst keys layer mismatch (" << keys[0].layer << " vs " << layer << ")");
        return GGML_STATUS_FAILED;
    }
#ifdef STREAM_MOE_TEMP
    if (std::getenv("STREAM_MOE_TMP_CHAIN_DEBUG"))
        fprintf(stderr, "[burst] L%d: keys=%zu n_expert=%u\n",
                layer, keys.size(), topo.n_expert);
#endif
    static std::atomic<uint32_t> g_tel_batch_seq{0};
    static thread_local int32_t  tl_last_layer = -1;
    static thread_local uint32_t tl_batch_seq  = 0;
    if (tl_last_layer < 0 || layer <= tl_last_layer) {
        tl_batch_seq = g_tel_batch_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    }
    tl_last_layer = layer;
    const uint32_t batch_seq = tl_batch_seq;

    // Pack exact per-token expert ids (up to TELEMETRY_MARKOV_SLAB_ELEMS / n_k evenly-spaced tokens)
    // so online cross-layer Markov updates work cleanly for decode, speculative verify, and prefill.
    uint16_t tel_tok_ids[TELEMETRY_MARKOV_SLAB_ELEMS];
    uint16_t tel_mk_ntok = 0;
    uint8_t  tel_mk_k = 0;
    if (n_k > 0 && n_k <= TELEMETRY_MARKOV_SLAB_ELEMS && n_k <= 255) {
        const uint32_t max_tok = TELEMETRY_MARKOV_SLAB_ELEMS / n_k;
        const uint32_t s_tok = (n_t <= max_tok) ? n_t : max_tok;
        tel_mk_ntok = static_cast<uint16_t>(s_tok);
        tel_mk_k    = static_cast<uint8_t>(n_k);
        for (uint32_t si = 0; si < s_tok; ++si) {
            const uint32_t t_idx = (s_tok == n_t) ? si : ((si * n_t) / s_tok);
            for (uint32_t k = 0; k < n_k; ++k) {
                const int32_t e = ids_compact[(size_t) t_idx * n_k + k];
                tel_tok_ids[si * n_k + k] = (e >= 0 && e < static_cast<int32_t>(topo.n_expert))
                    ? static_cast<uint16_t>(e) : UINT16_MAX;
            }
        }
    }

    const uint64_t tsc_pin_start = tsc_now();
    sched.publish_layer_ids(static_cast<uint32_t>(layer), batch_seq, n_t,
                            tsc_pin_start, tel_experts, tel_counts, tel_n_active,
                            tel_tok_ids, tel_mk_ntok, tel_mk_k);

    uint64_t needed[BITMAP_WORDS] = { 0 };
    for (const auto & k : keys) expert_scheduler::bit_set(needed, k.expert);
    batch_await_t await;
    static thread_local std::vector<expert_handle_t> tl_pins;
    auto & pins = tl_pins;
    pins.resize(keys.size());
#ifdef STREAM_MOE_TEMP
    auto _pin_t0 = std::chrono::steady_clock::now();
#endif
    uint32_t pin_hits = 0, pin_misses = 0;
    const int32_t np = sched.pin_layer(static_cast<uint32_t>(layer), needed, await,
                                       pins.data(), static_cast<uint32_t>(pins.size()),
                                       &pin_hits, &pin_misses);
    const uint64_t tsc_pin_done = tsc_now();
#ifdef STREAM_MOE_TEMP
    { _pt.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _pin_t0).count(); _pt.n++; }
#endif
    if (np < 0 || static_cast<size_t>(np) != keys.size()) {
        LOG_ERROR("stream_moe: burst pin_layer failed (wanted " << keys.size() << ", got " << np << ")");
        return GGML_STATUS_FAILED;
    }

    {
        const size_t need = std::max(cmeta->max_out, cmeta->lsum);
        moe_chain_set_full_alloc(need);
    }

    const enum ggml_status st = exec_layer_burst_chain_buckets(layer, ctx, cpu, sched, ex, cmeta, pins, ids, n_k, n_t, ids_compact,
                                                               executed_relays, next_layer, out_fused_tail, out_fused_head_next,
                                                               flex_w_host, flex_w_leaf);
#ifdef STREAM_MOE_TEMP
    dbg_leaf6("closure-post-burst", layer);
    dbg_leaf6("closure-post-burst-next", next_layer);
#endif
#ifdef STREAM_MOE_TEMP
    if (const moe_layer_plan_t * plan = moe_chain_layer_plan(layer)) {
        dump_node_hash(layer, "moe", plan->head);
    }
#endif
#ifdef STREAM_MOE_TEMP
    auto _unpin_t0 = std::chrono::steady_clock::now();
#endif
    for (const auto & h : pins) sched.unpin(h);
    const uint64_t tsc_exec_done = tsc_now();
    sched.publish_layer_timing(static_cast<uint32_t>(layer), batch_seq, n_t,
                               tsc_pin_start, tsc_pin_done, tsc_exec_done,
                               pin_hits, pin_misses);
#ifdef STREAM_MOE_TEMP
    { _ut.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _unpin_t0).count(); _ut.n++; }
#endif
    return st;
}

// Execute fused Tail(layer_tail) + Head(layer_head) in a single greedy segmented pass.
static enum ggml_status exec_fused_tail_and_head(int32_t layer_tail, int32_t layer_head,
                                                 ggml_context * ctx, ggml_backend_t cpu,
                                                 std::unordered_set<const route_b_relay_t *> & executed_relays) {
#ifdef STREAM_MOE_TEMP
    static tmr_acc_t g_fth_dec{ "fused_tail_head_dec" }, g_fth_pre{ "fused_tail_head_pre" };
    tmr_scope_guard_t _fguard{ (g_ubatch_nt >= 1 && g_ubatch_nt <= 8) ? g_fth_dec : g_fth_pre };
#endif
    // 1. Pre-tail: copy closure-produced tensors (e.g. moe_out) to the tail's device.
    // Match against ex_tail->compute explicitly (not just src_key == closure_dev),
    // because when C1 == closure_dev a tail-produced tensor (e.g. l_out-last -> C2
    // output_norm) also lives on closure_dev and must NOT fire before tail executes.
    {
        const moe_layer_exec_t * ex_tail = moe_chain_layer_exec(layer_tail);
        std::vector<const route_b_relay_t *> batch;
        if (ex_tail && !ex_tail->compute.empty()) {
            for (const route_b_relay_t * rp : route_b_relays_for_layer(layer_tail)) {
                if (!rp) continue;
                const auto & r = *rp;
                if (!r.src || !r.dst) continue;
                if (executed_relays.count(&r)) continue;
                if (r.stage != ROUTE_B_XFER_TAIL) continue;
                if (std::find(ex_tail->compute.begin(), ex_tail->compute.end(), r.src) == ex_tail->compute.end()) continue;
                batch.push_back(&r);
                executed_relays.insert(&r);
            }
        }
        dispatch_relay_batch(batch, cpu);
    }

    // 2. Fix input layouts for layer_head.
    const moe_layer_exec_t * ex_head = moe_chain_layer_exec(layer_head);
    if (ex_head) fix_layer_input_layouts(ex_head);

    // 3. Assemble combined node list.
    std::vector<ggml_tensor*> list;
    std::vector<ggml_tensor*> dense_tail;
    std::vector<ggml_tensor*> dense_head;
    if (const moe_layer_plan_t * plan_tail = moe_chain_layer_plan(layer_tail)) {
        dense_tail = plan_tail->tail;
        list.insert(list.end(), dense_tail.begin(), dense_tail.end());
    }
    if (const moe_layer_plan_t * plan_head = moe_chain_layer_plan(layer_head)) {
        dense_head = plan_head->head;
        list.insert(list.end(), dense_head.begin(), dense_head.end());
    }

    if (list.empty()) return GGML_STATUS_SUCCESS;

    const enum ggml_status tst = topo_segment_execute(ctx, cpu, list, layer_tail, "tail_head", executed_relays, layer_head, dense_tail.size());
    if (tst != GGML_STATUS_SUCCESS) {
        LOG_ERROR("stream_moe: fused tail_head failed L" << layer_tail << " -> L" << layer_head);
        return tst;
    }

#ifdef STREAM_MOE_TEMP
    trace_stage(layer_tail, "tail");
    trace_stage(layer_head, "head");
    dump_node_hash(layer_tail, "tail", dense_tail);
    dump_node_hash(layer_head, "head", dense_head);
    dump_all_layer_nodes_debug(layer_tail);
#endif
    return GGML_STATUS_SUCCESS;
}

// Execute the dense tail of a layer (residual / post-norm / dense MLP).
static enum ggml_status exec_dense_tail(int32_t layer, ggml_context * ctx,
                                        ggml_backend_t cpu,
                                        std::unordered_set<const route_b_relay_t *> & executed_relays) {
#ifdef STREAM_MOE_TEMP
    static tmr_acc_t g_tail_dec{ "dense_tail_dec" }, g_tail_pre{ "dense_tail_pre" };
    tmr_scope_guard_t _tguard{ (g_ubatch_nt >= 1 && g_ubatch_nt <= 8) ? g_tail_dec : g_tail_pre };
#endif
    // Pre-tail: copy closure-produced tensors (e.g. moe_out) to the tail's device.
    // Match against ex->compute explicitly so tail-produced tensors on the same
    // device (e.g. l_out-last -> C2 output_norm when C1 == closure_dev) wait for
    // topo_segment_execute to flush the producer segment first.
    {
        const moe_layer_exec_t * ex = moe_chain_layer_exec(layer);
        std::vector<const route_b_relay_t *> batch;
        if (ex && !ex->compute.empty()) {
            for (const route_b_relay_t * rp : route_b_relays_for_layer(layer)) {
                if (!rp) continue;
                const auto & r = *rp;
                if (!r.src || !r.dst) continue;
                if (executed_relays.count(&r)) continue;
                if (r.stage != ROUTE_B_XFER_TAIL) continue;
                if (std::find(ex->compute.begin(), ex->compute.end(), r.src) == ex->compute.end()) continue;
                batch.push_back(&r);
                executed_relays.insert(&r);
            }
        }
        dispatch_relay_batch(batch, cpu);
    }

    std::vector<ggml_tensor*> dense_tail;
    if (const moe_layer_plan_t * plan = moe_chain_layer_plan(layer)) {
        dense_tail = plan->tail;
    }
    if (dense_tail.empty()) return GGML_STATUS_SUCCESS;

    const enum ggml_status tst = topo_segment_execute(ctx, cpu, dense_tail, layer, "tail", executed_relays);
    if (tst != GGML_STATUS_SUCCESS) {
        LOG_ERROR("stream_moe: dense tail failed L" << layer);
        return tst;
    }
#ifdef STREAM_MOE_TEMP
    trace_stage(layer, "tail");
    dump_node_hash(layer, "tail", dense_tail);
    dump_all_layer_nodes_debug(layer);
#endif
    return GGML_STATUS_SUCCESS;
}

// Burst one whole layer (single-layer execution fallback).
static enum ggml_status exec_layer_burst(int32_t layer, ggml_context * ctx,
                                         ggml_backend_t cpu, expert_scheduler& sched,
                                         int /*n_threads*/) {
    static thread_local std::unordered_set<const route_b_relay_t *> tl_executed_relays;
    auto & executed_relays = tl_executed_relays;
    executed_relays.clear();
    enum ggml_status st = exec_dense_head(layer, ctx, cpu, executed_relays);
    if (st != GGML_STATUS_SUCCESS) return st;
    bool fused_tail = false, fused_head = false;
    st = exec_moe_closure(layer, ctx, cpu, sched, executed_relays, -1, fused_tail, fused_head);
    if (st != GGML_STATUS_SUCCESS) return st;
    if (!fused_tail) {
        st = exec_dense_tail(layer, ctx, cpu, executed_relays);
    }
    return st;
}

// graph_compute entry: dispatch whole-layer pipeline in order.
enum ggml_status moe_exec_mul_mat_id(
    ggml_cgraph* cgraph,
    ggml_context* ctx,
    ggml_backend_t cpu_backend,
    expert_scheduler& sched,
    int n_threads)
{
    (void) n_threads;
    const ggml_tensor* const* nodes = cgraph->nodes;
    const int n_nodes = cgraph->n_nodes;
    if (n_nodes == 0) return GGML_STATUS_SUCCESS;
    // PLE prefetch is dispatched once on the full graph in llama_context::graph_compute().
#ifdef STREAM_MOE_TEMP
    {
        int64_t nt = 0;
        for (int i = 0; i < n_nodes && nt == 0; ++i) {
            const ggml_tensor * nd = nodes[i];
            if (nd && nd->op == GGML_OP_MUL_MAT_ID && nd->src[2]) nt = nd->src[2]->ne[1];
        }
        g_ubatch_nt = nt;
    }
    trace_begin_ubatch(g_ubatch_nt);
    static tmr_acc_t g_eval_dec{ "eval_dec" }, g_eval_pre{ "eval_pre" };
    tmr_scope_guard_t _eguard{ (g_ubatch_nt >= 1 && g_ubatch_nt <= 8) ? g_eval_dec : g_eval_pre };
#endif
#ifdef STREAM_MOE_TEMP
    if (std::getenv("STREAM_MOE_TMP_DENSE_DEBUG")) {
        int in = 0, shown = 0;
        for (int i = 0; i < n_nodes; ++i)
            if (nodes[i] && nodes[i]->data && route_b_in_arena(nodes[i]->data)) ++in;
        fprintf(stderr, "[arena_check] n_nodes=%d in_arena=%d (nodes[0]='%s' data=%p)\n",
                n_nodes, in, (nodes[0] && nodes[0]->name) ? nodes[0]->name : "?",
                nodes[0] ? nodes[0]->data : nullptr);
        for (int i = 0; i < n_nodes && shown < 12; ++i) {
            const ggml_tensor * nd = nodes[i];
            if (!nd || (nd->data && route_b_in_arena(nd->data))) continue;
            fprintf(stderr, "[arena_check] NOT-IN '%s' op=%s data=%p buf=%p\n",
                    nd->name ? nd->name : "(anon)", ggml_op_name(nd->op), nd->data,
                    (void*)(nd->buffer ? nd->buffer : nullptr));
            ++shown;
        }
    }
#endif
    static thread_local std::vector<int32_t> tl_layers;
    auto & layers = tl_layers;
    layers.clear();
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * nd = nodes[i];
        if (!nd || is_alias_op(nd)) continue;
        const int32_t L = moe_chain_layer_of_node(nd);
        if (L < 0) {
            if (nd->op == GGML_OP_MUL_MAT_ID) {
                fprintf(stderr,
                        "[stream_moe] un-captured MUL_MAT_ID: node='%s' w='%s' op=%s n_nodes=%d\n",
                        nd->name ? nd->name : "(anon)",
                        (nd->src[0] && nd->src[0]->name) ? nd->src[0]->name : "?",
                        ggml_op_name(nd->op), n_nodes);
                LOG_ERROR("stream_moe: un-captured MUL_MAT_ID split reached the executor (no legacy path)");
                return GGML_STATUS_FAILED;
            }
            continue;   // non-layer node: handled by the layer's head/tail via collect_layer_nodes
        }
        bool seen = false;
        for (int32_t x : layers) if (x == L) { seen = true; break; }
        if (!seen) layers.push_back(L);
    }
#ifdef STREAM_MOE_TEMP
    if (std::getenv("STREAM_MOE_TMP_DENSE_DEBUG")) {
        fprintf(stderr, "[exec] n_nodes=%d first=%s layers=", n_nodes,
                (nodes[0] && nodes[0]->name) ? nodes[0]->name : "?");
        for (int32_t L : layers) fprintf(stderr, "%d ", L);
        fprintf(stderr, "\n");
    }
#endif
    static thread_local std::vector<int32_t> tl_active_layers;
    auto & active_layers = tl_active_layers;
    active_layers.clear();
    if (active_layers.capacity() < layers.size()) active_layers.reserve(layers.size());
    for (int32_t L : layers) {
        const moe_layer_plan_t * plan = moe_chain_layer_plan(L);
        if (!plan) {
            const std::vector<ggml_tensor*> * ln = moe_chain_layer_nodes(L);
            const moe_layer_exec_t * ex = moe_chain_layer_exec(L);
            const ggml_tensor * first_node = nullptr;
            if (ln) for (auto * t : *ln) if (!is_alias_op(t)) { first_node = t; break; }
            if (!first_node && ex)
                for (auto * t : ex->compute) if (!is_alias_op(t)) { first_node = t; break; }
            if (!first_node) continue;
            bool has_first = false;
            for (int i = 0; i < n_nodes && !has_first; ++i) if (nodes[i] == first_node) has_first = true;
            if (!has_first) continue;
        }
        active_layers.push_back(L);
    }

    const size_t n_layers = active_layers.size();
    if (n_layers == 0) {
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * nd = nodes[i];
            if (nd && !is_alias_op(nd) && nd->op != GGML_OP_NONE) {
                LOG_ERROR("stream_moe: uncaptured compute node '" << nd->name
                          << "' (" << ggml_op_name(nd->op) << ") dispatched to stream_moe with 0 active layers");
                return GGML_STATUS_FAILED;
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    static thread_local std::unordered_set<const route_b_relay_t *> tl_executed_relays;
    auto & executed_relays = tl_executed_relays;
    executed_relays.clear();

    if (n_layers == 1) {
        const int32_t L = active_layers[0];
        enum ggml_status st = exec_dense_head(L, ctx, cpu_backend, executed_relays);
        if (st != GGML_STATUS_SUCCESS) return st;
        bool fused_tail = false, fused_head = false;
        st = exec_moe_closure(L, ctx, cpu_backend, sched, executed_relays, -1, fused_tail, fused_head);
        if (st != GGML_STATUS_SUCCESS) return st;
        if (!fused_tail) {
            st = exec_dense_tail(L, ctx, cpu_backend, executed_relays);
            if (st != GGML_STATUS_SUCCESS) return st;
        }
        return GGML_STATUS_SUCCESS;
    }

    // Step 1: Head of the first layer
    const int32_t L_first = active_layers[0];
    enum ggml_status st = exec_dense_head(L_first, ctx, cpu_backend, executed_relays);
    if (st != GGML_STATUS_SUCCESS) return st;

    // Step 2: Main pipeline across layers (Tier 2 opportunistic MoE+Tail+Head queue fusion with Tier 1 fallback)
    for (size_t i = 0; i < n_layers - 1; ++i) {
        const int32_t L_cur = active_layers[i];
        const int32_t L_next = active_layers[i + 1];

        bool fused_tail = false;
        bool fused_head_next = false;
        st = exec_moe_closure(L_cur, ctx, cpu_backend, sched, executed_relays,
                              L_next, fused_tail, fused_head_next);
        if (st != GGML_STATUS_SUCCESS) return st;

#ifdef STREAM_MOE_TEMP
        if (std::getenv("STREAM_MOE_TIER2_DEBUG")) {
            static int g_step_count = 0;
            if (g_step_count++ < 32) {
                fprintf(stderr, "[pipe] L%d->L%d: fused_tail=%d fused_head_next=%d\n",
                        L_cur, L_next, fused_tail ? 1 : 0, fused_head_next ? 1 : 0);
            }
        }
#endif

        if (fused_tail && fused_head_next) {
            // Both Tail(L_cur) and Head(L_next) fused into the single GPU queue of MoE(L_cur)
            continue;
        } else if (fused_tail && !fused_head_next) {
            // Tail(L_cur) was fused into MoE, but Head(L_next) was not
            st = exec_dense_head(L_next, ctx, cpu_backend, executed_relays);
            if (st != GGML_STATUS_SUCCESS) return st;
        } else {
            // Tail(L_cur) was not fused with MoE: fall back to fused Tail(L_cur) + Head(L_next)
            st = exec_fused_tail_and_head(L_cur, L_next, ctx, cpu_backend, executed_relays);
            if (st != GGML_STATUS_SUCCESS) return st;
        }
    }

    // Step 3: Final layer MoE and Tail
    const int32_t L_last = active_layers[n_layers - 1];
    bool fused_tail_last = false;
    bool fused_head_last = false;
    st = exec_moe_closure(L_last, ctx, cpu_backend, sched, executed_relays,
                          -1, fused_tail_last, fused_head_last);
    if (st != GGML_STATUS_SUCCESS) return st;

    if (!fused_tail_last) {
        st = exec_dense_tail(L_last, ctx, cpu_backend, executed_relays);
        if (st != GGML_STATUS_SUCCESS) return st;
    }

    return GGML_STATUS_SUCCESS;
}

} // namespace stream_moe
