#include "server/route_b_inject.h"
#include "../../third_party/llama.cpp/src/tsc_timer.h"

#include "backend/moe_backend.h"
#include "backend/minigraph_exec.h"
#include "backend/device_iface.h"
#include "backend/route_b_chain.h"
#include "backend/scheduler.h"
#include "common/types.h"
#include "io/async_dio.h"
#include "io/staging_reader.h"
#include "loader/moe_loader.h"
#include "loader/model_builder.h"
#include "loader/topo_builder.h"
#include "pool/ple_cache.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <deque>
#include <vector>
#include <unordered_map>


namespace stream_moe {

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

static void stmoe_query_phys_ram_bytes(uint64_t& total_bytes, uint64_t& avail_bytes) {
    total_bytes = 0;
    avail_bytes = 0;
#ifdef _WIN32
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) {
        total_bytes = static_cast<uint64_t>(st.ullTotalPhys);
        avail_bytes = static_cast<uint64_t>(st.ullAvailPhys);
    }
#else
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long av_pages = sysconf(_SC_AVPHYS_PAGES);
    const long pg_sz = sysconf(_SC_PAGESIZE);
    if (pages > 0 && pg_sz > 0) total_bytes = static_cast<uint64_t>(pages) * static_cast<uint64_t>(pg_sz);
    if (av_pages > 0 && pg_sz > 0) avail_bytes = static_cast<uint64_t>(av_pages) * static_cast<uint64_t>(pg_sz);
#endif
}

namespace {

// One bounded expert pool per model (multi-model: main model + draft/MTP model
// each get their own pool, scheduler and expert buft, but SHARE a single DIO
// engine and the process-wide global scheduler thread). Overrides are per-pool
// and point at that pool's own buft - never shared across models.
struct model_pool_t {
    std::string model_path;
    std::unique_ptr<moe_model_topology_t> topo;
    std::shared_ptr<async_dio_engine>     dio;   // shared across all pools (scheduler worker only)
    std::vector<dio_file_t*>              shards;
    // Dedicated DIO engine for main-thread dense loading (route_b_fill_dense) so
    // it never competes with the background scheduler thread on the same IOCP/io_uring.
    std::unique_ptr<async_dio_engine>     dense_dio;
    std::vector<dio_file_t*>              dense_shards;
    std::unique_ptr<expert_scheduler>     sched;
    ggml_backend_buffer_type_t            buft = nullptr;       // expert pool buft
    ggml_backend_buffer_type_t            ple_buft = nullptr;   // PLE / Engram row-cache buft
    std::unique_ptr<ple_cache>            ple;                  // bounded RAM + DIO PLE cache
    ggml_backend_buffer_type_t            dense_buft = nullptr; // v2-chunk dense buft
    std::unordered_map<std::string, std::vector<src_seg_t>> dense_srcs; // name -> strip segments (v2 chunk)
    std::deque<std::string>                       override_patterns; // stable storage for per-layer C1 regexes
    std::vector<llama_model_tensor_buft_override> overrides;         // expert + ple + C1(s) + embd + head + dense + terminator
    // Device pools beyond the CPU-RAM scheduler (M1+): allocated up front in
    // route_b_setup, same point as the RAM scheduler. Every block is a whole
    // group of slot-aligned expert runs (an expert weight is never split); a
    // block that fails halves down to a single slot. vram_segs records each
    // buffer's {dev, group, slot span} so a future executor can address the
    // device pools directly.
    struct vram_seg_t {
        ggml_backend_dev_t     vdev = nullptr;
        std::string            dev;
        uint32_t               group = 0;
        ggml_backend_buffer_t  buf = nullptr;
        size_t                 slot_size = 0;
        size_t                 n_slots = 0;
    };
    std::vector<ggml_backend_dev_t>    vram_devs;      // ordered device pools (pool 1, 2, ...)
    std::vector<ggml_backend_buffer_t> vram_buffers;   // every allocated buffer
    std::vector<vram_seg_t>            vram_segs;
    std::vector<void*>                 pinned_host_ptrs;
    bool                               sync_preload = false;

    ~model_pool_t() {
        if (sched) {
            sched->stop();
        }
        for (void* ptr : pinned_host_ptrs) {
            stmoe_dev_host_unregister(ptr);
        }
        pinned_host_ptrs.clear();
        sched.reset();
    }
};

// vram device spec parsed from --expert-pools.
struct vram_spec_t { std::string dev; size_t mb; };

// Plan the group slots one device should host for a byte budget. Floors first
// (one full layer per group, biggest expert groups first - a device that can
// not host every group should host whole layers of the big ones), then the
// spare budget fills by the remaining model-wide byte need. plan[] is capped
// by remaining[]; remaining[] is only decremented by the caller after the real
// allocation lands (allocation can fall short of the plan).
void plan_device_slots(const moe_model_topology_t& topo, size_t budget_bytes,
                       const std::vector<size_t>& remaining, std::vector<size_t>& plan) {
    const size_t G = topo.groups.size();
    plan.assign(G, 0);
    std::vector<size_t> order(G);
    for (size_t i = 0; i < G; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return topo.groups[a].expert_size > topo.groups[b].expert_size;
    });
    for (size_t gi : order) {
        if (budget_bytes < topo.groups[gi].expert_size) continue;   // below one slot
        const uint32_t per_layer = topo.group_n_expert(static_cast<uint32_t>(gi));
        const size_t want = remaining[gi] < per_layer ? remaining[gi] : per_layer;
        const size_t need = want * topo.groups[gi].expert_size;
        if (need <= budget_bytes) { plan[gi] += want; budget_bytes -= need; }
    }
    std::vector<size_t> rem_bytes(G);
    size_t total_rem = 0;
    for (size_t i = 0; i < G; ++i) {
        const size_t left = remaining[i] - plan[i];
        rem_bytes[i] = left * topo.groups[i].expert_size;
        total_rem += rem_bytes[i];
    }
    if (total_rem && budget_bytes) {
        for (size_t i = 0; i < G; ++i) {
            if (!rem_bytes[i]) continue;
            const size_t share = static_cast<size_t>(budget_bytes * (double) rem_bytes[i] / (double) total_rem);
            const size_t can = remaining[i] - plan[i];
            plan[i] += share / topo.groups[i].expert_size > can ? can : share / topo.groups[i].expert_size;
        }
    }
}

// Allocate one group's planned bytes on a device as slot-aligned blocks. On a
// failed request, halve (always to a whole-slot multiple) and retry; a
// successful block never shrinks the next attempt, so the loop keeps probing
// the device heap until it is full or a single slot fails.
size_t vram_alloc_group(model_pool_t* pool, const std::string& dev, ggml_backend_dev_t vdev,
                        ggml_backend_buffer_type_t buft, uint32_t group,
                        size_t want_bytes, size_t slot_size) {
    size_t got = 0;
    size_t chunk = want_bytes;
    while (got < want_bytes) {
        const size_t ask = chunk < want_bytes - got ? chunk : want_bytes - got;
        // Reserve a 4 KiB zeroed guard tail past the last slot so quantized
        // device kernels (e.g. CUDA MMQ row padding) never read out of bounds.
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, ask + 4096u);
        if (buf) {
            if (void* tail_ptr = stmoe_buffer_offset(buf, ask)) {
                ggml_tensor tail{};
                tail.type = GGML_TYPE_I8;
                tail.ne[0] = 4096; tail.ne[1] = 1; tail.ne[2] = 1; tail.ne[3] = 1;
                tail.nb[0] = 1; tail.nb[1] = 4096; tail.nb[2] = 4096; tail.nb[3] = 4096;
                tail.buffer = buf;
                tail.data = tail_ptr;
                ggml_backend_tensor_memset(&tail, 0, 0, 4096u);
            }
            pool->vram_buffers.push_back(buf);
            model_pool_t::vram_seg_t seg;
            seg.vdev = vdev; seg.dev = dev; seg.group = group;
            seg.buf = buf; seg.slot_size = slot_size; seg.n_slots = ask / slot_size;
            pool->vram_segs.push_back(seg);
            got += ask;
        } else {
            const size_t half = (ask / 2 / slot_size) * slot_size;  // whole slots only
            if (half < slot_size) break;                            // single slot failed too
            chunk = half;
        }
    }
    return got;
}

std::vector<std::unique_ptr<model_pool_t>> g_pools;
std::shared_ptr<async_dio_engine> g_shared_dio;   // one IOCP engine for all pools
std::string g_route_b_last_error;

} // namespace

LLAMA_API const char * route_b_last_error() { return g_route_b_last_error.c_str(); }

LLAMA_API llama_model_tensor_buft_override* route_b_setup(
    const char* model_path,
    const std::vector<std::string>& extra_files,
    const std::vector<std::string>& pools,
    int threads, bool pool_full_when_zero,
    const char* dense_placement,
    bool warmup,
    const char* ple_cache_spec,
    bool preload,
    const std::vector<std::string>& ple_files) {
    g_route_b_last_error.clear();
    sm_tmr::timer _t("route_b_setup");
    for (const auto& p : g_pools) {
        if (p->model_path == model_path) {
            route_b_activate_state(p->buft);
            return p->overrides.data(); // already initialized
        }
    }

    auto pool = std::make_unique<model_pool_t>();
    pool->model_path = model_path;

    if (ggml_backend_reg_count() == 0) {
        ggml_backend_load_all();
    }
    stream_moe_register_backend();

    pool->buft = stream_moe_create_expert_buft();
    if (pool->buft) route_b_activate_state(pool->buft);
    if (!pool->buft) {
        std::fprintf(stderr, "route B: stream_moe expert buft unavailable - keeping llama.cpp defaults\n");
        return nullptr;
    }

    try {
        // Partition extra_files into main v2/v3-chunk strips vs auto-detected standalone PLE GGUFs.
        std::vector<std::string> paths;
        std::vector<std::string> auto_ple_files;
        paths.reserve(1 + extra_files.size());
        paths.push_back(model_path);
        for (const auto& f : extra_files) {
            if (is_standalone_ple_gguf(f)) {
                auto_ple_files.push_back(f);
            } else {
                paths.push_back(f);
            }
        }
        model_t m = parse_model(paths);
        if (m.external_ple && ple_files.empty() && auto_ple_files.empty()) {
            g_route_b_last_error = "route B: model has stream_moe.external_ple=1 but no external PLE was supplied (pass --ple-file or include PLE in --expert-files)";
            std::fprintf(stderr, "%s\n", g_route_b_last_error.c_str());
            return nullptr;
        }
        pool->topo = std::make_unique<moe_model_topology_t>(build_topology(m, paths[0]));
        if (pool->topo->n_expert == 0) {
            std::fprintf(stderr, "route B: dense model - expert backend is a no-op\n");
            return nullptr;
        }
        // Remember every dense tensor's source segments so route B reads them
        // itself through the shared DIO engine (all models, not just v2-chunk
        // strips). The loader skips these tensors (docs/DEVICE_DENSE_CLOSURE.md
        // SS3.5 "route B owns loading"); we fill them via route_b_fill_dense.
        for (const auto& d : m.dense) pool->dense_srcs[d.name] = d.srcs;
        if (!g_shared_dio) {
            g_shared_dio = async_dio_engine::create(1024);
        }
        pool->dio = g_shared_dio;
        for (const auto& shard : pool->topo->shard_paths) {
            dio_file_t* f = g_shared_dio->open_file(shard);
            if (!f) {
                std::fprintf(stderr, "route B: cannot DIO-open shard %s\n", shard.c_str());
                return nullptr;
            }
            pool->shards.push_back(f);
        }

        // Parse "<device>:<MB>" pool specs. RAM -> scheduler bytes (bounded
        // residency, evict-managed). Every other device (Vulkan0, ...) gets a
        // reserved pool of slot-aligned whole-expert blocks, allocated HERE at
        // the same point as the RAM scheduler (never lazily at first compute).
        const size_t G = pool->topo->groups.size();
        std::vector<size_t> remaining(G);
        for (size_t i = 0; i < G; ++i) {
            const uint32_t per_layer = pool->topo->group_n_expert(static_cast<uint32_t>(i));
            remaining[i] = static_cast<size_t>(pool->topo->groups[i].layers.size()) * per_layer;
        }
        size_t pool_bytes = 0;
        bool ram_specified = false;
        std::vector<vram_spec_t> vspecs;
        for (const auto& spec : pools) {
            const size_t colon = spec.find(':');
            if (colon == std::string::npos) continue;
            const std::string dev = spec.substr(0, colon);
            const size_t mb = (size_t) std::strtoull(spec.c_str() + colon + 1, nullptr, 10);
            if (dev == "RAM" || dev == "CPU") {
                ram_specified = true;
                pool_bytes = mb * 1024ull * 1024ull;
                continue;
            }
            vspecs.push_back({dev, mb});
        }
        // Only auto-size RAM when no device pools were requested (or when
        // RAM:0 was passed with no device pools). When device pools exist and
        // RAM is omitted or RAM:0, keep pool_bytes = 0 so the slowest device
        // pool acts as the LLC with zero RAM expert slots committed.
        if (vspecs.empty() && pool_bytes == 0) {
            if (pool_full_when_zero) {
                pool_bytes = pool->topo->expert_total_bytes;
            } else {
                pool_bytes = get_available_ram_bytes() * 3 / 4;
            }
        }
        (void) ram_specified;

        // Real device allocations: one group plan per spec, in user-declared
        // cache tier priority order. We do NOT call ggml_backend_dev_init here
        // so llama_context owns the single ggml_backend_t per device (avoiding
        // duplicate CUDA streams/workspaces); moe_backend lazily initializes one
        // only if a pool device is not in llama_context's model.devices.
        for (const auto& vs : vspecs) {
            ggml_backend_dev_t vdev = ggml_backend_dev_by_name(vs.dev.c_str());
            if (!vdev) {
                std::fprintf(stderr, "route B: unknown pool device '%s' - ignoring\n", vs.dev.c_str());
                continue;
            }
            ggml_backend_buffer_type_t vbuft = ggml_backend_dev_buffer_type(vdev);
            if (!vbuft) {
                std::fprintf(stderr, "route B: device '%s' has no default buffer type - ignoring\n", vs.dev.c_str());
                continue;
            }
            pool->vram_devs.push_back(vdev);
            stream_moe_backend_bind_device_exec(
                static_cast<uint32_t>(pool->vram_devs.size()), vdev, vbuft, vbuft);
            const size_t budget = vs.mb * 1024ull * 1024ull;
            std::vector<size_t> plan;
            plan_device_slots(*pool->topo, budget, remaining, plan);
            size_t plan_bytes = 0, got_bytes = 0;
            std::string ginfo;
            for (size_t gi = 0; gi < G; ++gi) {
                if (!plan[gi]) continue;
                const size_t es = pool->topo->groups[gi].expert_size;
                plan_bytes += plan[gi] * es;
                const size_t got = vram_alloc_group(pool.get(), vs.dev, vdev, vbuft,
                                                    static_cast<uint32_t>(gi), plan[gi] * es, es);
                got_bytes += got;
                const size_t ns = got / es;
                remaining[gi] = ns >= remaining[gi] ? 0 : remaining[gi] - ns;
                ginfo += (ginfo.empty() ? "" : ",") + std::to_string(gi) + ":" + std::to_string(ns) + "/" + std::to_string(plan[gi]);
            }
            std::fprintf(stderr, "route B: device pool '%s' got %zu/%zu MB (planned %zu MB)%s\n",
                         vs.dev.c_str(), got_bytes / (1024 * 1024), vs.mb,
                         plan_bytes / (1024 * 1024), ginfo.empty() ? "" : (" groups:" + ginfo).c_str());
            if (got_bytes > 0) route_b_add_expert_pool_device(vs.dev.c_str());
        }

        // Hand the device regions to the scheduler so its slot space covers
        // the VRAM blocks too (device pool 1, 2, ... in the order the devices
        // were registered above).
        std::vector<vram_region_t> vregions;
        for (size_t si = 0; si < pool->vram_segs.size(); ++si) {
            const auto& seg = pool->vram_segs[si];
            int dev_idx = -1;
            for (size_t bi = 0; bi < pool->vram_devs.size(); ++bi) {
                if (pool->vram_devs[bi] == seg.vdev) { dev_idx = static_cast<int>(bi); break; }
            }
            if (dev_idx < 0) continue;
            vram_region_t r;
            r.pool = static_cast<uint32_t>(dev_idx) + 1;
            r.group = seg.group;
            void* host_map = stmoe_dev_buffer_host_ptr(seg.buf);
            if (host_map) {
                r.base = static_cast<uint8_t*>(host_map);
                r.host_mapped = true;
            } else if (stmoe_dev_dma_writer(stmoe_dev_kind_from_name(seg.dev.c_str())) != nullptr) {
                r.base = static_cast<uint8_t*>(stmoe_buffer_offset(seg.buf, 0));
                r.host_mapped = false;
            } else {
                std::fprintf(stderr, "route B: device pool '%s' has no host map and no DMA writer - region skipped, pool runs on RAM\n", seg.dev.c_str());
                continue;
            }
            r.n_slots = static_cast<uint32_t>(seg.n_slots);
            r.buf = seg.buf;
            r.dev_name = seg.dev;
            vregions.push_back(r);
        }

        pool->sched = std::make_unique<expert_scheduler>();
        if (!pool->sched->init(*pool->topo, *pool->dio, pool->shards, pool_bytes, vregions)) {
            std::fprintf(stderr, "route B: scheduler init failed\n");
            return nullptr;
        }
        // Page-lock persistent DMA staging / bounce rings once at init when
        // any CUDA pool is active so hot-path cudaMemcpyAsync makes zero
        // cudaHostRegister syscalls.
        bool has_cuda_pool = false;
        for (const auto& seg : pool->vram_segs) {
            if (stmoe_dev_kind_from_name(seg.dev.c_str()) == STMOE_DEV_CUDA) {
                has_cuda_pool = true;
                break;
            }
        }
        if (has_cuda_pool) {
            if (void* lp = pool->sched->load_pool_mem()) {
                if (stmoe_dev_host_register(lp, pool->sched->load_pool_size())) {
                    pool->pinned_host_ptrs.push_back(lp);
                }
            }
            if (void* mb = pool->sched->move_bounce_mem()) {
                if (stmoe_dev_host_register(mb, pool->sched->move_bounce_size())) {
                    pool->pinned_host_ptrs.push_back(mb);
                }
            }
            // Page-lock the RAM expert pool when safe so CUDA H2D/D2H transfers
            // bypass the 64 MiB bounce ring (zero host memcpy, 1x DRAM traffic).
            // Guard against over-pinning on low-RAM hosts; STREAM_MOE_PIN_RAM_POOL=0
            // disables, =1 forces attempt.
            if (void* rp = pool->sched->ram_pool_mem()) {
                const size_t rsz = pool->sched->ram_pool_size();
                const char* pin_env = std::getenv("STREAM_MOE_PIN_RAM_POOL");
                const bool explicit_off = (pin_env && pin_env[0] == '0');
                const bool explicit_on  = (pin_env && pin_env[0] == '1');
                if (rsz > 0 && !explicit_off) {
                    uint64_t phys_total = 0, phys_avail = 0;
                    stmoe_query_phys_ram_bytes(phys_total, phys_avail);
                    constexpr uint64_t kHeadroom = 4ull * 1024ull * 1024ull * 1024ull;
                    const bool within_budget = (phys_total > 0) &&
                        (static_cast<uint64_t>(rsz) <= phys_total / 2ull) &&
                        (phys_avail == 0 || phys_avail > static_cast<uint64_t>(rsz) + kHeadroom);
                    if (explicit_on || within_budget) {
                        const auto t0 = std::chrono::steady_clock::now();
                        if (stmoe_dev_host_register(rp, rsz)) {
                            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0).count();
                            pool->pinned_host_ptrs.push_back(rp);
                            pool->sched->set_ram_pool_pinned(true);
                            std::fprintf(stderr, "route B: pinned RAM expert pool (%.1f MiB) in %lld ms\n",
                                         static_cast<double>(rsz) / (1024.0 * 1024.0),
                                         static_cast<long long>(ms));
                        } else {
                            std::fprintf(stderr, "route B: RAM expert pool pin failed (%.1f MiB); falling back to bounce ring\n",
                                         static_cast<double>(rsz) / (1024.0 * 1024.0));
                        }
                    } else {
                        std::fprintf(stderr, "route B: skipping RAM expert pool pin (%.1f MiB exceeds safe budget of %.1f GiB phys / %.1f GiB avail; set STREAM_MOE_PIN_RAM_POOL=1 to override)\n",
                                     static_cast<double>(rsz) / (1024.0 * 1024.0),
                                     static_cast<double>(phys_total) / (1024.0 * 1024.0 * 1024.0),
                                     static_cast<double>(phys_avail) / (1024.0 * 1024.0 * 1024.0));
                    }
                }
            }
        }
        // Register each device pool's DMA callbacks with the scheduler.
        for (const auto& seg : pool->vram_segs) {
            int dev_idx = -1;
            for (size_t bi = 0; bi < pool->vram_devs.size(); ++bi) {
                if (pool->vram_devs[bi] == seg.vdev) { dev_idx = static_cast<int>(bi); break; }
            }
            if (dev_idx < 0) continue;
            const uint32_t pid = static_cast<uint32_t>(dev_idx) + 1;
            const stmoe_dev_kind dev_kind = stmoe_dev_kind_from_name(seg.dev.c_str());
            const bool host_mapped = stmoe_dev_buffer_host_ptr(seg.buf) != nullptr;
            stmoe_dev_dma_read_fn_t dma_read = stmoe_dev_dma_reader(dev_kind);
            stmoe_dev_dma_write_fn_t dma_write = stmoe_dev_dma_writer(dev_kind);
            stmoe_dev_dma_wait_fn_t dma_wait = stmoe_dev_dma_waiter(dev_kind);
            stmoe_dev_dma_poll_fn_t dma_poll = stmoe_dev_dma_poller(dev_kind);
            if (dma_read) pool->sched->set_pool_dma_read(pid, dma_read);
            if (dma_write) pool->sched->set_pool_dma_write(pid, dma_write);
            if (dma_wait) pool->sched->set_pool_dma_wait(pid, dma_wait);
            if (dma_poll) pool->sched->set_pool_dma_poll(pid, dma_poll);
            pool->sched->set_pool_dma_d2d_batch(pid, [](const expert_scheduler::pool_d2d_copy_t* copies, size_t n) -> bool {
                if (!copies || n == 0) return true;
                std::vector<stmoe_dev_d2d_copy_t> dev_copies(n);
                for (size_t i = 0; i < n; ++i) {
                    dev_copies[i].dev_buf = copies[i].dev_buf;
                    dev_copies[i].src_off = copies[i].src_off;
                    dev_copies[i].dst_off = copies[i].dst_off;
                    dev_copies[i].bytes   = copies[i].bytes;
                }
                return stmoe_dev_dma_d2d_batch(dev_copies.data(), dev_copies.size());
            });
            if (!dma_read && !host_mapped) {
                std::fprintf(stderr, "route B: no DMA reader for non-host-mapped device pool '%s' (pool %u) - v2r has no fallback\n",
                             seg.dev.c_str(), pid);
            } else if (!dma_read) {
                std::fprintf(stderr, "route B: no DMA reader for device pool '%s' (pool %u) - v2r falls back to host map\n",
                             seg.dev.c_str(), pid);
            }
        }
        pool->sched->set_warmup_enabled(warmup);
        pool->sync_preload = preload && warmup;
        pool->sched->start();

        stream_moe_backend_bind_scheduler(pool->buft, pool->sched.get());
        stream_moe_backend_set_threads(threads);

        // Exclude 1D per-layer norm vectors whose name contains "_exps" (e.g. arctic
        // blk.i.ffn_norm_exps.weight) from the 3D routed expert pool override.
        pool->overrides.push_back({ "^(?!.*_norm_exps\\.weight$).*_exps\\.weight$", pool->buft });
        // Resolve external PLE source: explicit --ple-file takes precedence over
        // standalone PLE GGUFs auto-detected inside --expert-files.
        std::vector<std::string> resolved_ple_files;
        if (!ple_files.empty()) {
            resolved_ple_files = ple_files;
            if (!auto_ple_files.empty()) {
                std::fprintf(stderr, "route B: both --ple-file and PLE in --expert-files given; using --ple-file\n");
            }
        } else if (!auto_ple_files.empty()) {
            resolved_ple_files = auto_ple_files;
        }

        const bool has_ext_ple_files = !resolved_ple_files.empty();
        if (m.external_ple && !has_ext_ple_files) {
            g_route_b_last_error = "route B: model has stream_moe.external_ple=1 but no external PLE was supplied (pass --ple-file or include PLE in --expert-files)";
            std::fprintf(stderr, "%s\n", g_route_b_last_error.c_str());
            return nullptr;
        }

        const bool want_ple = (ple_cache_spec && *ple_cache_spec) || has_ext_ple_files || m.external_ple;
        if (want_ple) {
            size_t ple_bytes = 2048ull * 1024ull * 1024ull;
            bool ple_enabled = true;
            if (ple_cache_spec && *ple_cache_spec) {
                std::string ple_err;
                if (!parse_ple_cache_spec(ple_cache_spec, ple_bytes, ple_enabled, ple_err)) {
                    std::fprintf(stderr, "route B: %s\n", ple_err.c_str());
                    return nullptr;
                }
                if (!ple_enabled && (has_ext_ple_files || m.external_ple)) {
                    std::fprintf(stderr, "route B: external PLE requires --ple-cache enabled\n");
                    return nullptr;
                }
            } else {
                std::fprintf(stderr, "route B: external PLE active without --ple-cache; defaulting to RAM:2048\n");
            }
            if (ple_enabled) {
                const dense_tensor_t* ple_dt = nullptr;
                for (const auto& dt : m.dense) {
                    if (dt.name == "per_layer_token_embd.weight") { ple_dt = &dt; break; }
                }
                if ((!ple_dt || ple_dt->ne[0] <= 0 || ple_dt->ne[1] <= 0) && !has_ext_ple_files) {
                    std::fprintf(stderr, "route B: --ple-cache ignored (model has no per_layer_token_embd.weight)\n");
                } else {
                    ple_cache_config_t pcfg;
                    pcfg.budget_bytes = ple_bytes;
                    if (has_ext_ple_files) {
                        external_ple_t ext = parse_external_ple(resolved_ple_files);
                        if (ext.ne[0] <= 0 || ext.ne[1] <= 0) {
                            g_route_b_last_error = "route B: external PLE has invalid shape";
                            std::fprintf(stderr, "%s\n", g_route_b_last_error.c_str());
                            return nullptr;
                        }
                        if (ple_dt && ple_dt->ne[0] > 0 && ple_dt->ne[1] > 0) {
                            if (ext.ne[0] != ple_dt->ne[0] || ext.ne[1] != ple_dt->ne[1]) {
                                g_route_b_last_error = "route B: external PLE shape mismatch";
                                std::fprintf(stderr, "route B: external PLE shape mismatch: got [%lld, %lld], model expects [%lld, %lld]\n",
                                             (long long)ext.ne[0], (long long)ext.ne[1],
                                             (long long)ple_dt->ne[0], (long long)ple_dt->ne[1]);
                                return nullptr;
                            }
                            if (ext.type != ple_dt->type) {
                                std::fprintf(stderr, "route B: external PLE type override: %s (model header: %s)\n",
                                             ggml_type_name(static_cast<ggml_type>(ext.type)),
                                             ggml_type_name(static_cast<ggml_type>(ple_dt->type)));
                            }
                        }
                        pcfg.n_rows      = static_cast<uint64_t>(ext.ne[1]);
                        pcfg.ne0         = ext.ne[0];
                        pcfg.type        = static_cast<ggml_type>(ext.type);
                        pcfg.row_bytes   = ggml_row_size(pcfg.type, pcfg.ne0);
                        pcfg.srcs        = std::move(ext.srcs);
                        pcfg.shard_paths = std::move(ext.shard_paths);
                        std::fprintf(stderr, "route B: bound external PLE (%zu shard(s), %s, %llu rows)\n",
                                     pcfg.shard_paths.size(), ggml_type_name(pcfg.type),
                                     (unsigned long long)pcfg.n_rows);
                    } else if (!ple_dt->srcs.empty()) {
                        pcfg.n_rows      = static_cast<uint64_t>(ple_dt->ne[1]);
                        pcfg.ne0         = ple_dt->ne[0];
                        pcfg.type        = static_cast<ggml_type>(ple_dt->type);
                        pcfg.row_bytes   = ggml_row_size(pcfg.type, pcfg.ne0);
                        pcfg.srcs        = ple_dt->srcs;
                        pcfg.shard_paths = m.files;
                    } else {
                        std::fprintf(stderr, "route B: per_layer_token_embd.weight has no source segments\n");
                        return nullptr;
                    }
                    pool->ple = std::make_unique<ple_cache>();
                    if (!pool->ple->init(pcfg)) {
                        std::fprintf(stderr, "route B: PLE cache init failed\n");
                        return nullptr;
                    }
                    pool->ple_buft = stream_moe_create_ple_buft();
                    if (!pool->ple_buft) {
                        std::fprintf(stderr, "route B: PLE buft unavailable\n");
                        return nullptr;
                    }
                    stream_moe_backend_bind_ple_cache(pool->ple_buft, pool->ple.get());
                    pool->dense_srcs.erase("per_layer_token_embd.weight");
                    pool->overrides.push_back({ "^per_layer_token_embd\\.weight$", pool->ple_buft });
                }
            }
        }
        const uint32_t n_layers = std::max<uint32_t>(1u, pool->topo->n_layer);
        std::vector<std::pair<ggml_backend_buffer_type_t, std::vector<uint32_t>>> c1_gpu_groups;
        bool any_c1_host = false;
        bool c1_uniform  = true;
        ggml_backend_buffer_type_t first_c1 = nullptr;
        ggml_backend_buffer_type_t head     = nullptr;
        ggml_backend_buffer_type_t embd     = nullptr;
        if (dense_placement && *dense_placement) {
            auto dev_buft = [](const char * dn) -> ggml_backend_buffer_type_t {
                if (!dn || !*dn || std::strcmp(dn, "CPU") == 0) return nullptr;
                ggml_backend_dev_t d = ggml_backend_dev_by_name(dn);
                return d ? ggml_backend_dev_buffer_type(d) : nullptr;
            };
            for (uint32_t il = 0; il < n_layers; ++il) {
                ggml_backend_buffer_type_t lb = dev_buft(
                    route_b_dense_device(dense_placement, static_cast<int>(il), static_cast<int>(n_layers)));
                if (il == 0) first_c1 = lb;
                else if (lb != first_c1) c1_uniform = false;
                if (!lb) {
                    any_c1_host = true;
                } else {
                    bool found = false;
                    for (auto& g : c1_gpu_groups) {
                        if (g.first == lb) {
                            g.second.push_back(il);
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        c1_gpu_groups.push_back({ lb, { il } });
                    }
                }
            }
            head = dev_buft(route_b_dense_device(dense_placement, static_cast<int>(n_layers), static_cast<int>(n_layers)));
            embd = dev_buft(route_b_embd_device(dense_placement));
        } else {
            any_c1_host = true;
        }
        const bool need_dense_buft = pool->topo->incomplete && (any_c1_host || !head || !embd);
        if (need_dense_buft) {
            // v2/v3-chunk fallback for dense tensors remaining on host/RAM:
            // route them to dense_buft so llama.cpp skips its tensor_info read
            // and route_b fills them from dense.srcs after load.
            pool->dense_buft = stream_moe_create_dense_buft();
            if (!pool->dense_buft) {
                std::fprintf(stderr, "route B: dense buft unavailable\n");
                return nullptr;
            }
        }
        if (dense_placement && *dense_placement) {
            // Take over dense tensors via overrides when C1/C2 are uniform, or
            // per-device regexes when C1 is split across layers (Phase 1b).
            // On single-file models with split EMBD != HEAD, omit the broad
            // "^(?!blk\.)" override so llama-model.cpp's dev_input / dev_output
            // split handles both untied and TENSOR_DUPLICATED tied embeddings cleanly.
            if (c1_uniform) {
                if (!c1_gpu_groups.empty()) {
                    pool->overrides.push_back({ "^blk\\.", c1_gpu_groups[0].first });
                }
            } else {
                for (const auto& g : c1_gpu_groups) {
                    std::string pat = "^blk\\.(";
                    for (size_t i = 0; i < g.second.size(); ++i) {
                        if (i > 0) pat.push_back('|');
                        pat += std::to_string(g.second[i]);
                    }
                    pat += ")\\.";
                    pool->override_patterns.push_back(std::move(pat));
                    pool->overrides.push_back({ pool->override_patterns.back().c_str(), g.first });
                }
            }
            if (embd == head) {
                if (head) pool->overrides.push_back({ "^(?!blk\\.)", head });
            } else if (pool->topo->incomplete) {
                pool->overrides.push_back({ "^token_embd\\.", embd ? embd : pool->dense_buft });
                if (head) pool->overrides.push_back({ "^(?!blk\\.)", head });
            }
        }
        if (need_dense_buft) {
            pool->overrides.push_back({ "^(?!.*_exps\\.weight$)|.*_norm_exps\\.weight$", pool->dense_buft });
        }
        pool->overrides.push_back({ nullptr, nullptr });

        std::fprintf(stderr, "route B: expert pool active (model '%s'), %.1f GB cap, %u slots%s\n",
                     model_path, (pool_bytes / (1024.0 * 1024.0 * 1024.0)), pool->sched->num_slots(),
                     pool->topo->incomplete ? ", v2-chunk dense takeover" : "");

        g_pools.push_back(std::move(pool));
        return g_pools.back()->overrides.data();
    } catch (const std::exception& e) {
        g_route_b_last_error = std::string("route B: setup failed: ") + e.what();
        std::fprintf(stderr, "%s\n", g_route_b_last_error.c_str());
        return nullptr;
    }
}

LLAMA_API bool route_b_flex_kv_override(const char* model_path, llama_model_kv_override* out_override) {
    if (!model_path || !out_override) return false;
    for (const auto& p : g_pools) {
        if (p->model_path != model_path || !p->topo) continue;
        const auto& topo = *p->topo;
        if (topo.n_expert == 0 || topo.n_expert_used == 0 || topo.arch_name.empty()) return false;
        const int32_t k_train = static_cast<int32_t>(topo.n_expert_used);
        const int32_t k_req = moe_flex_required_k(k_train);
        if (k_req <= k_train) return false;
        // Upstream ggml-cuda mmid.cu only specializes {2, 4, 6, 8, 10, 16, 32}; its generic <0>
        // fallback corrupts prefill mul_mat_id output (e.g. k=7,9,11,12,14). Round up to the
        // smallest specialized value >= k_req (clamped to n_expert) so CUDA prefill stays safe.
        int32_t k_safe = k_req;
        static constexpr int32_t kMmidSpecialized[] = { 2, 4, 6, 8, 10, 16, 32 };
        for (int32_t sk : kMmidSpecialized) {
            if (sk >= k_req) { k_safe = sk; break; }
        }
        const int32_t k_clamped = std::min<int32_t>(k_safe, static_cast<int32_t>(topo.n_expert));
        std::memset(out_override, 0, sizeof(*out_override));
        out_override->tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        std::snprintf(out_override->key, sizeof(out_override->key), "%s.expert_used_count", topo.arch_name.c_str());
        out_override->val_i64 = static_cast<int64_t>(k_clamped);
        std::fprintf(stderr, "route B: flex_route auto-override %s=%d (req=%d, model k_train=%d)\n",
                     out_override->key, k_clamped, k_req, k_train);
        return true;
    }
    return false;
}

LLAMA_API bool route_b_fill_dense(const char* tensor_name, ggml_tensor* t) {
    if (!tensor_name || !t) return false;
    const std::string name(tensor_name);
    const void* active_key = route_b_active_key();
    for (auto& p : g_pools) {
        if (!p->topo) continue;
        if (active_key && p->buft != active_key) continue;
        auto it = p->dense_srcs.find(name);
        if (it == p->dense_srcs.end()) continue; // expert / unknown: scheduler or default path
        std::vector<sub_tensor_req_t> reqs;
        reqs.reserve(it->second.size());
        for (const auto& s : it->second) {
            sub_tensor_req_t r;
            r.shard_idx = s.file;
            r.file_offset = s.off;
            r.byte_size = s.len;
            r.column = 0;
            r.col_off = s.in_off; // segment position inside the dense tensor
            reqs.push_back(r);
        }
        const expert_read_plan_t plan = build_expert_read_plan(reqs.data(), static_cast<uint32_t>(reqs.size()));
        // DIO requires a 4K-aligned staging buffer (std::vector is not).
        uint8_t* staging = nullptr;
        const size_t ssz = (plan.total_staging_size + 4095u) & ~size_t(4095u);
        if (ssz) {
            staging = static_cast<uint8_t*>(async_dio_engine::alloc_aligned(ssz));
            if (!staging) return false;
        }
        // Read into a host buffer, then upload to the tensor's backend: a device
        // tensor's data is a fake offset pointer, never write it on the host.
        std::vector<uint8_t> host(ggml_nbytes(t));
        uint8_t dummy = 0;
        if (!p->dense_dio) {
            p->dense_dio = async_dio_engine::create(64);
            if (!p->dense_dio) {
                if (staging) async_dio_engine::free_aligned(staging);
                return false;
            }
            for (const auto& shard : p->topo->shard_paths) {
                dio_file_t* f = p->dense_dio->open_file(shard);
                if (!f) {
                    if (staging) async_dio_engine::free_aligned(staging);
                    return false;
                }
                p->dense_shards.push_back(f);
            }
        }
        const bool ok = read_expert_sync(p->dense_dio.get(), p->dense_shards, plan,
                                         staging ? staging : &dummy, host.data());
        if (staging) async_dio_engine::free_aligned(staging);
        if (std::getenv("STREAM_MOE_DBG"))
            std::fprintf(stderr, "[fill_dense] %-40s nbytes=%zu ok=%d\n", name.c_str(), host.size(), (int) ok);
        if (!ok) return false;
        ggml_backend_tensor_set(t, host.data(), 0, host.size());
        return true;
    }
    return false;
}

LLAMA_API void route_b_arm_warmup(const void* key) {
    for (auto& p : g_pools) {
        if (!p->sched) continue;
        if (key && p->buft != key) continue;
        p->sched->arm_warmup();
        if (p->sync_preload) {
            p->sched->wait_warmup();
        }
    }
}

namespace {

// Case-insensitive equality of a token against a key of known length.
bool placement_key_eq(const char* a, const char* b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        char ca = a[i], cb = b[i];
        if (ca >= 'a' && ca <= 'z') ca = static_cast<char>(ca - 32);
        if (cb >= 'a' && cb <= 'z') cb = static_cast<char>(cb - 32);
        if (ca != cb) return false;
    }
    return true;
}

bool placement_key_is(const char* ks, const char* ke, const char* lit) {
    const size_t n = std::strlen(lit);
    return static_cast<size_t>(ke - ks) == n && placement_key_eq(ks, lit, n);
}

// Parse "L<a>" or "L<a>-<b>" (case-insensitive 'L', inclusive 0-based indices).
bool placement_parse_layer_range(const char* ks, const char* ke, int& lo, int& hi) {
    if (ke - ks < 2) return false;
    if (ks[0] != 'L' && ks[0] != 'l') return false;
    auto parse_uint = [](const char*& p, const char* end, int& val) -> bool {
        if (p >= end || *p < '0' || *p > '9') return false;
        int64_t acc = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            acc = acc * 10 + (*p - '0');
            if (acc > 100000) return false;
            ++p;
        }
        val = static_cast<int>(acc);
        return true;
    };
    const char* p = ks + 1;
    if (!parse_uint(p, ke, lo)) return false;
    if (p == ke) {
        hi = lo;
        return true;
    }
    if (*p != '-') return false;
    ++p;
    if (!parse_uint(p, ke, hi) || p != ke) return false;
    return lo <= hi;
}

template <typename Fn>
bool placement_for_each(const char* spec, Fn&& fn) {
    if (!spec) return true;
    const char* p = spec;
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == '\t') ++p;
        if (!*p) break;
        const char* end = std::strchr(p, ',');
        if (!end) end = p + std::strlen(p);
        const char* colon = p;
        while (colon < end && *colon != ':') ++colon;
        const char* ks = p;
        const char* ke = colon;
        while (ks < ke && (*ks == ' ' || *ks == '\t')) ++ks;
        while (ke > ks && (ke[-1] == ' ' || ke[-1] == '\t')) --ke;
        if (colon >= end || ks >= ke) {
            if (!fn(ks, ke, nullptr, nullptr)) return false;
        } else {
            const char* ds = colon + 1;
            const char* de = end;
            while (ds < de && (*ds == ' ' || *ds == '\t')) ++ds;
            while (de > ds && (de[-1] == ' ' || de[-1] == '\t')) --de;
            if (!fn(ks, ke, ds, de)) return false;
        }
        p = end;
    }
    return true;
}

// Parse one "KEY:VALUE" item out of "K1:V1,K2:V2,...". Returns false when the
// key is absent (out untouched). Last matching item wins.
bool placement_lookup(const char* spec, const char* key, std::string& out) {
    bool found = false;
    placement_for_each(spec, [&](const char* ks, const char* ke, const char* ds, const char* de) {
        if (ds && placement_key_is(ks, ke, key)) {
            out.assign(ds, de);
            found = true;
        }
        return true;
    });
    return found;
}

bool placement_is_host(const std::string& dev) {
    return dev.empty() || dev == "RAM" || dev == "ram" || dev == "CPU" || dev == "cpu";
}

} // namespace

LLAMA_API bool route_b_dense_placement_validate(const char* spec) {
    if (!spec || !*spec) return true;
    if (ggml_backend_reg_count() == 0) {
        ggml_backend_load_all();
    }
    bool ok = true;
    placement_for_each(spec, [&](const char* ks, const char* ke, const char* ds, const char* de) {
        if (!ds) {
            std::fprintf(stderr, "route B: --dense-placement malformed item '%.*s' (expected KEY:DEV)\n",
                         static_cast<int>(ke - ks), ks);
            ok = false;
            return false;
        }
        int lo = 0, hi = 0;
        const bool known =
            placement_key_is(ks, ke, "C1") || placement_key_is(ks, ke, "LAYER") ||
            placement_key_is(ks, ke, "C2") || placement_key_is(ks, ke, "GLOBAL") ||
            placement_key_is(ks, ke, "EMBD") ||
            placement_key_is(ks, ke, "HEAD") || placement_key_is(ks, ke, "OUTPUT") ||
            placement_key_is(ks, ke, "KV") ||
            placement_parse_layer_range(ks, ke, lo, hi);
        if (!known) {
            std::fprintf(stderr, "route B: --dense-placement unknown or invalid key '%.*s'\n",
                         static_cast<int>(ke - ks), ks);
            ok = false;
            return false;
        }
        std::string dev(ds, de);
        if (placement_is_host(dev)) return true;
        if (!ggml_backend_dev_by_name(dev.c_str())) {
            std::fprintf(stderr, "route B: --dense-placement device '%s' (key %.*s) not found\n",
                         dev.c_str(), static_cast<int>(ke - ks), ks);
            ok = false;
            return false;
        }
        return true;
    });
    return ok;
}

LLAMA_API bool route_b_dense_placement_uses_gpu(const char* spec) {
    if (!spec || !*spec) return false;
    bool uses = false;
    placement_for_each(spec, [&](const char* /*ks*/, const char* /*ke*/, const char* ds, const char* de) {
        if (ds && !placement_is_host(std::string(ds, de))) {
            uses = true;
            return false;
        }
        return true;
    });
    return uses;
}

LLAMA_API const char* route_b_dense_device(const char* spec, int il, int n_layer_all) {
    static thread_local std::string out;
    out.clear();
    const bool is_output = (il == n_layer_all);
    if (is_output) {
        if (!placement_lookup(spec, "HEAD", out) &&
            !placement_lookup(spec, "OUTPUT", out) &&
            !placement_lookup(spec, "C2", out)) {
            placement_lookup(spec, "GLOBAL", out);   // C2 alias
        }
    } else {
        std::string c1_def;
        std::string layer_ov;
        bool has_layer_ov = false;
        placement_for_each(spec, [&](const char* ks, const char* ke, const char* ds, const char* de) {
            if (!ds) return true;
            if (placement_key_is(ks, ke, "C1") || placement_key_is(ks, ke, "LAYER")) {
                c1_def.assign(ds, de);
            } else {
                int lo = 0, hi = 0;
                if (placement_parse_layer_range(ks, ke, lo, hi) && il >= lo && il <= hi) {
                    layer_ov.assign(ds, de);
                    has_layer_ov = true;
                }
            }
            return true;
        });
        out = has_layer_ov ? layer_ov : c1_def;
    }
    if (placement_is_host(out)) return "CPU";
    return out.c_str();
}

LLAMA_API const char* route_b_embd_device(const char* spec) {
    static thread_local std::string out;
    out.clear();
    if (!placement_lookup(spec, "EMBD", out) &&
        !placement_lookup(spec, "C2", out)) {
        placement_lookup(spec, "GLOBAL", out);       // C2 alias
    }
    if (placement_is_host(out)) return "CPU";
    return out.c_str();
}

LLAMA_API const char* route_b_kv_device(const char* spec, int il, int n_layer_all) {
    static thread_local std::string out;
    out.clear();
    if (spec && *spec && placement_lookup(spec, "KV", out)) {
        if (placement_is_host(out)) return "CPU";
        return out.c_str();
    }
    return route_b_dense_device(spec, il, n_layer_all);
}


size_t route_b_format_perf_delta(char* buf, size_t buf_sz) {
    if (!buf || buf_sz == 0) return 0;
    buf[0] = '\0';
    if (g_pools.empty()) return 0;

    uint64_t lookups = 0, hits = 0, misses = 0, pref_iss = 0, pref_hits = 0;
    uint64_t stalls = 0, stall_ns = 0;
    uint64_t pool_hits[8] = { 0 };
    uint32_t max_pools = 1;
    std::string pool_names[8];
    pool_names[0] = "RAM";

    uint64_t pref_waste = 0;
    double ssd_base_ms = 0.0, ssd_cur_ms = 0.0, ssd_bw = 0.0;
    uint32_t ssd_cap = 0, ssd_hor = 0;
    for (const auto& mp : g_pools) {
        if (!mp->sched) continue;
        const auto& sc = *mp->sched;
        lookups   += sc.total_lookups();
        hits      += sc.ram_hits();
        misses    += sc.disk_misses();
        pref_iss  += sc.prefetch_issued();
        pref_hits += sc.prefetch_hits();
        pref_waste += sc.prefetch_wasted();
        stalls    += sc.pin_stalls();
        stall_ns  += sc.pin_stall_ns();
        if (sc.ssd_lat_cur_ns() > 0.0 && ssd_cur_ms == 0.0) {
            ssd_base_ms = sc.ssd_lat_base_ns() / 1e6;
            ssd_cur_ms  = sc.ssd_lat_cur_ns() / 1e6;
            ssd_bw      = sc.ssd_bw_gbps();
            ssd_cap     = sc.ssd_pf_cap();
            ssd_hor     = sc.ssd_pf_horizon();
        }
        uint32_t np = std::min<uint32_t>(sc.n_pools(), 8);
        if (np > max_pools) max_pools = np;
        for (uint32_t p = 0; p < np; ++p) {
            pool_hits[p] += sc.pool_hits(p);
            if (p > 0 && pool_names[p].empty()) {
                device_exec_ctx_t* dv = stream_moe_backend_device_exec(p);
                if (dv && dv->dev) pool_names[p] = ggml_backend_dev_name(dv->dev);
                else pool_names[p] = "DEV" + std::to_string(p);
            }
        }
    }
    uint64_t ple_look = 0, ple_hit = 0, ple_miss = 0, ple_reads = 0, ple_bytes = 0, ple_ns = 0;
    uint64_t ple_used = 0, ple_cap = 0, ple_alloc = 0, ple_budget = 0;
    for (const auto& mp : g_pools) {
        if (!mp->ple) continue;
        const ple_cache_stats_t ps = mp->ple->stats();
        ple_look  += ps.total_lookups;
        ple_hit   += ps.cache_hits;
        ple_miss  += ps.cache_misses;
        ple_reads += ps.dio_reads;
        ple_bytes += ps.dio_bytes;
        ple_ns    += ps.dio_ns;
        ple_used   += ps.slots_used;
        ple_cap    += ps.slots_cap;
        ple_alloc  += ps.allocated_bytes;
        ple_budget += ps.budget_bytes;
    }
    uint64_t layers = 0, rounds = 0, dev_r = 0, cpu_r = 0;
    stream_moe_exec_perf_snapshot(&layers, &rounds, &dev_r, &cpu_r);

    struct prev_t {
        uint64_t lookups = 0, hits = 0, misses = 0, pref_iss = 0, pref_hits = 0;
        uint64_t stalls = 0, stall_ns = 0;
        uint64_t pool_hits[8] = { 0 };
        uint64_t layers = 0, rounds = 0, dev_r = 0, cpu_r = 0;
        uint64_t ple_look = 0, ple_hit = 0, ple_miss = 0, ple_reads = 0, ple_bytes = 0, ple_ns = 0;
    };
    static prev_t prev;

    const uint64_t d_look = lookups - prev.lookups;
    const uint64_t d_hit  = hits - prev.hits;
    const uint64_t d_miss = misses - prev.misses;
    const uint64_t d_piss = pref_iss - prev.pref_iss;
    const uint64_t d_phit = pref_hits - prev.pref_hits;
    const uint64_t d_stl  = stalls - prev.stalls;
    const uint64_t d_sns  = stall_ns - prev.stall_ns;
    const uint64_t d_lay  = layers - prev.layers;
    const uint64_t d_rnd  = rounds - prev.rounds;
    const uint64_t d_devr = dev_r - prev.dev_r;
    const uint64_t d_cpur = cpu_r - prev.cpu_r;
    uint64_t d_ph[8] = { 0 };
    for (uint32_t p = 0; p < 8; ++p) {
        d_ph[p] = pool_hits[p] - prev.pool_hits[p];
        prev.pool_hits[p] = pool_hits[p];
    }
    prev.lookups = lookups; prev.hits = hits; prev.misses = misses;
    prev.pref_iss = pref_iss; prev.pref_hits = pref_hits;
    prev.stalls = stalls; prev.stall_ns = stall_ns;
    prev.layers = layers; prev.rounds = rounds; prev.dev_r = dev_r; prev.cpu_r = cpu_r;
    const uint64_t d_plook  = ple_look  - prev.ple_look;
    const uint64_t d_phit2  = ple_hit   - prev.ple_hit;
    const uint64_t d_pmiss  = ple_miss  - prev.ple_miss;
    const uint64_t d_preads = ple_reads - prev.ple_reads;
    const uint64_t d_pbytes = ple_bytes - prev.ple_bytes;
    const uint64_t d_pns    = ple_ns    - prev.ple_ns;
    prev.ple_look = ple_look; prev.ple_hit = ple_hit; prev.ple_miss = ple_miss;
    prev.ple_reads = ple_reads; prev.ple_bytes = ple_bytes; prev.ple_ns = ple_ns;

    if (d_look == 0 && d_plook == 0) return 0;

    std::string pool_str;
    for (uint32_t p = 0; p < max_pools; ++p) {
        if (!pool_str.empty()) pool_str += ", ";
        const double pct = 100.0 * static_cast<double>(d_ph[p]) / static_cast<double>(d_look);
        const char* nm = pool_names[p].empty() ? (p == 0 ? "RAM" : "DEV") : pool_names[p].c_str();
        char item[64];
        std::snprintf(item, sizeof(item), "%s:%.1f%%(%llu)", nm, pct, static_cast<unsigned long long>(d_ph[p]));
        pool_str += item;
    }
    const double hit_pct  = 100.0 * static_cast<double>(d_hit) / static_cast<double>(d_look);
    const double pref_pct = d_piss > 0 ? (100.0 * static_cast<double>(d_phit) / static_cast<double>(d_piss)) : 0.0;
    const double stall_ms = static_cast<double>(d_sns) / 1e6;
    const double r_per_l  = d_lay > 0 ? (static_cast<double>(d_rnd) / static_cast<double>(d_lay)) : 0.0;

    int w = std::snprintf(
        buf, buf_sz,
        "stream_moe: pin=%llu/%llu (%.1f%%) [%s] miss=%llu pref=%llu/%llu (%.1f%%, waste=%llu) stall=%llu (%.1f ms) ssd=%.1f/%.1fms(%.2fGB/s,cap=%u,D=%u) rounds=%llu/%llu (%.2f/L, dev=%llu cpu=%llu)",
        static_cast<unsigned long long>(d_hit),
        static_cast<unsigned long long>(d_look),
        hit_pct,
        pool_str.c_str(),
        static_cast<unsigned long long>(d_miss),
        static_cast<unsigned long long>(d_phit),
        static_cast<unsigned long long>(d_piss),
        pref_pct,
        static_cast<unsigned long long>(pref_waste),
        static_cast<unsigned long long>(d_stl),
        stall_ms,
        ssd_base_ms,
        ssd_cur_ms,
        ssd_bw,
        ssd_cap,
        ssd_hor,
        static_cast<unsigned long long>(d_rnd),
        static_cast<unsigned long long>(d_lay),
        r_per_l,
        static_cast<unsigned long long>(d_devr),
        static_cast<unsigned long long>(d_cpur));
    size_t used = (w > 0) ? static_cast<size_t>(std::min<int>(w, static_cast<int>(buf_sz - 1))) : 0;
    static uint64_t prev_pscratch = 0;
    uint64_t tot_pscratch = 0;
    for (const auto& mp : g_pools) {
        if (mp && mp->sched) tot_pscratch += mp->sched->prefill_scratch_experts();
    }
    const uint64_t d_pscratch = (tot_pscratch >= prev_pscratch) ? (tot_pscratch - prev_pscratch) : tot_pscratch;
    prev_pscratch = tot_pscratch;
    if (d_pscratch > 0 && used + 1 < buf_sz) {
        int wp = std::snprintf(buf + used, buf_sz - used, " pscratch=%llu",
                               static_cast<unsigned long long>(d_pscratch));
        if (wp > 0) used = std::min(buf_sz - 1, used + static_cast<size_t>(wp));
    }
    if (d_plook > 0 && used + 1 < buf_sz) {
        const double ph_pct = 100.0 * static_cast<double>(d_phit2) / static_cast<double>(d_plook);
        const double p_mb   = static_cast<double>(d_pbytes) / (1024.0 * 1024.0);
        const double p_ms   = static_cast<double>(d_pns) / 1e6;
        int pw = (ple_budget == 0)
            ? std::snprintf(
                buf + used, buf_sz - used,
                " | ple: direct rows=%llu dio=%llu (%.2fMB, %.1fms)",
                static_cast<unsigned long long>(d_plook),
                static_cast<unsigned long long>(d_preads),
                p_mb, p_ms)
            : std::snprintf(
                buf + used, buf_sz - used,
                " | ple: hits=%.1f%% (%llu/%llu) miss=%llu dio=%llu (%.2fMB, %.1fms) fill=%llu/%llu (%.1f/%.0fMB)",
                ph_pct,
                static_cast<unsigned long long>(d_phit2),
                static_cast<unsigned long long>(d_plook),
                static_cast<unsigned long long>(d_pmiss),
                static_cast<unsigned long long>(d_preads),
                p_mb, p_ms,
                static_cast<unsigned long long>(ple_used),
                static_cast<unsigned long long>(ple_cap),
                static_cast<double>(ple_alloc) / (1024.0 * 1024.0),
                static_cast<double>(ple_budget) / (1024.0 * 1024.0));
        if (pw > 0) used = std::min(buf_sz - 1, used + static_cast<size_t>(pw));
    }
    return used;
}

} // namespace stream_moe
