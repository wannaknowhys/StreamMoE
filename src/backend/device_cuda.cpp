// CUDA backend ops for the device interface (Phase 2, hardened).
// Compiled only when GGML_CUDA=ON (see src/cmake/stmoe_routeb_sources.cmake).
// Plain .cpp linked against cudart; no .cu file is needed because this file
// only calls the CUDA runtime API (no kernels).
//
// Zero-syscall hot path:
//   1. Persistent host buffers (scheduler load_pool_ and move_bounce_) are
//      page-locked once at init via stmoe_dev_cuda_host_register. Transfers
//      targeting already-pinned memory enqueue cudaMemcpyAsync directly with
//      zero cudaHostRegister / cudaHostUnregister overhead.
//   2. Unpinned transfers <= kBounceCap/2 use a single preallocated portable
//      pinned bounce ring (64 MiB) + preallocated pooled cudaEvent_t tokens
//      per device (zero cudaEventCreate / new / delete on the hot path).
//   3. Enqueue functions never call cudaStreamSynchronize / cudaDeviceSynchronize
//      on the happy path; completion is observed via cudaEventQuery (poll) or
//      cudaEventSynchronize (wait).

#include "backend/device_iface.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace stream_moe {

namespace {

constexpr size_t kBounceCap = 64u * 1024u * 1024u;
constexpr size_t kBounceAlign = 128u;
constexpr size_t kMaxTokensPerDev = 128u;

// Sentinel token meaning "enqueue failed". poll() returns true so callers do
// not hang; wait() returns false so callers fail the transfer instead of
// marking stale slots READY.
uint8_t g_cuda_dma_failed_sentinel = 0;

struct cuda_dma_token {
    cudaEvent_t event = nullptr;
    int         device = -1;
    uint64_t    gen = 0;
    uint32_t    waiters = 0;
    bool        in_use = false;
    bool        uses_bounce = false;
    bool        bounce_freed = true;
    size_t      bounce_off = 0;
    size_t      bounce_alloc_bytes = 0;
    void*       dtoh_dst = nullptr;
    size_t      copy_bytes = 0;
};

struct cuda_dev_state {
    int device = -1;
    cudaStream_t stream = nullptr;
    std::array<cuda_dma_token, kMaxTokensPerDev> tokens;
};

struct cuda_dma_pool_state {
    std::mutex mtx;
    std::unordered_map<int, std::unique_ptr<cuda_dev_state>> devs;

    uint64_t next_gen = 1;
    uint8_t* bounce_base = nullptr;
    bool     bounce_init_tried = false;
    size_t   ring_head = 0;
    size_t   ring_tail = 0;
    size_t   ring_used = 0;
    std::deque<cuda_dma_token*> bounce_fifo;
};

// Intentionally process-lifetime (allocated once, reclaimed by OS on exit) to
// avoid Windows loader-lock / cudart teardown deadlocks in static destructors.
cuda_dma_pool_state& dma_pool() {
    static cuda_dma_pool_state* s = new cuda_dma_pool_state();
    return *s;
}

int cuda_device_of_ptr(const void* ptr) {
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
        cudaGetLastError();
        return -1;
    }
    return attr.device;
}

bool host_ptr_is_pinned(const void* ptr) {
    cudaPointerAttributes attr;
    const cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return attr.type == cudaMemoryTypeHost;
}

cuda_dev_state* get_or_init_dev_locked(cuda_dma_pool_state& pool, int device) {
    auto it = pool.devs.find(device);
    if (it != pool.devs.end()) return it->second.get();

    auto st = std::make_unique<cuda_dev_state>();
    st->device = device;
    if (cudaStreamCreateWithFlags(&st->stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "[stream_moe/cuda] cudaStreamCreateWithFlags failed for device %d: %s\n",
                     device, cudaGetErrorString(cudaGetLastError()));
        return nullptr;
    }
    for (auto& tok : st->tokens) {
        tok.device = device;
    }
    cuda_dev_state* raw = st.get();
    pool.devs.emplace(device, std::move(st));
    return raw;
}

cuda_dma_token* acquire_token_locked(cuda_dma_pool_state& pool, cuda_dev_state* dst) {
    for (auto& tok : dst->tokens) {
        if (!tok.in_use && tok.waiters == 0) {
            if (!tok.event) {
                if (cudaEventCreateWithFlags(&tok.event, cudaEventDisableTiming) != cudaSuccess) {
                    std::fprintf(stderr, "[stream_moe/cuda] cudaEventCreateWithFlags failed: %s\n",
                                 cudaGetErrorString(cudaGetLastError()));
                    return nullptr;
                }
            }
            tok.in_use = true;
            tok.gen = pool.next_gen++;
            tok.uses_bounce = false;
            tok.bounce_freed = true;
            tok.bounce_off = 0;
            tok.bounce_alloc_bytes = 0;
            tok.dtoh_dst = nullptr;
            tok.copy_bytes = 0;
            return &tok;
        }
    }
    return nullptr;
}

bool ensure_bounce_locked(cuda_dma_pool_state& pool) {
    if (pool.bounce_base) return true;
    if (pool.bounce_init_tried) return false;
    pool.bounce_init_tried = true;
    const cudaError_t err = cudaHostAlloc(reinterpret_cast<void**>(&pool.bounce_base),
                                          kBounceCap, cudaHostAllocPortable);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[stream_moe/cuda] cudaHostAlloc(%zu MiB) bounce ring failed: %s\n",
                     kBounceCap / (1024 * 1024), cudaGetErrorString(err));
        pool.bounce_base = nullptr;
        return false;
    }
    return true;
}

void advance_bounce_head_locked(cuda_dma_pool_state& pool) {
    while (!pool.bounce_fifo.empty()) {
        cuda_dma_token* front = pool.bounce_fifo.front();
        if (!front->bounce_freed) {
            // HtoD transfers can release their bounce slice as soon as the
            // GPU event signals; DtoH slices must wait until dma_wait copies
            // the bytes to dtoh_dst.
            if (front->dtoh_dst == nullptr && front->event &&
                cudaEventQuery(front->event) == cudaSuccess) {
                front->bounce_freed = true;
            } else {
                break;
            }
        }
        pool.ring_head = (pool.ring_head + front->bounce_alloc_bytes) % kBounceCap;
        pool.ring_used -= front->bounce_alloc_bytes;
        pool.bounce_fifo.pop_front();
    }
    if (pool.ring_used == 0) {
        pool.ring_head = 0;
        pool.ring_tail = 0;
    }
}

bool try_alloc_bounce_locked(cuda_dma_pool_state& pool, size_t aligned_len,
                             size_t& out_off, size_t& out_alloc_bytes) {
    advance_bounce_head_locked(pool);
    if (pool.ring_used == 0) {
        if (aligned_len > kBounceCap) return false;
        out_off = 0;
        out_alloc_bytes = aligned_len;
        pool.ring_head = 0;
        pool.ring_tail = aligned_len % kBounceCap;
        pool.ring_used = aligned_len;
        return true;
    }
    if (pool.ring_tail > pool.ring_head) {
        const size_t tail_avail = kBounceCap - pool.ring_tail;
        if (aligned_len <= tail_avail) {
            out_off = pool.ring_tail;
            out_alloc_bytes = aligned_len;
            pool.ring_tail = (pool.ring_tail + aligned_len) % kBounceCap;
            pool.ring_used += aligned_len;
            return true;
        }
        // Wrap to 0 if there is space before ring_head.
        if (aligned_len <= pool.ring_head) {
            out_off = 0;
            out_alloc_bytes = tail_avail + aligned_len;
            pool.ring_tail = aligned_len % kBounceCap;
            pool.ring_used += out_alloc_bytes;
            return true;
        }
        return false;
    }
    // ring_tail <= ring_head with ring_used > 0: free gap is [ring_tail, ring_head).
    const size_t gap = pool.ring_head - pool.ring_tail;
    if (aligned_len <= gap) {
        out_off = pool.ring_tail;
        out_alloc_bytes = aligned_len;
        pool.ring_tail += aligned_len;
        pool.ring_used += aligned_len;
        return true;
    }
    return false;
}

void* cuda_dma_enqueue(void* buffer, size_t off, void* host_ptr, size_t bytes, bool dtoh) {
    if (bytes == 0) return nullptr;
    if (!buffer || !host_ptr) {
        std::fprintf(stderr, "[stream_moe/cuda] DMA: null buffer/host_ptr\n");
        return &g_cuda_dma_failed_sentinel;
    }

    void* base = ggml_backend_buffer_get_base(static_cast<ggml_backend_buffer_t>(buffer));
    if (!base) {
        std::fprintf(stderr, "[stream_moe/cuda] DMA: null device base\n");
        return &g_cuda_dma_failed_sentinel;
    }
    void* dev_ptr = static_cast<uint8_t*>(base) + off;
    const int device = cuda_device_of_ptr(dev_ptr);
    if (device < 0) {
        std::fprintf(stderr, "[stream_moe/cuda] DMA: cannot resolve device for %p\n", dev_ptr);
        return &g_cuda_dma_failed_sentinel;
    }
    if (cudaSetDevice(device) != cudaSuccess) {
        std::fprintf(stderr, "[stream_moe/cuda] DMA: cudaSetDevice(%d) failed: %s\n",
                     device, cudaGetErrorString(cudaGetLastError()));
        return &g_cuda_dma_failed_sentinel;
    }

    auto sync_copy = [&]() -> void* {
        const cudaError_t err = dtoh ? cudaMemcpy(host_ptr, dev_ptr, bytes, cudaMemcpyDeviceToHost)
                                     : cudaMemcpy(dev_ptr, host_ptr, bytes, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[stream_moe/cuda] DMA sync fallback failed: %s\n",
                         cudaGetErrorString(err));
            return &g_cuda_dma_failed_sentinel;
        }
        return nullptr;
    };

    const bool is_pinned = host_ptr_is_pinned(host_ptr);
    cuda_dma_pool_state& pool = dma_pool();

    if (is_pinned) {
        std::lock_guard<std::mutex> lk(pool.mtx);
        cuda_dev_state* dst = get_or_init_dev_locked(pool, device);
        if (!dst) return sync_copy();
        cuda_dma_token* tok = acquire_token_locked(pool, dst);
        if (!tok) {
            std::fprintf(stderr, "[stream_moe/cuda] DMA token pool exhausted on device %d, using sync fallback\n", device);
            return sync_copy();
        }
        const cudaError_t err = dtoh
            ? cudaMemcpyAsync(host_ptr, dev_ptr, bytes, cudaMemcpyDeviceToHost, dst->stream)
            : cudaMemcpyAsync(dev_ptr, host_ptr, bytes, cudaMemcpyHostToDevice, dst->stream);
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[stream_moe/cuda] DMA cudaMemcpyAsync failed: %s\n", cudaGetErrorString(err));
            tok->in_use = false;
            return sync_copy();
        }
        if (cudaEventRecord(tok->event, dst->stream) != cudaSuccess) {
            std::fprintf(stderr, "[stream_moe/cuda] DMA cudaEventRecord failed: %s\n",
                         cudaGetErrorString(cudaGetLastError()));
            cudaStreamSynchronize(dst->stream);
            tok->in_use = false;
            return nullptr;
        }
        return static_cast<void*>(tok);
    }

    // Unpinned host memory: stage through the persistent 64 MiB pinned bounce
    // ring instead of calling cudaHostRegister/cudaHostUnregister per transfer.
    const size_t aligned_len = (bytes + kBounceAlign - 1u) & ~(kBounceAlign - 1u);
    if (aligned_len > kBounceCap / 2u) {
        std::fprintf(stderr, "[stream_moe/cuda] unpinned transfer %zu B exceeds bounce half-cap, using sync fallback\n", bytes);
        return sync_copy();
    }

    std::unique_lock<std::mutex> lk(pool.mtx);
    if (!ensure_bounce_locked(pool)) {
        lk.unlock();
        return sync_copy();
    }
    cuda_dev_state* dst = get_or_init_dev_locked(pool, device);
    if (!dst) {
        lk.unlock();
        return sync_copy();
    }

    cuda_dma_token* tok = acquire_token_locked(pool, dst);
    if (!tok) {
        lk.unlock();
        std::fprintf(stderr, "[stream_moe/cuda] DMA token pool exhausted on device %d, using sync fallback\n", device);
        return sync_copy();
    }

    size_t bounce_off = 0, bounce_alloc_bytes = 0;
    size_t prev_head = 0, prev_tail = 0, prev_used = 0;
    for (;;) {
        advance_bounce_head_locked(pool);
        prev_head = pool.ring_head;
        prev_tail = pool.ring_tail;
        prev_used = pool.ring_used;
        if (try_alloc_bounce_locked(pool, aligned_len, bounce_off, bounce_alloc_bytes)) {
            break;
        }
        // Reclaim oldest in-flight HtoD bounce entry if possible.
        if (pool.bounce_fifo.empty()) {
            tok->in_use = false;
            lk.unlock();
            return sync_copy();
        }
        cuda_dma_token* front = pool.bounce_fifo.front();
        if (front->dtoh_dst != nullptr) {
            // DtoH caller has not called wait() yet; avoid stealing its bounce data.
            tok->in_use = false;
            lk.unlock();
            return sync_copy();
        }
        const uint64_t front_gen = front->gen;
        ++front->waiters;
        cudaEvent_t ev = front->event;
        lk.unlock();
        cudaEventSynchronize(ev);
        lk.lock();
        --front->waiters;
        if (front->in_use && front->gen == front_gen) {
            front->bounce_freed = true;
        }
    }

    uint8_t* bounce_ptr = pool.bounce_base + bounce_off;
    tok->uses_bounce = true;
    tok->bounce_freed = false;
    tok->bounce_off = bounce_off;
    tok->bounce_alloc_bytes = bounce_alloc_bytes;
    tok->dtoh_dst = dtoh ? host_ptr : nullptr;
    tok->copy_bytes = bytes;
    pool.bounce_fifo.push_back(tok);

    if (!dtoh) {
        std::memcpy(bounce_ptr, host_ptr, bytes);
    }

    const cudaError_t err = dtoh
        ? cudaMemcpyAsync(bounce_ptr, dev_ptr, bytes, cudaMemcpyDeviceToHost, dst->stream)
        : cudaMemcpyAsync(dev_ptr, bounce_ptr, bytes, cudaMemcpyHostToDevice, dst->stream);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[stream_moe/cuda] DMA bounce cudaMemcpyAsync failed: %s\n", cudaGetErrorString(err));
        pool.bounce_fifo.pop_back();
        pool.ring_head = prev_head;
        pool.ring_tail = prev_tail;
        pool.ring_used = prev_used;
        tok->in_use = false;
        lk.unlock();
        return sync_copy();
    }
    if (cudaEventRecord(tok->event, dst->stream) != cudaSuccess) {
        std::fprintf(stderr, "[stream_moe/cuda] DMA bounce cudaEventRecord failed: %s\n",
                     cudaGetErrorString(cudaGetLastError()));
        cudaStreamSynchronize(dst->stream);
        if (dtoh) {
            std::memcpy(host_ptr, bounce_ptr, bytes);
        }
        pool.bounce_fifo.pop_back();
        pool.ring_head = prev_head;
        pool.ring_tail = prev_tail;
        pool.ring_used = prev_used;
        tok->in_use = false;
        return nullptr;
    }
    return static_cast<void*>(tok);
}

} // namespace

bool stmoe_dev_cuda_host_register(void* ptr, size_t bytes) {
    if (!ptr || bytes == 0) return true;
    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) {
        cudaGetLastError();
        return false;
    }
    const cudaError_t err = cudaHostRegister(ptr, bytes, cudaHostRegisterDefault);
    if (err == cudaSuccess || err == cudaErrorHostMemoryAlreadyRegistered) {
        if (err != cudaSuccess) cudaGetLastError();
        return true;
    }
    std::fprintf(stderr, "[stream_moe/cuda] cudaHostRegister(%p, %zu) failed: %s\n",
                 ptr, bytes, cudaGetErrorString(err));
    return false;
}

void stmoe_dev_cuda_host_unregister(void* ptr) {
    if (!ptr) return;
    const cudaError_t err = cudaHostUnregister(ptr);
    if (err != cudaSuccess && err != cudaErrorHostMemoryNotRegistered && err != cudaErrorCudartUnloading) {
        std::fprintf(stderr, "[stream_moe/cuda] cudaHostUnregister(%p) failed: %s\n",
                     ptr, cudaGetErrorString(err));
    } else if (err != cudaSuccess) {
        cudaGetLastError();
    }
}

void* stmoe_dev_cuda_buffer_host_ptr(ggml_backend_buffer_t /* buffer */) {
    // CUDA device memory has no host map.
    return nullptr;
}

void* stmoe_dev_cuda_dma_read(void* buffer, size_t off, void* dst, size_t bytes) {
    return cuda_dma_enqueue(buffer, off, dst, bytes, /* dtoh = */ true);
}

void* stmoe_dev_cuda_dma_write(void* buffer, size_t off, const void* src, size_t bytes) {
    return cuda_dma_enqueue(buffer, off, const_cast<void*>(src), bytes, /* dtoh = */ false);
}

bool stmoe_dev_cuda_dma_wait(stmoe_dev_dma_token_t token) {
    if (!token) return true;
    if (token == &g_cuda_dma_failed_sentinel) return false;
    cuda_dma_token* tok = static_cast<cuda_dma_token*>(token);
    const cudaError_t err = cudaEventSynchronize(tok->event);

    cuda_dma_pool_state& pool = dma_pool();
    std::lock_guard<std::mutex> lk(pool.mtx);
    if (err == cudaSuccess && tok->uses_bounce && tok->dtoh_dst != nullptr && pool.bounce_base) {
        std::memcpy(tok->dtoh_dst, pool.bounce_base + tok->bounce_off, tok->copy_bytes);
    }
    tok->bounce_freed = true;
    tok->in_use = false;
    if (tok->uses_bounce) {
        advance_bounce_head_locked(pool);
    }
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[stream_moe/cuda] DMA wait failed: %s\n", cudaGetErrorString(err));
        return false;
    }
    return true;
}

bool stmoe_dev_cuda_dma_poll(stmoe_dev_dma_token_t token) {
    if (!token || token == &g_cuda_dma_failed_sentinel) return true;
    cuda_dma_token* tok = static_cast<cuda_dma_token*>(token);
    const cudaError_t err = cudaEventQuery(tok->event);
    if (err == cudaSuccess) return true;
    if (err == cudaErrorNotReady) return false;
    std::fprintf(stderr, "[stream_moe/cuda] DMA poll error: %s\n", cudaGetErrorString(err));
    return true;
}

} // namespace stream_moe
