// StreamMoE route-B extension: zero-syscall async CUDA DMA pool exported
// through ggml_backend_cuda_reg_get_proc_address(reg, "stmoe_backend_ext").
// Included at the route-B anchor in ggml-cuda.cu.
//
// Design:
//   1. Persistent host buffers (scheduler load_pool_ and move_bounce_) are
//      page-locked once at init via host_register -> cudaMemcpyAsync runs
//      directly without per-transfer cudaHostRegister / Unregister overhead.
//   2. Unpinned transfers <= kBounceCap/2 stage through a preallocated 64 MiB
//      portable pinned bounce ring + 128 pooled cudaEvent_t tokens per device
//      (with gen/waiters ABA guard), zero heap alloc or event creation hot path.
//   3. Enqueue never blocks on cudaStreamSynchronize / cudaDeviceSynchronize;
//      completion is observed via cudaEventQuery (poll) or cudaEventSynchronize
//      (wait).

#include "../../../src/backend/stmoe_backend_ext.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace {

constexpr size_t stmoe_cuda_bounce_cap = 64u * 1024u * 1024u;
constexpr size_t stmoe_cuda_bounce_align = 128u;
constexpr size_t stmoe_cuda_max_tokens_per_dev = 1024u;

uint8_t g_stmoe_cuda_dma_failed_sentinel = 0;

struct stmoe_cuda_dma_token {
    cudaEvent_t event = nullptr;
    int         device = -1;
    uint64_t    gen = 0;
    uint32_t    waiters = 0;
    bool        in_use = false;
    bool        submitted = false;
    bool        uses_bounce = false;
    bool        bounce_freed = true;
    size_t      bounce_off = 0;
    size_t      bounce_alloc_bytes = 0;
    void *      dtoh_dst = nullptr;
    size_t      copy_bytes = 0;
};

struct stmoe_cuda_dev_state {
    int device = -1;
    cudaStream_t stream = nullptr;
    std::array<stmoe_cuda_dma_token, stmoe_cuda_max_tokens_per_dev> tokens;
};

struct stmoe_cuda_dma_pool_state {
    std::mutex mtx;
    std::unordered_map<int, std::unique_ptr<stmoe_cuda_dev_state>> devs;

    uint64_t next_gen = 1;
    uint8_t * bounce_base = nullptr;
    bool      bounce_init_tried = false;
    size_t    ring_head = 0;
    size_t    ring_tail = 0;
    size_t    ring_used = 0;
    std::deque<stmoe_cuda_dma_token *> bounce_fifo;
};

// Process-lifetime allocation avoids Windows loader-lock / cudart teardown
// deadlocks in DLL/static global destructors.
stmoe_cuda_dma_pool_state & stmoe_cuda_dma_pool() {
    static stmoe_cuda_dma_pool_state * s = new stmoe_cuda_dma_pool_state();
    return *s;
}

int stmoe_cuda_cached_device_count() {
    static int cached = []() {
        int cnt = 0;
        if (cudaGetDeviceCount(&cnt) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        return cnt;
    }();
    return cached;
}

int stmoe_cuda_device_of_ptr(const void * ptr) {
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
        cudaGetLastError();
        return -1;
    }
    return attr.device;
}

bool stmoe_cuda_host_ptr_is_pinned(const void * ptr) {
    cudaPointerAttributes attr;
    const cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return attr.type == cudaMemoryTypeHost;
}

stmoe_cuda_dev_state * stmoe_cuda_get_or_init_dev_locked(stmoe_cuda_dma_pool_state & pool, int device) {
    auto it = pool.devs.find(device);
    if (it != pool.devs.end()) return it->second.get();

    auto st = std::make_unique<stmoe_cuda_dev_state>();
    st->device = device;
    if (cudaStreamCreateWithFlags(&st->stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "[stream_moe/cuda] cudaStreamCreateWithFlags failed for device %d: %s\n",
                     device, cudaGetErrorString(cudaGetLastError()));
        return nullptr;
    }
    for (auto & tok : st->tokens) {
        tok.device = device;
    }
    stmoe_cuda_dev_state * raw = st.get();
    pool.devs.emplace(device, std::move(st));
    return raw;
}

stmoe_cuda_dma_token * stmoe_cuda_acquire_token_locked(stmoe_cuda_dma_pool_state & pool, stmoe_cuda_dev_state * dst) {
    for (auto & tok : dst->tokens) {
        if (!tok.in_use && tok.waiters == 0) {
            if (!tok.event) {
                if (cudaEventCreateWithFlags(&tok.event, cudaEventDisableTiming) != cudaSuccess) {
                    std::fprintf(stderr, "[stream_moe/cuda] cudaEventCreateWithFlags failed: %s\n",
                                 cudaGetErrorString(cudaGetLastError()));
                    return nullptr;
                }
            }
            tok.in_use = true;
            tok.submitted = false;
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

bool stmoe_cuda_ensure_bounce_locked(stmoe_cuda_dma_pool_state & pool) {
    if (pool.bounce_base) return true;
    if (pool.bounce_init_tried) return false;
    pool.bounce_init_tried = true;
    const cudaError_t err = cudaHostAlloc(reinterpret_cast<void **>(&pool.bounce_base),
                                          stmoe_cuda_bounce_cap, cudaHostAllocPortable);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[stream_moe/cuda] cudaHostAlloc(%zu MiB) bounce ring failed: %s\n",
                     stmoe_cuda_bounce_cap / (1024u * 1024u), cudaGetErrorString(err));
        pool.bounce_base = nullptr;
        return false;
    }
    return true;
}

void stmoe_cuda_advance_bounce_head_locked(stmoe_cuda_dma_pool_state & pool) {
    while (!pool.bounce_fifo.empty()) {
        stmoe_cuda_dma_token * front = pool.bounce_fifo.front();
        if (!front->bounce_freed) {
            if (front->submitted && front->dtoh_dst == nullptr && front->event &&
                cudaEventQuery(front->event) == cudaSuccess) {
                front->bounce_freed = true;
            } else {
                break;
            }
        }
        pool.ring_head = (pool.ring_head + front->bounce_alloc_bytes) % stmoe_cuda_bounce_cap;
        pool.ring_used -= front->bounce_alloc_bytes;
        pool.bounce_fifo.pop_front();
    }
    if (pool.ring_used == 0) {
        pool.ring_head = 0;
        pool.ring_tail = 0;
    }
}

bool stmoe_cuda_try_alloc_bounce_locked(stmoe_cuda_dma_pool_state & pool, size_t aligned_len,
                                        size_t & out_off, size_t & out_alloc_bytes) {
    stmoe_cuda_advance_bounce_head_locked(pool);
    if (pool.ring_used == 0) {
        if (aligned_len > stmoe_cuda_bounce_cap) return false;
        out_off = 0;
        out_alloc_bytes = aligned_len;
        pool.ring_head = 0;
        pool.ring_tail = aligned_len % stmoe_cuda_bounce_cap;
        pool.ring_used = aligned_len;
        return true;
    }
    if (pool.ring_tail > pool.ring_head) {
        const size_t tail_avail = stmoe_cuda_bounce_cap - pool.ring_tail;
        if (aligned_len <= tail_avail) {
            out_off = pool.ring_tail;
            out_alloc_bytes = aligned_len;
            pool.ring_tail = (pool.ring_tail + aligned_len) % stmoe_cuda_bounce_cap;
            pool.ring_used += aligned_len;
            return true;
        }
        if (aligned_len <= pool.ring_head) {
            out_off = 0;
            out_alloc_bytes = tail_avail + aligned_len;
            pool.ring_tail = aligned_len % stmoe_cuda_bounce_cap;
            pool.ring_used += out_alloc_bytes;
            return true;
        }
        return false;
    }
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

void * stmoe_cuda_dma_enqueue(void * buffer, size_t off, void * host_ptr, size_t bytes, bool dtoh) {
    if (bytes == 0) return nullptr;
    if (!buffer || !host_ptr) {
        std::fprintf(stderr, "[stream_moe/cuda] DMA: null buffer/host_ptr\n");
        return &g_stmoe_cuda_dma_failed_sentinel;
    }

    void * base = ggml_backend_buffer_get_base(static_cast<ggml_backend_buffer_t>(buffer));
    if (!base) {
        std::fprintf(stderr, "[stream_moe/cuda] DMA: null device base\n");
        return &g_stmoe_cuda_dma_failed_sentinel;
    }
    void * dev_ptr = static_cast<uint8_t *>(base) + off;
    const int device = (stmoe_cuda_cached_device_count() == 1) ? 0 : stmoe_cuda_device_of_ptr(dev_ptr);
    if (device < 0) {
        std::fprintf(stderr, "[stream_moe/cuda] DMA: cannot resolve device for %p\n", dev_ptr);
        return &g_stmoe_cuda_dma_failed_sentinel;
    }
    if (cudaSetDevice(device) != cudaSuccess) {
        std::fprintf(stderr, "[stream_moe/cuda] DMA: cudaSetDevice(%d) failed: %s\n",
                     device, cudaGetErrorString(cudaGetLastError()));
        return &g_stmoe_cuda_dma_failed_sentinel;
    }

    auto sync_copy = [&]() -> void * {
        const cudaError_t err = dtoh ? cudaMemcpy(host_ptr, dev_ptr, bytes, cudaMemcpyDeviceToHost)
                                     : cudaMemcpy(dev_ptr, host_ptr, bytes, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[stream_moe/cuda] DMA sync fallback failed: %s\n",
                         cudaGetErrorString(err));
            return &g_stmoe_cuda_dma_failed_sentinel;
        }
        return nullptr;
    };

    const bool is_pinned = stmoe_cuda_host_ptr_is_pinned(host_ptr);
    stmoe_cuda_dma_pool_state & pool = stmoe_cuda_dma_pool();

    if (is_pinned) {
        std::lock_guard<std::mutex> lk(pool.mtx);
        stmoe_cuda_dev_state * dst = stmoe_cuda_get_or_init_dev_locked(pool, device);
        if (!dst) return sync_copy();
        stmoe_cuda_dma_token * tok = stmoe_cuda_acquire_token_locked(pool, dst);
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
        return static_cast<void *>(tok);
    }

    const size_t aligned_len = (bytes + stmoe_cuda_bounce_align - 1u) & ~(stmoe_cuda_bounce_align - 1u);
    if (aligned_len > stmoe_cuda_bounce_cap / 2u) {
        std::fprintf(stderr, "[stream_moe/cuda] unpinned transfer %zu B exceeds bounce half-cap, using sync fallback\n", bytes);
        return sync_copy();
    }

    std::unique_lock<std::mutex> lk(pool.mtx);
    if (!stmoe_cuda_ensure_bounce_locked(pool)) {
        lk.unlock();
        return sync_copy();
    }
    stmoe_cuda_dev_state * dst = stmoe_cuda_get_or_init_dev_locked(pool, device);
    if (!dst) {
        lk.unlock();
        return sync_copy();
    }

    stmoe_cuda_dma_token * tok = stmoe_cuda_acquire_token_locked(pool, dst);
    if (!tok) {
        lk.unlock();
        std::fprintf(stderr, "[stream_moe/cuda] DMA token pool exhausted on device %d, using sync fallback\n", device);
        return sync_copy();
    }

    size_t bounce_off = 0, bounce_alloc_bytes = 0;
    for (;;) {
        if (stmoe_cuda_try_alloc_bounce_locked(pool, aligned_len, bounce_off, bounce_alloc_bytes)) {
            break;
        }
        if (pool.bounce_fifo.empty()) {
            tok->in_use = false;
            lk.unlock();
            return sync_copy();
        }
        stmoe_cuda_dma_token * front = pool.bounce_fifo.front();
        if (front->dtoh_dst != nullptr || !front->submitted) {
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

    uint8_t * bounce_ptr = pool.bounce_base + bounce_off;
    tok->uses_bounce = true;
    tok->bounce_freed = false;
    tok->bounce_off = bounce_off;
    tok->bounce_alloc_bytes = bounce_alloc_bytes;
    tok->dtoh_dst = dtoh ? host_ptr : nullptr;
    tok->copy_bytes = bytes;
    pool.bounce_fifo.push_back(tok);

    if (!dtoh) {
        // Release pool mutex during large host memcpy into our reserved bounce slice.
        // tok->submitted is still false so advance_bounce_head_locked will not reclaim it.
        lk.unlock();
        std::memcpy(bounce_ptr, host_ptr, bytes);
        lk.lock();
    }

    const cudaError_t err = dtoh
        ? cudaMemcpyAsync(bounce_ptr, dev_ptr, bytes, cudaMemcpyDeviceToHost, dst->stream)
        : cudaMemcpyAsync(dev_ptr, bounce_ptr, bytes, cudaMemcpyHostToDevice, dst->stream);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[stream_moe/cuda] DMA bounce cudaMemcpyAsync failed: %s\n", cudaGetErrorString(err));
        tok->bounce_freed = true;
        tok->submitted = true;
        tok->in_use = false;
        stmoe_cuda_advance_bounce_head_locked(pool);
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
        tok->bounce_freed = true;
        tok->submitted = true;
        tok->in_use = false;
        stmoe_cuda_advance_bounce_head_locked(pool);
        return nullptr;
    }
    tok->submitted = true;
    return static_cast<void *>(tok);
}

bool stmoe_cuda_host_register(void * ptr, size_t bytes) {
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

void stmoe_cuda_host_unregister(void * ptr) {
    if (!ptr) return;
    const cudaError_t err = cudaHostUnregister(ptr);
    if (err != cudaSuccess && err != cudaErrorHostMemoryNotRegistered && err != cudaErrorCudartUnloading) {
        std::fprintf(stderr, "[stream_moe/cuda] cudaHostUnregister(%p) failed: %s\n",
                     ptr, cudaGetErrorString(err));
    } else if (err != cudaSuccess) {
        cudaGetLastError();
    }
}

void * stmoe_cuda_dma_read_async(void * buffer, size_t off, void * dst, size_t bytes) {
    return stmoe_cuda_dma_enqueue(buffer, off, dst, bytes, /* dtoh = */ true);
}

void * stmoe_cuda_dma_write_async(void * buffer, size_t off, const void * src, size_t bytes) {
    return stmoe_cuda_dma_enqueue(buffer, off, const_cast<void *>(src), bytes, /* dtoh = */ false);
}

bool stmoe_cuda_dma_wait(void * token) {
    if (!token) return true;
    if (token == &g_stmoe_cuda_dma_failed_sentinel) return false;
    stmoe_cuda_dma_token * tok = static_cast<stmoe_cuda_dma_token *>(token);
    const cudaError_t err = cudaEventSynchronize(tok->event);

    stmoe_cuda_dma_pool_state & pool = stmoe_cuda_dma_pool();
    // bounce_base is immutable once allocated and tok->bounce_freed is still false
    // (with dtoh_dst != nullptr), so advance_bounce_head_locked will not reclaim
    // this slice before we acquire pool.mtx below.
    if (err == cudaSuccess && tok->uses_bounce && tok->dtoh_dst != nullptr && pool.bounce_base) {
        std::memcpy(tok->dtoh_dst, pool.bounce_base + tok->bounce_off, tok->copy_bytes);
    }
    std::lock_guard<std::mutex> lk(pool.mtx);
    tok->bounce_freed = true;
    tok->in_use = false;
    if (tok->uses_bounce) {
        stmoe_cuda_advance_bounce_head_locked(pool);
    }
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[stream_moe/cuda] DMA wait failed: %s\n", cudaGetErrorString(err));
        return false;
    }
    return true;
}

bool stmoe_cuda_dma_poll(void * token) {
    if (!token || token == &g_stmoe_cuda_dma_failed_sentinel) return true;
    stmoe_cuda_dma_token * tok = static_cast<stmoe_cuda_dma_token *>(token);
    const cudaError_t err = cudaEventQuery(tok->event);
    if (err == cudaSuccess) return true;
    if (err == cudaErrorNotReady) return false;
    std::fprintf(stderr, "[stream_moe/cuda] DMA poll error: %s\n", cudaGetErrorString(err));
    return true;
}

const stmoe_backend_ext_t * stmoe_cuda_backend_ext(void) {
    static const stmoe_backend_ext_t ext = {
        STMOE_BACKEND_EXT_VERSION,
        nullptr,
        stmoe_cuda_host_register,
        stmoe_cuda_host_unregister,
        stmoe_cuda_dma_read_async,
        stmoe_cuda_dma_write_async,
        stmoe_cuda_dma_wait,
        stmoe_cuda_dma_poll,
    };
    return &ext;
}

} // namespace
