// StreamMoE route-B extension: true async DMA between host and Vulkan
// device buffers through a persistent HOST_CACHED staging ring and pooled
// vk::Fence / CommandBuffer objects on the transfer queue.
//
// Lock discipline:
//   - dev->mutex is acquired ONLY during one-time lazy ring initialization.
//   - Hot-path enqueue records the copy under the async state's private mutex
//     and submits to transfer_queue->handle (which only guards vkQueueSubmit).
//   - Poll (getFenceStatus) and wait (waitForFences) never acquire dev->mutex,
//     so compute threads submitting graphs on compute_queue are never blocked
//     by DMA transfers.
//   - Host-visible (ReBAR) writes still take the zero-staging direct memcpy
//     fast path and return nullptr (already complete).
//
// Included at the route-B anchor in ggml-vulkan.cpp (after all internal
// definitions), so internal vk types and statics are visible here.

#include "../../../src/backend/stmoe_backend_ext.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace {

constexpr size_t stmoe_vk_ring_bytes = 64u * 1024u * 1024u;
constexpr size_t stmoe_vk_ring_align = 256u;
constexpr size_t stmoe_vk_max_tokens = 64u;

uint8_t g_stmoe_vk_dma_failed_sentinel = 0;

struct stmoe_vk_async_state;

struct stmoe_vk_dma_token {
    stmoe_vk_async_state * owner = nullptr;
    vk::CommandBuffer      cmd;
    vk::Fence              fence;
    uint64_t               gen = 0;
    uint32_t               waiters = 0;
    bool                   in_use = false;
    bool                   submitted = false;
    bool                   ring_freed = true;
    size_t                 ring_off = 0;
    size_t                 ring_alloc_bytes = 0;
    void *                 dtoh_dst = nullptr;
    size_t                 copy_bytes = 0;
};

struct stmoe_vk_async_state {
    std::mutex                             mtx;
    vk_device_ref                          weak_dev;
    vk::Device                             vk_dev;
    vk_queue *                             q = nullptr;
    vk_buffer                              ring_buf;
    vk::CommandPool                        cmd_pool;
    std::array<stmoe_vk_dma_token, stmoe_vk_max_tokens> tokens;
    uint64_t                               next_gen = 1;
    size_t                                 ring_head = 0;
    size_t                                 ring_tail = 0;
    size_t                                 ring_used = 0;
    std::deque<stmoe_vk_dma_token *>       ring_fifo;
    bool                                   ready = false;

    ~stmoe_vk_async_state() {
        auto d = weak_dev.lock();
        if (!d) return;
        for (auto & tok : tokens) {
            if (tok.in_use && tok.fence) {
                try {
                    (void) d->device.waitForFences({ tok.fence }, true, UINT64_MAX);
                } catch (...) {}
            }
            if (tok.fence) {
                d->device.destroyFence(tok.fence);
                tok.fence = nullptr;
            }
        }
        if (cmd_pool) {
            d->device.destroyCommandPool(cmd_pool);
            cmd_pool = nullptr;
        }
        ggml_vk_destroy_buffer(ring_buf);
    }
};

std::unordered_map<vk_device_struct *, std::unique_ptr<stmoe_vk_async_state>> & stmoe_vk_async_map() {
    static std::unordered_map<vk_device_struct *, std::unique_ptr<stmoe_vk_async_state>> states;
    return states;
}

std::mutex & stmoe_vk_async_map_mtx() {
    static std::mutex mtx;
    return mtx;
}

stmoe_vk_async_state * stmoe_vk_get_async_state(vk_device dev) {
    if (!dev) return nullptr;
    std::lock_guard<std::mutex> map_lk(stmoe_vk_async_map_mtx());
    auto & states = stmoe_vk_async_map();
    auto it = states.find(dev.get());
    if (it != states.end()) {
        return it->second->ready ? it->second.get() : nullptr;
    }

    auto st = std::make_unique<stmoe_vk_async_state>();
    st->weak_dev = dev;
    st->vk_dev = dev->device;
    st->q = dev->transfer_queue ? dev->transfer_queue.get() : dev->compute_queue.get();
    if (!st->q) {
        states.emplace(dev.get(), std::move(st));
        return nullptr;
    }

    try {
        {
            std::lock_guard<std::recursive_mutex> dev_guard(dev->mutex);
            st->ring_buf = ggml_vk_create_buffer_check(
                dev,
                stmoe_vk_ring_bytes,
                vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent | vk::MemoryPropertyFlagBits::eHostCached,
                vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
        }
        if (!st->ring_buf || !st->ring_buf->ptr) {
            states.emplace(dev.get(), std::move(st));
            return nullptr;
        }
        vk::CommandPoolCreateInfo pool_ci(
            vk::CommandPoolCreateFlags(VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT),
            st->q->queue_family_index);
        st->cmd_pool = dev->device.createCommandPool(pool_ci);

        vk::CommandBufferAllocateInfo cmd_ai(
            st->cmd_pool, vk::CommandBufferLevel::ePrimary, static_cast<uint32_t>(stmoe_vk_max_tokens));
        std::vector<vk::CommandBuffer> cmds = dev->device.allocateCommandBuffers(cmd_ai);
        for (size_t i = 0; i < stmoe_vk_max_tokens; ++i) {
            st->tokens[i].owner = st.get();
            st->tokens[i].cmd = cmds[i];
            st->tokens[i].fence = dev->device.createFence({});
        }
        st->ready = true;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[stream_moe/vk] async DMA ring init failed: %s\n", e.what());
        st->ready = false;
    }

    stmoe_vk_async_state * raw = st->ready ? st.get() : nullptr;
    states.emplace(dev.get(), std::move(st));
    return raw;
}

void stmoe_vk_advance_ring_head_locked(stmoe_vk_async_state * st) {
    while (!st->ring_fifo.empty()) {
        stmoe_vk_dma_token * front = st->ring_fifo.front();
        if (!front->ring_freed) {
            if (front->submitted && front->dtoh_dst == nullptr &&
                st->vk_dev.getFenceStatus(front->fence) == vk::Result::eSuccess) {
                front->ring_freed = true;
            } else {
                break;
            }
        }
        st->ring_head = (st->ring_head + front->ring_alloc_bytes) % stmoe_vk_ring_bytes;
        st->ring_used -= front->ring_alloc_bytes;
        st->ring_fifo.pop_front();
    }
    if (st->ring_used == 0) {
        st->ring_head = 0;
        st->ring_tail = 0;
    }
}

bool stmoe_vk_try_alloc_ring_locked(stmoe_vk_async_state * st, size_t aligned_len,
                                    size_t & out_off, size_t & out_alloc_bytes) {
    if (st->ring_used == 0) {
        if (aligned_len > stmoe_vk_ring_bytes) return false;
        out_off = 0;
        out_alloc_bytes = aligned_len;
        st->ring_head = 0;
        st->ring_tail = aligned_len % stmoe_vk_ring_bytes;
        st->ring_used = aligned_len;
        return true;
    }
    if (st->ring_tail > st->ring_head) {
        const size_t tail_avail = stmoe_vk_ring_bytes - st->ring_tail;
        if (aligned_len <= tail_avail) {
            out_off = st->ring_tail;
            out_alloc_bytes = aligned_len;
            st->ring_tail = (st->ring_tail + aligned_len) % stmoe_vk_ring_bytes;
            st->ring_used += aligned_len;
            return true;
        }
        if (aligned_len <= st->ring_head) {
            out_off = 0;
            out_alloc_bytes = tail_avail + aligned_len;
            st->ring_tail = aligned_len % stmoe_vk_ring_bytes;
            st->ring_used += out_alloc_bytes;
            return true;
        }
        return false;
    }
    const size_t gap = st->ring_head - st->ring_tail;
    if (aligned_len <= gap) {
        out_off = st->ring_tail;
        out_alloc_bytes = aligned_len;
        st->ring_tail += aligned_len;
        st->ring_used += aligned_len;
        return true;
    }
    return false;
}

stmoe_vk_dma_token * stmoe_vk_acquire_token_locked(stmoe_vk_async_state * st) {
    for (auto & tok : st->tokens) {
        if (!tok.in_use && tok.waiters == 0) {
            tok.in_use = true;
            tok.submitted = false;
            tok.gen = st->next_gen++;
            tok.ring_freed = true;
            tok.ring_off = 0;
            tok.ring_alloc_bytes = 0;
            tok.dtoh_dst = nullptr;
            tok.copy_bytes = 0;
            return &tok;
        }
    }
    return nullptr;
}

void * stmoe_vk_dma_enqueue(vk_buffer & dev_buf, size_t off, void * host_ptr, size_t bytes, bool dtoh) {
    stmoe_vk_async_state * st = stmoe_vk_get_async_state(dev_buf->device);
    auto sync_fallback = [&]() -> void * {
        if (dtoh) {
            ggml_vk_buffer_read(dev_buf, off, host_ptr, bytes);
        } else {
            ggml_vk_buffer_write(dev_buf, off, host_ptr, bytes);
        }
        return nullptr;
    };

    const size_t aligned_len = (bytes + stmoe_vk_ring_align - 1u) & ~(stmoe_vk_ring_align - 1u);
    if (!st || aligned_len > stmoe_vk_ring_bytes / 2u) {
        return sync_fallback();
    }

    std::unique_lock<std::mutex> lk(st->mtx);
    stmoe_vk_dma_token * tok = stmoe_vk_acquire_token_locked(st);
    if (!tok) {
        lk.unlock();
        return sync_fallback();
    }

    size_t ring_off = 0, ring_alloc_bytes = 0;
    size_t prev_head = 0, prev_tail = 0, prev_used = 0;
    for (;;) {
        stmoe_vk_advance_ring_head_locked(st);
        prev_head = st->ring_head;
        prev_tail = st->ring_tail;
        prev_used = st->ring_used;
        if (stmoe_vk_try_alloc_ring_locked(st, aligned_len, ring_off, ring_alloc_bytes)) {
            break;
        }
        if (st->ring_fifo.empty()) {
            tok->in_use = false;
            lk.unlock();
            return sync_fallback();
        }
        stmoe_vk_dma_token * front = st->ring_fifo.front();
        if (front->dtoh_dst != nullptr) {
            tok->in_use = false;
            lk.unlock();
            return sync_fallback();
        }
        const uint64_t front_gen = front->gen;
        ++front->waiters;
        vk::Fence f = front->fence;
        vk::Device vkdev = st->vk_dev;
        lk.unlock();
        (void) vkdev.waitForFences({ f }, true, UINT64_MAX);
        lk.lock();
        --front->waiters;
        if (front->in_use && front->gen == front_gen) {
            front->ring_freed = true;
        }
    }

    tok->ring_freed = false;
    tok->ring_off = ring_off;
    tok->ring_alloc_bytes = ring_alloc_bytes;
    tok->dtoh_dst = dtoh ? host_ptr : nullptr;
    tok->copy_bytes = bytes;
    st->ring_fifo.push_back(tok);

    if (!dtoh) {
        lk.unlock();
        std::memcpy(static_cast<uint8_t *>(st->ring_buf->ptr) + ring_off, host_ptr, bytes);
        lk.lock();
    }

    try {
        st->vk_dev.resetFences({ tok->fence });
        vk::CommandBufferBeginInfo bi(vk::CommandBufferUsageFlagBits::eOneTimeSubmit);
        tok->cmd.begin(bi);
        vk::BufferCopy region;
        if (dtoh) {
            region = vk::BufferCopy(off, ring_off, bytes);
            tok->cmd.copyBuffer(dev_buf->buffer, st->ring_buf->buffer, region);
        } else {
            region = vk::BufferCopy(ring_off, off, bytes);
            tok->cmd.copyBuffer(st->ring_buf->buffer, dev_buf->buffer, region);
        }
        tok->cmd.end();

        vk::SubmitInfo si(0, nullptr, nullptr, 1, &tok->cmd, 0, nullptr);
        st->q->handle->submit(si, tok->fence);
        tok->submitted = true;
        return static_cast<void *>(tok);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[stream_moe/vk] async DMA submit failed: %s\n", e.what());
        st->ring_fifo.pop_back();
        st->ring_head = prev_head;
        st->ring_tail = prev_tail;
        st->ring_used = prev_used;
        tok->in_use = false;
        lk.unlock();
        return sync_fallback();
    }
}

} // namespace

// Async DtoH copy through the transfer queue + HOST_CACHED staging ring.
// Returns nullptr when already complete (bytes == 0 or sync fallback), the
// failed sentinel on invalid handle, or a token for poll/wait.
void * stmoe_vk_dma_read_async(void * buffer, size_t off, void * dst, size_t bytes) {
    if (bytes == 0) {
        return nullptr;
    }
    if (buffer == nullptr || dst == nullptr) {
        return &g_stmoe_vk_dma_failed_sentinel;
    }
    auto * buf = static_cast<ggml_backend_buffer_t>(buffer);
    if (buf->context == nullptr) {
        return &g_stmoe_vk_dma_failed_sentinel;
    }
    auto * ctx = static_cast<ggml_backend_vk_buffer_context *>(buf->context);
    if (ctx->dev_buffer == nullptr) {
        return &g_stmoe_vk_dma_failed_sentinel;
    }
    return stmoe_vk_dma_enqueue(ctx->dev_buffer, off, dst, bytes, /* dtoh = */ true);
}

// Async HtoD copy. Host-visible (ReBAR) buffers take the direct memcpy fast
// path and return nullptr; pure device-local buffers enqueue on the transfer
// queue via the staging ring without holding dev->mutex across the wait.
void * stmoe_vk_dma_write_async(void * buffer, size_t off, const void * src, size_t bytes) {
    if (bytes == 0) {
        return nullptr;
    }
    if (buffer == nullptr || src == nullptr) {
        return &g_stmoe_vk_dma_failed_sentinel;
    }
    auto * buf = static_cast<ggml_backend_buffer_t>(buffer);
    if (buf->context == nullptr) {
        return &g_stmoe_vk_dma_failed_sentinel;
    }
    auto * ctx = static_cast<ggml_backend_vk_buffer_context *>(buf->context);
    if (ctx->dev_buffer == nullptr) {
        return &g_stmoe_vk_dma_failed_sentinel;
    }
    if ((ctx->dev_buffer->memory_property_flags & vk::MemoryPropertyFlagBits::eHostVisible) &&
        ctx->dev_buffer->ptr != nullptr) {
        std::memcpy(static_cast<uint8_t *>(ctx->dev_buffer->ptr) + off, src, bytes);
        return nullptr;
    }
    return stmoe_vk_dma_enqueue(ctx->dev_buffer, off, const_cast<void *>(src), bytes, /* dtoh = */ false);
}

bool stmoe_vk_dma_wait(void * token) {
    if (token == nullptr) {
        return true;
    }
    if (token == &g_stmoe_vk_dma_failed_sentinel) {
        return false;
    }
    auto * tok = static_cast<stmoe_vk_dma_token *>(token);
    stmoe_vk_async_state * st = tok->owner;
    vk::Result res = vk::Result::eSuccess;
    try {
        res = st->vk_dev.waitForFences({ tok->fence }, true, UINT64_MAX);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[stream_moe/vk] waitForFences failed: %s\n", e.what());
        res = vk::Result::eErrorDeviceLost;
    }

    std::lock_guard<std::mutex> lk(st->mtx);
    if (res == vk::Result::eSuccess && tok->dtoh_dst != nullptr && st->ring_buf && st->ring_buf->ptr) {
        std::memcpy(tok->dtoh_dst, static_cast<const uint8_t *>(st->ring_buf->ptr) + tok->ring_off, tok->copy_bytes);
    }
    tok->ring_freed = true;
    tok->in_use = false;
    stmoe_vk_advance_ring_head_locked(st);
    return res == vk::Result::eSuccess;
}

bool stmoe_vk_dma_poll(void * token) {
    if (token == nullptr || token == &g_stmoe_vk_dma_failed_sentinel) {
        return true;
    }
    auto * tok = static_cast<stmoe_vk_dma_token *>(token);
    try {
        const vk::Result res = tok->owner->vk_dev.getFenceStatus(tok->fence);
        if (res == vk::Result::eSuccess) return true;
        if (res == vk::Result::eNotReady) return false;
        std::fprintf(stderr, "[stream_moe/vk] getFenceStatus error: %d\n", static_cast<int>(res));
        return true;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[stream_moe/vk] getFenceStatus exception: %s\n", e.what());
        return true;
    }
}

bool stmoe_vk_dma_available(void) {
    return true;
}

static const stmoe_backend_ext_t * stmoe_vk_backend_ext(void) {
    static const stmoe_backend_ext_t ext = {
        STMOE_BACKEND_EXT_VERSION,
        stmoe_vk_buffer_host_ptr,
        nullptr,
        nullptr,
        stmoe_vk_dma_read_async,
        stmoe_vk_dma_write_async,
        stmoe_vk_dma_wait,
        stmoe_vk_dma_poll,
    };
    return &ext;
}

static void * stmoe_vk_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    (void) reg;
    if (name && std::strcmp(name, STMOE_BACKEND_EXT_PROC_NAME) == 0) {
        return const_cast<stmoe_backend_ext_t *>(stmoe_vk_backend_ext());
    }
    return nullptr;
}
