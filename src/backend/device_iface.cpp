// Backend-agnostic device interface: dynamic backend-extension lookup + CPU
// ops (Phase 1 + 2, DLL-ready).
//
// Optional device capabilities (ReBAR host pointers, page-locked host buffer
// registration, async DMA read/write/wait/poll) are queried at runtime from
// each loaded backend registry via ggml_backend_reg_get_proc_address(reg,
// STMOE_BACKEND_EXT_PROC_NAME). No backend-specific headers, libraries, or
// #ifdef guards are compiled into the core engine.

#include "backend/device_iface.h"
#include "backend/stmoe_backend_ext.h"

#include <cstdint>
#include <cstring>
#include <vector>

namespace stream_moe {

const char * stmoe_dev_kind_name(stmoe_dev_kind kind) {
    switch (kind) {
        case STMOE_DEV_VULKAN: return "Vulkan";
        case STMOE_DEV_CUDA:   return "CUDA";
        case STMOE_DEV_CPU:
        default:               return "CPU";
    }
}

stmoe_dev_kind stmoe_dev_kind_from_name(const char * name) {
    if (!name) return STMOE_DEV_CPU;
    if (std::strncmp(name, "Vulkan", 6) == 0) return STMOE_DEV_VULKAN;
    if (std::strncmp(name, "CUDA", 4) == 0)   return STMOE_DEV_CUDA;
    return STMOE_DEV_CPU;
}

stmoe_dev_kind stmoe_dev_kind_for_buft(ggml_backend_buffer_type_t buft) {
    if (!buft) return STMOE_DEV_CPU;
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (!dev) return STMOE_DEV_CPU;
    return stmoe_dev_kind_from_name(ggml_backend_dev_name(dev));
}

stmoe_dev_kind stmoe_dev_kind_for_buffer(ggml_backend_buffer_t buffer) {
    if (!buffer) return STMOE_DEV_CPU;
    return stmoe_dev_kind_for_buft(ggml_backend_buffer_get_type(buffer));
}

namespace {

// CPU ops: device memory IS host memory, so DMA is a synchronous memcpy and
// every token is null (already complete).
void * cpu_buffer_host_ptr(ggml_backend_buffer_t buffer) {
    return buffer ? ggml_backend_buffer_get_base(buffer) : nullptr;
}

void * cpu_dma_read(void * buffer, size_t off, void * dst, size_t bytes) {
    if (!buffer || !dst || bytes == 0) return nullptr;
    const void * src = stmoe_buffer_offset(static_cast<ggml_backend_buffer_t>(buffer), off);
    if (src) std::memcpy(dst, src, bytes);
    return nullptr;   // complete
}

void * cpu_dma_write(void * buffer, size_t off, const void * src, size_t bytes) {
    if (!buffer || !src || bytes == 0) return nullptr;
    void * dst = stmoe_buffer_offset(static_cast<ggml_backend_buffer_t>(buffer), off);
    if (dst) std::memcpy(dst, src, bytes);
    return nullptr;   // complete
}

bool cpu_dma_wait(stmoe_dev_dma_token_t /* token */) { return true; }
bool cpu_dma_poll(stmoe_dev_dma_token_t /* token */) { return true; }

const stmoe_backend_ext_t * query_ext_for_reg(ggml_backend_reg_t reg) {
    if (!reg) return nullptr;
    const auto * ext = static_cast<const stmoe_backend_ext_t *>(
        ggml_backend_reg_get_proc_address(reg, STMOE_BACKEND_EXT_PROC_NAME));
    if (!ext || ext->version != STMOE_BACKEND_EXT_VERSION) return nullptr;
    return ext;
}

const stmoe_backend_ext_t * query_ext_for_kind(stmoe_dev_kind kind) {
    if (kind == STMOE_DEV_CPU) return nullptr;
    return query_ext_for_reg(ggml_backend_reg_by_name(stmoe_dev_kind_name(kind)));
}

} // namespace

void * stmoe_dev_buffer_host_ptr(ggml_backend_buffer_t buffer) {
    if (!buffer) return nullptr;
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buffer);
    if (!buft) return nullptr;
    if (ggml_backend_buft_is_host(buft)) {
        return cpu_buffer_host_ptr(buffer);
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    const stmoe_backend_ext_t * ext = query_ext_for_reg(reg);
    return (ext && ext->buffer_host_ptr) ? ext->buffer_host_ptr(buffer) : nullptr;
}

bool stmoe_dev_host_register(void * ptr, size_t bytes) {
    if (!ptr || bytes == 0) return true;
    bool ok = true;
    const size_t n_regs = ggml_backend_reg_count();
    for (size_t i = 0; i < n_regs; ++i) {
        const stmoe_backend_ext_t * ext = query_ext_for_reg(ggml_backend_reg_get(i));
        if (ext && ext->host_register) {
            if (!ext->host_register(ptr, bytes)) ok = false;
        }
    }
    return ok;
}

void stmoe_dev_host_unregister(void * ptr) {
    if (!ptr) return;
    const size_t n_regs = ggml_backend_reg_count();
    for (size_t i = 0; i < n_regs; ++i) {
        const stmoe_backend_ext_t * ext = query_ext_for_reg(ggml_backend_reg_get(i));
        if (ext && ext->host_unregister) {
            ext->host_unregister(ptr);
        }
    }
}

stmoe_dev_dma_read_fn_t stmoe_dev_dma_reader(stmoe_dev_kind kind) {
    if (kind == STMOE_DEV_CPU) return cpu_dma_read;
    const stmoe_backend_ext_t * ext = query_ext_for_kind(kind);
    return ext ? ext->dma_read_async : nullptr;
}

stmoe_dev_dma_write_fn_t stmoe_dev_dma_writer(stmoe_dev_kind kind) {
    if (kind == STMOE_DEV_CPU) return cpu_dma_write;
    const stmoe_backend_ext_t * ext = query_ext_for_kind(kind);
    return ext ? ext->dma_write_async : nullptr;
}

stmoe_dev_dma_wait_fn_t stmoe_dev_dma_waiter(stmoe_dev_kind kind) {
    if (kind == STMOE_DEV_CPU) return cpu_dma_wait;
    const stmoe_backend_ext_t * ext = query_ext_for_kind(kind);
    return ext ? ext->dma_wait : nullptr;
}

stmoe_dev_dma_poll_fn_t stmoe_dev_dma_poller(stmoe_dev_kind kind) {
    if (kind == STMOE_DEV_CPU) return cpu_dma_poll;
    const stmoe_backend_ext_t * ext = query_ext_for_kind(kind);
    return ext ? ext->dma_poll : nullptr;
}

bool stmoe_dev_dma_available(stmoe_dev_kind kind) {
    if (kind == STMOE_DEV_CPU) return true;
    const stmoe_backend_ext_t * ext = query_ext_for_kind(kind);
    return ext && ext->dma_read_async && ext->dma_write_async && ext->dma_wait && ext->dma_poll;
}

bool stmoe_dev_dma_d2d_batch(const stmoe_dev_d2d_copy_t * copies, size_t n) {
    if (!copies || n == 0) return true;
    std::vector<ggml_tensor> srcs(n);
    std::vector<ggml_tensor> dsts(n);
    std::vector<const ggml_tensor *> src_ptrs;
    std::vector<ggml_tensor *> dst_ptrs;
    src_ptrs.reserve(n);
    dst_ptrs.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const auto & c = copies[i];
        if (c.bytes == 0 || c.src_off == c.dst_off) continue;
        auto buf = static_cast<ggml_backend_buffer_t>(c.dev_buf);
        if (!buf) return false;
        void * base = ggml_backend_buffer_get_base(buf);
        if (!base) return false;
        ggml_tensor & s = srcs[i];
        ggml_tensor & d = dsts[i];
        std::memset(&s, 0, sizeof(s));
        std::memset(&d, 0, sizeof(d));
        s.type = GGML_TYPE_I8;
        d.type = GGML_TYPE_I8;
        s.ne[0] = static_cast<int64_t>(c.bytes); s.ne[1] = 1; s.ne[2] = 1; s.ne[3] = 1;
        d.ne[0] = static_cast<int64_t>(c.bytes); d.ne[1] = 1; d.ne[2] = 1; d.ne[3] = 1;
        s.nb[0] = 1; s.nb[1] = c.bytes; s.nb[2] = c.bytes; s.nb[3] = c.bytes;
        d.nb[0] = 1; d.nb[1] = c.bytes; d.nb[2] = c.bytes; d.nb[3] = c.bytes;
        s.buffer = buf;
        d.buffer = buf;
        s.data = static_cast<uint8_t *>(base) + c.src_off;
        d.data = static_cast<uint8_t *>(base) + c.dst_off;
        src_ptrs.push_back(&s);
        dst_ptrs.push_back(&d);
    }
    if (!src_ptrs.empty()) {
        ggml_backend_tensor_copy_n(src_ptrs.data(), dst_ptrs.data(), src_ptrs.size());
    }
    return true;
}

} // namespace stream_moe
