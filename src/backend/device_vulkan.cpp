// Vulkan backend ops for the device interface (Phase 1 + 2, async DMA).
// Compiled only when GGML_VULKAN=ON (see src/cmake/stmoe_routeb_sources.cmake):
// the stmoe_vk_* symbols only exist when the vendored ggml-vulkan build
// includes the route-B frags (STREAM_MOE_ROUTE_B anchor).

#include "backend/device_iface.h"

#include <cstdint>
#include <cstdio>

// Route-B extensions defined by patches/route-b/common/stmoe_routeb_vk_hostmap.frag
// and stmoe_routeb_vk_dma.frag, included at the anchor in vendored ggml-vulkan.cpp.
// Global scope: the frags define them outside any namespace.
void* stmoe_vk_buffer_host_ptr(ggml_backend_buffer_t buffer);
void* stmoe_vk_dma_read_async(void* vram_buffer, size_t off, void* dst, size_t bytes);
void* stmoe_vk_dma_write_async(void* vram_buffer, size_t off, const void* src, size_t bytes);
bool  stmoe_vk_dma_wait(void* token);
bool  stmoe_vk_dma_poll(void* token);

namespace stream_moe {

void* stmoe_dev_vulkan_buffer_host_ptr(ggml_backend_buffer_t buffer) {
    return stmoe_vk_buffer_host_ptr(buffer);
}

void* stmoe_dev_vulkan_dma_read(void* buffer, size_t off, void* dst, size_t bytes) {
    return stmoe_vk_dma_read_async(buffer, off, dst, bytes);
}

void* stmoe_dev_vulkan_dma_write(void* buffer, size_t off, const void* src, size_t bytes) {
    return stmoe_vk_dma_write_async(buffer, off, src, bytes);
}

bool stmoe_dev_vulkan_dma_wait(stmoe_dev_dma_token_t token) {
    return stmoe_vk_dma_wait(token);
}

bool stmoe_dev_vulkan_dma_poll(stmoe_dev_dma_token_t token) {
    return stmoe_vk_dma_poll(token);
}

} // namespace stream_moe
