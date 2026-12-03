// StreamMoE route-B extension: expose the host mapping of a vulkan buffer when
// it is host-visible (DEVICE_LOCAL|HOST_VISIBLE vidmem / rebar BAR1). The
// route-B expert pool reads/writes VRAM-resident expert weights straight from
// the host through this pointer. Returns nullptr for non-host-visible buffers
// (allocation fell back to pure device-local memory).
void * stmoe_vk_buffer_host_ptr(ggml_backend_buffer_t buffer) {
    if (buffer == nullptr || buffer->context == nullptr) {
        return nullptr;
    }
    auto * ctx = static_cast<ggml_backend_vk_buffer_context *>(buffer->context);
    return ctx->dev_buffer ? ctx->dev_buffer->ptr : nullptr;
}
