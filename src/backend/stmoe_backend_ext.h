#pragma once

// Stable C ABI for optional backend extensions queried through
// ggml_backend_reg_get_proc_address(reg, STMOE_BACKEND_EXT_PROC_NAME).
// Allows the core StreamMoE binary to consume ReBAR host pointers, pinned host
// registration, and async DMA queues from dynamically loaded backend DLLs
// (ggml-vulkan.dll, ggml-cuda.dll, ...) without static links or backend-pair
// boilerplate.

#include "ggml-backend.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define STMOE_BACKEND_EXT_VERSION 1u
#define STMOE_BACKEND_EXT_PROC_NAME "stmoe_backend_ext"

typedef struct stmoe_backend_ext {
    uint32_t version;
    void * (*buffer_host_ptr)(ggml_backend_buffer_t buffer);
    bool   (*host_register)(void * ptr, size_t bytes);
    void   (*host_unregister)(void * ptr);
    void * (*dma_read_async)(void * buffer, size_t off, void * dst, size_t bytes);
    void * (*dma_write_async)(void * buffer, size_t off, const void * src, size_t bytes);
    bool   (*dma_wait)(void * token);
    bool   (*dma_poll)(void * token);
} stmoe_backend_ext_t;
