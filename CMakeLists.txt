# StreamMoE build rules (single source of truth for the build).
# Consumed via cmake: Windows -> cmake -G Ninja + ninja (build.bat); Linux -> cmake + ninja/make (Makefile).
# Pre-req: vendored libllama libs in <build>/<tag>/llama-build (see `llamalibs`).

cmake_minimum_required(VERSION 3.20)
project(stream_moe CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(STREAM_MOE_OPENMP "Enable OpenMP flag on POSIX builds" ON)

if(WIN32)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fopenmp -D_CRT_SECURE_NO_WARNINGS -DUNICODE -D_UNICODE")
else()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DSTREAMMOE_BUILD_VIA_SCRIPT=1")
    if(STREAM_MOE_OPENMP)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fopenmp")
    endif()
    set(CMAKE_INSTALL_RPATH "$ORIGIN")
    set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
endif()

add_compile_options(-Wall -Wextra -Wno-unused-parameter)

find_package(Threads REQUIRED)

# vendored libllama build dir produced by `llamalibs` (cmake+ninja over third_party/llama.cpp)
set(LLAMA_BUILD_DIR "${CMAKE_CURRENT_BINARY_DIR}/../llama-build" CACHE PATH "vendored libllama build directory")
# OpenMP runtime library (Windows/clang); pass via -DSTREAMMOE_LIBOMP=...
set(STREAMMOE_LIBOMP "" CACHE FILEPATH "path to libomp.lib (Windows clang)")

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/../bin")

if(WIN32)
    set(ASYNC_DIO_SRC src/io/async_dio_win.cpp)
else()
    set(ASYNC_DIO_SRC src/io/async_dio_posix.cpp)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        find_path(STREAM_MOE_LIBURING_INCLUDE_DIR liburing.h)
        find_library(STREAM_MOE_LIBURING_LIBRARY NAMES liburing.a uring)
    endif()
endif()

set(CORE_SRCS
    src/common/crash.cpp
    src/backend/moe_backend.cpp
    src/backend/minigraph_exec.cpp
    src/backend/scheduler.cpp
    src/io/staging_reader.cpp
    src/loader/moe_loader.cpp
    src/pool/expert_stats.cpp
    src/profile/profiler.cpp
    ${ASYNC_DIO_SRC}
)

function(streammoe_inc tgt)
    target_include_directories(${tgt} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/ggml/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/ggml/src
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/src
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/vendor)
    if(NOT WIN32 AND STREAM_MOE_LIBURING_INCLUDE_DIR AND STREAM_MOE_LIBURING_LIBRARY)
        target_include_directories(${tgt} PRIVATE ${STREAM_MOE_LIBURING_INCLUDE_DIR})
        target_compile_definitions(${tgt} PRIVATE STREAM_MOE_HAVE_IO_URING=1)
        target_link_libraries(${tgt} PRIVATE ${STREAM_MOE_LIBURING_LIBRARY})
    endif()
    target_link_libraries(${tgt} PRIVATE Threads::Threads)
endfunction()

function(streammoe_target tgt)
    streammoe_inc(${tgt})
    set(_is_shared OFF)
    if(EXISTS "${LLAMA_BUILD_DIR}/bin/llama.dll" OR EXISTS "${LLAMA_BUILD_DIR}/bin/libllama.so" OR EXISTS "${LLAMA_BUILD_DIR}/bin/libllama.dylib")
        set(_is_shared ON)
        target_compile_definitions(${tgt} PRIVATE LLAMA_SHARED GGML_SHARED)
        if(NOT EXISTS "${LLAMA_BUILD_DIR}/ggml/src/ggml-cpu.lib" AND NOT EXISTS "${LLAMA_BUILD_DIR}/ggml/src/libggml-cpu.a")
            target_compile_definitions(${tgt} PRIVATE GGML_BACKEND_DL)
        endif()
    endif()
    if(WIN32)
        target_link_libraries(${tgt} PRIVATE
            "${LLAMA_BUILD_DIR}/src/llama.lib"
            "${LLAMA_BUILD_DIR}/ggml/src/ggml.lib"
            "${LLAMA_BUILD_DIR}/ggml/src/ggml-base.lib"
            ws2_32 advapi32 synchronization)
        if(EXISTS "${LLAMA_BUILD_DIR}/ggml/src/ggml-cpu.lib")
            target_link_libraries(${tgt} PRIVATE "${LLAMA_BUILD_DIR}/ggml/src/ggml-cpu.lib")
        endif()
        if(STREAMMOE_LIBOMP)
            target_link_libraries(${tgt} PRIVATE "${STREAMMOE_LIBOMP}")
        endif()
    else()
        if(_is_shared AND EXISTS "${LLAMA_BUILD_DIR}/bin/libllama.so")
            target_link_libraries(${tgt} PRIVATE
                "${LLAMA_BUILD_DIR}/bin/libllama.so"
                "${LLAMA_BUILD_DIR}/bin/libggml.so"
                "${LLAMA_BUILD_DIR}/bin/libggml-base.so"
                ${CMAKE_DL_LIBS})
        elseif(_is_shared AND EXISTS "${LLAMA_BUILD_DIR}/bin/libllama.dylib")
            target_link_libraries(${tgt} PRIVATE
                "${LLAMA_BUILD_DIR}/bin/libllama.dylib"
                "${LLAMA_BUILD_DIR}/bin/libggml.dylib"
                "${LLAMA_BUILD_DIR}/bin/libggml-base.dylib"
                ${CMAKE_DL_LIBS})
        else()
            target_link_libraries(${tgt} PRIVATE
                "${LLAMA_BUILD_DIR}/src/libllama.a"
                "${LLAMA_BUILD_DIR}/ggml/src/libggml.a"
                "${LLAMA_BUILD_DIR}/ggml/src/libggml-base.a"
                ${CMAKE_DL_LIBS})
            if(EXISTS "${LLAMA_BUILD_DIR}/ggml/src/libggml-cpu.a")
                target_link_libraries(${tgt} PRIVATE "${LLAMA_BUILD_DIR}/ggml/src/libggml-cpu.a")
            endif()
        endif()
    endif()
endfunction()

# ---- unit tests ----
enable_testing()

# test_async_dio_engine: cross-platform async DIO batch submit/wait verification
# (Windows IOCP; Linux io_uring -> io_submit -> pread fallback tiers).
add_executable(test_async_dio_engine ${ASYNC_DIO_SRC} tests/test_async_dio_engine.cpp)
streammoe_inc(test_async_dio_engine)
if(WIN32)
    target_link_libraries(test_async_dio_engine PRIVATE synchronization)
endif()
add_test(NAME test_async_dio_engine COMMAND test_async_dio_engine WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(test_moe_loader src/loader/model_builder.cpp src/loader/topo_builder.cpp src/io/staging_reader.cpp src/loader/moe_loader.cpp src/convert/writer.cpp tests/test_moe_loader.cpp)
streammoe_target(test_moe_loader)
add_test(NAME test_moe_loader COMMAND test_moe_loader WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(test_profiler src/profile/profiler.cpp tests/test_profiler.cpp)
streammoe_inc(test_profiler)
add_test(NAME test_profiler COMMAND test_profiler WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(test_scheduler src/backend/scheduler.cpp src/io/staging_reader.cpp ${ASYNC_DIO_SRC} src/pool/expert_stats.cpp tests/test_scheduler.cpp)
streammoe_inc(test_scheduler)
if(WIN32)
    target_link_libraries(test_scheduler PRIVATE synchronization)
endif()
add_test(NAME test_scheduler COMMAND test_scheduler WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(sim_scheduler src/backend/scheduler.cpp src/io/staging_reader.cpp ${ASYNC_DIO_SRC} src/pool/expert_stats.cpp tests/sim_scheduler.cpp)
streammoe_inc(sim_scheduler)
if(WIN32)
    target_link_libraries(sim_scheduler PRIVATE synchronization)
endif()

add_executable(test_slot tests/test_slot.cpp)
streammoe_inc(test_slot)
if(WIN32)
    target_link_libraries(test_slot PRIVATE synchronization)
endif()
add_test(NAME test_slot COMMAND test_slot WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

# test_mix_plan: pure mixed-region split planner, no llama dependency.
add_executable(test_mix_plan src/backend/mix_split.cpp tests/test_mix_plan.cpp)
streammoe_inc(test_mix_plan)
add_test(NAME test_mix_plan COMMAND test_mix_plan WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

# test_scatter_plan: pure bucket scatter planner (token reorder + acc runs),
# no llama dependency.
add_executable(test_scatter_plan src/backend/scatter_plan.cpp tests/test_scatter_plan.cpp)
streammoe_inc(test_scatter_plan)
add_test(NAME test_scatter_plan COMMAND test_scatter_plan WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

# test_device_cuda: async DMA through the dynamic device interface (Phase 2).
# Built for every tag; loads available backends at runtime via
# ggml_backend_load_all() (DLLs when GGML_BACKEND_DL=ON, or linked static
# backend archives below when present). If CUDA0 is absent at runtime, it
# prints SKIP and exits 0; otherwise it exercises the real P100 path.
add_executable(test_device_cuda src/backend/device_iface.cpp tests/test_device_cuda.cpp)
streammoe_target(test_device_cuda)
if(EXISTS "${LLAMA_BUILD_DIR}/ggml/src/ggml-cuda/ggml-cuda.lib")
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(test_device_cuda PRIVATE
        "${LLAMA_BUILD_DIR}/ggml/src/ggml-cuda/ggml-cuda.lib"
        CUDA::cudart CUDA::cublas CUDA::cuda_driver)
elseif(EXISTS "${LLAMA_BUILD_DIR}/ggml/src/ggml-cuda/libggml-cuda.a")
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(test_device_cuda PRIVATE
        "${LLAMA_BUILD_DIR}/ggml/src/ggml-cuda/libggml-cuda.a"
        CUDA::cudart CUDA::cublas CUDA::cuda_driver)
endif()
if(EXISTS "${LLAMA_BUILD_DIR}/ggml/src/ggml-vulkan/ggml-vulkan.lib")
    find_package(Vulkan REQUIRED)
    target_link_libraries(test_device_cuda PRIVATE
        "${LLAMA_BUILD_DIR}/ggml/src/ggml-vulkan/ggml-vulkan.lib"
        Vulkan::Vulkan)
elseif(EXISTS "${LLAMA_BUILD_DIR}/ggml/src/ggml-vulkan/libggml-vulkan.a")
    find_package(Vulkan REQUIRED)
    target_link_libraries(test_device_cuda PRIVATE
        "${LLAMA_BUILD_DIR}/ggml/src/ggml-vulkan/libggml-vulkan.a"
        Vulkan::Vulkan)
endif()
add_test(NAME test_device_cuda COMMAND test_device_cuda WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

# ---- converter (pure C++; replaces tools/stream_moe_layout.js + convertd) ----
add_executable(stream_moe_convert
    src/convert/main.cpp
    src/convert/writer.cpp
    src/loader/model_builder.cpp)
streammoe_target(stream_moe_convert)
