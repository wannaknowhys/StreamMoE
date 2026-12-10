# StreamMoE route-B engine sources (parent repo src/), compiled into llama.
# Included (OPTIONAL) from vendored src/CMakeLists.txt; active only for route_b features.
# Exported symbols in src/server/route_b_inject.h use LLAMA_API so llama-common
# / tools can consume them cleanly in both static and BUILD_SHARED_LIBS=ON builds
# without a circular dependency between llama and llama-common.
if(STREAM_MOE_FEATURES MATCHES "route_b")
    set(STREAM_MOE_SRC ${CMAKE_CURRENT_SOURCE_DIR}/../../../src)
    target_include_directories(llama PUBLIC ${STREAM_MOE_SRC})
    target_include_directories(llama PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/src)
    # Feature frag include dirs are added globally by the root CMakeLists feature block.
    target_sources(llama PRIVATE
        ${STREAM_MOE_SRC}/server/route_b_inject.cpp
        ${STREAM_MOE_SRC}/backend/moe_backend.cpp
        ${STREAM_MOE_SRC}/backend/minigraph_exec.cpp
        ${STREAM_MOE_SRC}/backend/device_iface.cpp
        ${STREAM_MOE_SRC}/backend/mix_split.cpp
        ${STREAM_MOE_SRC}/backend/scatter_plan.cpp
        ${STREAM_MOE_SRC}/backend/scheduler.cpp
        ${STREAM_MOE_SRC}/backend/route_b_chain.cpp
        ${STREAM_MOE_SRC}/io/staging_reader.cpp
        ${STREAM_MOE_SRC}/loader/moe_loader.cpp
        ${STREAM_MOE_SRC}/loader/model_builder.cpp
        ${STREAM_MOE_SRC}/loader/topo_builder.cpp
        ${STREAM_MOE_SRC}/pool/expert_stats.cpp
        ${STREAM_MOE_SRC}/pool/ple_cache.cpp)
    # Async DIO backend by platform: IOCP (Windows) vs io_uring/io_submit/pread (POSIX).
    if(WIN32)
        target_sources(llama PRIVATE ${STREAM_MOE_SRC}/io/async_dio_win.cpp)
        target_link_libraries(llama PRIVATE ws2_32 advapi32 synchronization)
    else()
        target_compile_definitions(llama PRIVATE STREAMMOE_BUILD_VIA_SCRIPT=1)
        target_sources(llama PRIVATE ${STREAM_MOE_SRC}/io/async_dio_posix.cpp)
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
            find_path(STREAM_MOE_LIBURING_INCLUDE_DIR liburing.h)
            find_library(STREAM_MOE_LIBURING_LIBRARY NAMES liburing.a uring)
            if(STREAM_MOE_LIBURING_INCLUDE_DIR AND STREAM_MOE_LIBURING_LIBRARY)
                message(STATUS "StreamMoE: enabling Linux io_uring (${STREAM_MOE_LIBURING_LIBRARY})")
                target_include_directories(llama PRIVATE ${STREAM_MOE_LIBURING_INCLUDE_DIR})
                target_compile_definitions(llama PRIVATE STREAM_MOE_HAVE_IO_URING=1)
                target_link_libraries(llama PRIVATE ${STREAM_MOE_LIBURING_LIBRARY})
            else()
                message(WARNING "StreamMoE: liburing not found (install liburing-dev to enable io_uring); Linux async DIO will fall back to io_submit -> pread")
            endif()
        endif()
    endif()
endif()
