# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

set(ASCEND_ROOT "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "Path to Ascend root directory")
add_library(Ascend::ascendcl UNKNOWN IMPORTED)
set_target_properties(Ascend::ascendcl PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${ASCEND_ROOT}/include"
    IMPORTED_LOCATION "${ASCEND_ROOT}/lib64/libascendcl.so"
)
add_library(trans STATIC
    ascend_device.cc
    ascend_buffer.cc
    ascend_event.cc
    ascend_stream.cc
)
if(ASCEND_SUPPORTS_REGISTER_PIN)
    target_compile_definitions(trans PRIVATE ASCEND_SUPPORTS_REGISTER_PIN=1)
endif()
include(CMakePushCheckState)
include(CheckCXXSourceCompiles)
cmake_push_check_state(RESET)
set(CMAKE_REQUIRED_INCLUDES "${ASCEND_ROOT}/include")
set(CMAKE_REQUIRED_LIBRARIES ascendcl)
set(CMAKE_REQUIRED_LINK_OPTIONS "-L${ASCEND_ROOT}/lib64" "-Wl,-rpath-link,${ASCEND_ROOT}/lib64")
check_cxx_source_compiles("
#include <acl/acl_rt.h>
#include <cstddef>
int main() {
    aclrtMemLocation hostLoc = {};
    hostLoc.type = ACL_MEM_LOCATION_TYPE_HOST;
    hostLoc.id = 0;
    aclrtMemLocation devLoc = {};
    devLoc.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    devLoc.id = 0;
    aclrtMemcpyBatchAttr attr = {};
    attr.srcLoc = hostLoc;
    attr.dstLoc = devLoc;
    size_t attrIdx = 0;
    size_t failIdx = 0;
    void* dst = nullptr;
    void* src = nullptr;
    size_t sz = 0;
    aclrtStream stream = nullptr;
    (void)aclrtMemcpyBatchAsync(&dst, &sz, &src, &sz, 1, &attr, &attrIdx, 1, &failIdx, stream);
    return 0;
}
" UCM_ASCEND_HAS_MEMCPY_BATCH_ASYNC)
cmake_pop_check_state()
if(UCM_ASCEND_HAS_MEMCPY_BATCH_ASYNC)
    message(STATUS "Ascend runtime supports aclrtMemcpyBatchAsync; enabling batched H2D/D2H copies")
    target_compile_definitions(trans PRIVATE UCM_ASCEND_HAS_MEMCPY_BATCH_ASYNC=1)
else()
    message(STATUS "Ascend runtime does not support aclrtMemcpyBatchAsync; using aclrtMemcpyAsync")
endif()
if(UCM_RUNTIME_ASCEND_IO_AGGREGATION OR UCM_RUNTIME_ASCEND_SDMA_DIRECT)
    set(ASCEND_ARCH_DIR "${ASCEND_ROOT}/aarch64-linux" CACHE PATH
        "Path to Ascend architecture-specific directory")
    set(ASCEND_PKG_INCLUDE_DIR "${ASCEND_ARCH_DIR}/pkg_inc" CACHE PATH
        "Path to Ascend package include directory")
    set(ASCEND_FFTS_INCLUDE_DIR "${ASCEND_ARCH_DIR}/pkg_inc/runtime" CACHE PATH
        "Path to Ascend FFTS include directory")
    set(ASCEND_TOOLCHAIN_INCLUDE_DIR "${ASCEND_ARCH_DIR}/pkg_inc/toolchain" CACHE PATH
        "Path to Ascend toolchain include directory")
    set(ASCEND_PROFILING_INCLUDE_DIR "${ASCEND_ARCH_DIR}/pkg_inc/profiling" CACHE PATH
        "Path to Ascend profiling include directory")
    set(ASCEND_RUNTIME_LIBRARY "${ASCEND_ARCH_DIR}/lib64/libruntime.so" CACHE FILEPATH
        "Path to Ascend runtime library")
    if(NOT EXISTS "${ASCEND_RUNTIME_LIBRARY}")
        message(FATAL_ERROR
            "RUNTIME_ENVIRONMENT=${RUNTIME_ENVIRONMENT} requires libruntime: ${ASCEND_RUNTIME_LIBRARY}")
    endif()
    if(NOT EXISTS "${ASCEND_FFTS_INCLUDE_DIR}/runtime/rt_ffts_plus.h"
        AND NOT EXISTS "${ASCEND_FFTS_INCLUDE_DIR}/rt_external_ffts.h")
        message(FATAL_ERROR
            "RUNTIME_ENVIRONMENT=${RUNTIME_ENVIRONMENT} requires FFTS headers in: ${ASCEND_FFTS_INCLUDE_DIR}")
    endif()
    if(NOT EXISTS "${ASCEND_TOOLCHAIN_INCLUDE_DIR}/prof_api.h")
        message(FATAL_ERROR
            "RUNTIME_ENVIRONMENT=${RUNTIME_ENVIRONMENT} requires Ascend toolchain headers in: ${ASCEND_TOOLCHAIN_INCLUDE_DIR}")
    endif()
    if(NOT EXISTS "${ASCEND_PROFILING_INCLUDE_DIR}/prof_common.h")
        message(FATAL_ERROR
            "RUNTIME_ENVIRONMENT=${RUNTIME_ENVIRONMENT} requires Ascend profiling headers in: ${ASCEND_PROFILING_INCLUDE_DIR}")
    endif()
    target_sources(trans PRIVATE
        ffts/ffts_sdma_dispatcher.cc
    )
    if(UCM_RUNTIME_ASCEND_IO_AGGREGATION)
        target_sources(trans PRIVATE
            io_aggregation/ascend_io_aggregation_stream.cc
            io_aggregation/ascend_shard_io_aggregator.cc
        )
    endif()
    if(UCM_RUNTIME_ASCEND_SDMA_DIRECT)
        target_sources(trans PRIVATE
            sdma_direct/ascend_sdma_direct_stream.cc
            sdma_direct/ascend_sdma_direct_copier.cc
        )
    endif()
    target_include_directories(trans PUBLIC
        "${ASCEND_FFTS_INCLUDE_DIR}"
        "${ASCEND_PKG_INCLUDE_DIR}"
        "${ASCEND_TOOLCHAIN_INCLUDE_DIR}"
        "${ASCEND_PROFILING_INCLUDE_DIR}"
    )
    target_link_libraries(trans PUBLIC "${ASCEND_RUNTIME_LIBRARY}")
endif()
target_link_libraries(trans PUBLIC
    fmt
    Ascend::ascendcl
)
