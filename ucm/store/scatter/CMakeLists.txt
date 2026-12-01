set(UCM_SCATTER_INSTALL_TARGETS scatterstore)

if(UCM_RUNTIME_ASCEND_FAMILY)
    if(NOT ASCEND_HOME_PATH)
        if(DEFINED ENV{ASCEND_HOME_PATH})
            set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
        elseif(ASCEND_ROOT)
            set(ASCEND_HOME_PATH ${ASCEND_ROOT})
        else()
            set(ASCEND_HOME_PATH /usr/local/Ascend/ascend-toolkit/latest)
        endif()
    endif()

    if(EXISTS ${ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake)
        set(ASCENDC_CMAKE_DIR ${ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake)
    elseif(EXISTS ${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake)
        set(ASCENDC_CMAKE_DIR ${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake)
    else()
        message(FATAL_ERROR "ascendc_kernel_cmake was not found under ${ASCEND_HOME_PATH}")
    endif()

    set(ASCEND_CANN_PACKAGE_PATH ${ASCEND_HOME_PATH})
    if(NOT SOC_VERSION)
        if(DEFINED ENV{SOC_VERSION} AND NOT "$ENV{SOC_VERSION}" STREQUAL "")
            set(SOC_VERSION $ENV{SOC_VERSION})
        elseif(RUNTIME_ENVIRONMENT STREQUAL "ascend-a3")
            set(SOC_VERSION ascend910_9392)
        elseif(RUNTIME_ENVIRONMENT STREQUAL "ascend-a5")
            set(SOC_VERSION ascend910_9599)
        else()
            set(SOC_VERSION ascend910b3)
        endif()
    endif()
    message(STATUS "ScatterStore AscendC SOC_VERSION=${SOC_VERSION}")
    include(${ASCENDC_CMAKE_DIR}/ascendc.cmake)
    set(CMAKE_SKIP_RPATH OFF)
    set(CMAKE_SKIP_BUILD_RPATH OFF)

    ascendc_library(ucm_compact_copy_kernels SHARED
        csrc/op_kernel/compact_copy.cpp
    )

    add_library(scatterplatform STATIC cc/platform_ascend.cc)
    set_target_properties(scatterplatform PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(scatterplatform PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/cc
        ${ASCEND_HOME_PATH}/include
    )
    target_link_directories(scatterplatform PUBLIC ${ASCEND_HOME_PATH}/lib64)
    target_link_libraries(scatterplatform PUBLIC
        infra_status
        ucm_compact_copy_kernels
        ascendcl
    )

    list(APPEND UCM_SCATTER_INSTALL_TARGETS ucm_compact_copy_kernels)
elseif(RUNTIME_ENVIRONMENT STREQUAL "cuda")
    add_library(scatterplatform STATIC cc/platform_cuda.cu)
    set_target_properties(scatterplatform PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        CUDA_ARCHITECTURES "75;80;86;89;90"
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )
    target_include_directories(scatterplatform PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/cc
    )
    target_link_libraries(scatterplatform PUBLIC infra_status cudart)
else()
    message(FATAL_ERROR "ScatterStore requires Ascend or CUDA runtime")
endif()

add_library(scatterstore SHARED
    cc/memory_plan.cc
    cc/scatter_runtime.cc
    cc/scatter_store.cc
)
target_include_directories(scatterstore PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cc)
target_link_libraries(scatterstore PUBLIC
    storeintf
    infra_logger
    metrics
    scatterplatform
)
set_target_properties(scatterstore PROPERTIES
    BUILD_RPATH "${CMAKE_BINARY_DIR}/lib"
    INSTALL_RPATH "$ORIGIN;$ORIGIN/../../shared/metrics"
)

file(RELATIVE_PATH INSTALL_REL_PATH ${UCM_ROOT_DIR} ${CMAKE_CURRENT_SOURCE_DIR})
install(
    TARGETS ${UCM_SCATTER_INSTALL_TARGETS}
    LIBRARY DESTINATION ${INSTALL_REL_PATH}
    COMPONENT ucm
)
