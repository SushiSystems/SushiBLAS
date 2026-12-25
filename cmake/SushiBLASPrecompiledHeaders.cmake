# SushiBLASPrecompiledHeaders.cmake
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# The targets whose precompiled header the sources of the library and of its tests share. A device
# pass reads none a host compile wrote, so sources with kernels have a target of their own, on a
# toolchain whose device passes read one at all. docs/design/BUILD_THROUGHPUT/README.md holds what
# each one saves.

include_guard(GLOBAL)

# The SYCL interface every source with kernels reads, beside the common standard headers. It comes
# from the toolchain and from SushiRuntime's package, so no edit in this repository rebuilds it.
set(SUSHIBLAS_KERNEL_HEADERS
    <sycl/sycl.hpp>
    <SushiRuntime/api/runtime/runtime.hpp>
    <SushiRuntime/handle/bound_operands.hpp>
    <SushiRuntime/region/buffer_region.hpp>)

# sushiblas_configure_header_donor(<donor> [<argument>...])
#   Compiles <donor> as the sources that share its header, with <argument> for
#   sushiblas_apply_sycl().
function(sushiblas_configure_header_donor donor)
    sushiblas_apply_build_policy(${donor})
    sushiblas_apply_sycl(${donor} ${ARGN})
    set_target_properties(${donor} PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
endfunction()

# sushiblas_library_header_donor(<donor> [KERNELS])
#   Creates <donor> once, for the host sources of the library's modules, or with KERNELS for their
#   sources with kernels.
function(sushiblas_library_header_donor donor)
    cmake_parse_arguments(ARG "KERNELS" "" "" ${ARGN})
    if(TARGET ${donor})
        return()
    endif()
    set(kernel_headers "")
    set(units "")
    if(ARG_KERNELS)
        set(kernel_headers EXTRA ${SUSHIBLAS_KERNEL_HEADERS})
        set(units ALL_SOURCES)
    endif()
    sushi_precompile_headers_donor(${donor} ${kernel_headers}
        LINK SushiRuntime::SushiRuntime
        DEFINITIONS SUSHIBLAS_EXPORTS
        VISIBILITY_HIDDEN PIC)
    sushiblas_apply_logging(${donor} PRIVATE)
    sushiblas_configure_header_donor(${donor} ${units})
endfunction()

# sushiblas_test_header_donor(<donor> [KERNELS])
#   Creates <donor> once, for the host sources of the test objects, or with KERNELS for their
#   sources with kernels.
function(sushiblas_test_header_donor donor)
    cmake_parse_arguments(ARG "KERNELS" "" "" ${ARGN})
    if(TARGET ${donor})
        return()
    endif()
    set(kernel_headers "")
    set(units "")
    if(ARG_KERNELS)
        set(kernel_headers ${SUSHIBLAS_KERNEL_HEADERS})
        set(units ALL_SOURCES)
    endif()
    sushi_precompile_headers_donor(${donor}
        EXTRA <gtest/gtest.h> ${kernel_headers}
        LINK $<COMPILE_ONLY:sushiblas> sushiblas_internal_headers GTest::gtest)
    sushiblas_configure_header_donor(${donor} ${units})
endfunction()

# sushiblas_kernel_header(<out> LIBRARY|TESTS)
#   Sets <out> to the arguments that give the kernels of the library or of the tests their
#   precompiled header, or to nothing on a toolchain whose device passes read none.
function(sushiblas_kernel_header out user)
    set(${out} "" PARENT_SCOPE)
    sushi_sycl_precompiles_kernels(precompiles)
    if(NOT precompiles)
        return()
    endif()
    if(user STREQUAL "LIBRARY")
        sushiblas_library_header_donor(sushiblas_lib_kernel_pch KERNELS)
        set(${out} PRECOMPILED_FROM sushiblas_lib_kernel_pch PARENT_SCOPE)
    else()
        sushiblas_test_header_donor(sushiblas_test_kernel_pch KERNELS)
        set(${out} PRECOMPILED_FROM sushiblas_test_kernel_pch PARENT_SCOPE)
    endif()
endfunction()
