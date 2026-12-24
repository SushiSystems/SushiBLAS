# SushiBLASFloatingPoint.cmake
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# SushiBLASFloatingPoint.cmake — the floating-point model as a target.
#
# Single responsibility: define an INTERFACE target `sushiblas_floating_point`
# that compiles the tree with the precise floating-point model. icpx and icx
# default to the fast model, which lets the compiler and the OpenCL CPU JIT
# reorder and contract a kernel's sums, so two kernels that write one sum in
# one order can still round it differently. Under the precise model the
# compiler keeps a sum as the source writes it. The OpenCL CPU JIT still adds
# a loop of plain sums in lanes; modules/foundation/arithmetic/README.md says
# how a kernel keeps its order there. BuildPolicy.cmake applies the target to
# this tree only; a consumer compiling the kernel headers chooses its own model.

add_library(sushiblas_floating_point INTERFACE)

if(CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM|Clang")
    if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        target_compile_options(sushiblas_floating_point INTERFACE /fp:precise)
    else()
        target_compile_options(sushiblas_floating_point INTERFACE -ffp-model=precise)
    endif()
endif()
