# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

sushiblas_add_module(
    NAME random_kernels
    LAYER kernels
    INTERNAL
    DEPENDS
        arithmetic
        launch
        reduction
        reference
        orthonormal)

sushiblas_add_test_program(
    MODULE random_kernels
    TESTS
        reference/test_orthonormalize.cpp
    DEVICE_TESTS
        sycl/test_orthonormalize.cpp
        sycl/test_philox.cpp
        sycl/test_poisson.cpp
        sycl/test_truncated_normal.cpp
    COMPILE_CHECKS
        compile_random.cpp
        sycl/compile_philox.cpp)
