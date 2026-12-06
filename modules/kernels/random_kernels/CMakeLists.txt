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
        reference/test_fill.cpp
        reference/test_fill_shape.cpp
        reference/test_orthonormalize.cpp
        reference/test_poisson_params.cpp
    DEVICE_TESTS
        sycl/test_bernoulli_transform.cpp
        sycl/test_constant_transform.cpp
        sycl/test_discrete_uniform_transform.cpp
        sycl/test_exponential_transform.cpp
        sycl/test_fill.cpp
        sycl/test_log_normal_transform.cpp
        sycl/test_normal_transform.cpp
        sycl/test_orthonormalize.cpp
        sycl/test_philox.cpp
        sycl/test_philox_counter.cpp
        sycl/test_poisson.cpp
        sycl/test_poisson_transform.cpp
        sycl/test_positioned_philox_counter.cpp
        sycl/test_truncated_normal.cpp
        sycl/test_truncated_normal_transform.cpp
        sycl/test_uniform_transform.cpp
    COMPILE_CHECKS
        compile_random.cpp
        sycl/compile_philox.cpp)
