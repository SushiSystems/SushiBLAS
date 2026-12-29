# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

sushiblas_add_module(
    NAME random
    LAYER operations
    SOURCES
        rng_position_tensor.cpp
        set_seed.cpp
    DEVICE_SOURCES
        bernoulli.cpp
        constant.cpp
        discrete_uniform.cpp
        exponential.cpp
        he_normal.cpp
        he_uniform.cpp
        log_normal.cpp
        normal.cpp
        orthogonal.cpp
        poisson.cpp
        positioned_bernoulli.cpp
        shuffle.cpp
        truncated_normal.cpp
        uniform.cpp
        xavier_normal.cpp
        xavier_uniform.cpp
    DEPENDS
        core
        tensor
        engine
    PRIVATE_DEPENDS
        launch
        orthonormal
        random_kernels)

sushiblas_add_test_program(
    MODULE random
    TESTS
        test_positioned_random.cpp
        test_random/test_constant.cpp
        test_random/test_distributions.cpp
        test_random/test_fill_part.cpp
        test_random/test_graph.cpp
        test_random/test_initializers.cpp
        test_random/test_normal.cpp
        test_random/test_orthogonal.cpp
        test_random/test_random_large_lambda.cpp
        test_random/test_random_refusals.cpp
        test_random/test_random_reference.cpp
        test_random/test_shuffle.cpp
        test_random/test_uniform.cpp
        test_rng_position_tensor.cpp
    DEVICE_TESTS
        test_dispatch.cpp
    COMPILE_CHECKS
        compile_positioned_dispatch.cpp
        compile_random_log_category.cpp
    BENCHMARKS
        benchmark_random.cpp)
