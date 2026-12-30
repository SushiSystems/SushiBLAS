# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# Benchmark-only: the argument, environment, fill, timing and table helpers every benchmark
# program shares. It is added only when SB_BUILD_BENCHMARKS is on, and then with
# SB_ENABLE_PROFILER (modules/operations/CMakeLists.txt): its profile session records through the
# profiling module.

sushiblas_add_module(
    NAME benchmark_harness
    LAYER operations
    INTERNAL
    DEPENDS
        core
        cost
        launch
        tensor
        engine
        io
        recording_graph
        blas
        profile
        profiling)

sushiblas_add_test_program(
    MODULE benchmark_harness
    TESTS
        test_benchmark_harness.cpp
        test_device_array.cpp
        test_device_identity.cpp
        test_device_span_recorder.cpp
        test_device_warmer.cpp
        test_device_warmth.cpp
        test_environment_value.cpp
        test_iteration_budget.cpp
        test_kernel_variant_log.cpp
        test_kernel_work.cpp
        test_launch_limit.cpp
        test_product_load.cpp
        test_profile_session.cpp
        test_result_session.cpp
        test_result_stream.cpp
        test_row_filter.cpp
        test_run_work_recorder.cpp
        test_steady_clock.cpp
    COMPILE_CHECKS
        compile_build_configuration.cpp
        compile_property_row.cpp
        compile_result_row.cpp)
