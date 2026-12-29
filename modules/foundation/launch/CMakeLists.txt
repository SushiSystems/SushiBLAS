# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

sushiblas_add_module(
    NAME launch
    LAYER foundation
    SOURCES
        device_policy.cpp
        kernel_variant.cpp
    DEPENDS
        core)

sushiblas_add_test_program(
    MODULE launch
    TESTS
        test_coordinate_split.cpp
        test_device_architecture.cpp
        test_device_policy.cpp
        test_double_rate.cpp
        test_element_view.cpp
        test_fast_divisor.cpp
        test_force_inline.cpp
        test_gemm_tile_pin.cpp
        test_indexed_view.cpp
        test_kernel_variant.cpp
        test_outer_groups.cpp
        test_recording_queue.cpp
        test_split_maps.cpp
        test_strided_map_split.cpp
        test_submitted_events.cpp
        test_ticketed_launch.cpp
    DEVICE_TESTS
        test_grid_barrier.cpp
        test_group_tickets.cpp
        test_kernel_group_limit.cpp
        test_launch_1d.cpp
        test_strided_map.cpp
        test_submit_nothing.cpp
    COMPILE_CHECKS
        compile_launch_log_category.cpp)
