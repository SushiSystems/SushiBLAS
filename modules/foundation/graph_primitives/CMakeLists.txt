# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

sushiblas_add_module(
    NAME graph_primitives
    LAYER foundation
    SOURCES
        host_double_space.cpp
    DEVICE_SOURCES
        counting_sort.cpp
        prefix_scan.cpp
    DEPENDS
        core
        arithmetic)

sushiblas_add_test_program(
    MODULE graph_primitives
    TESTS
        test_combiners.cpp
        test_element_window.cpp
        test_argument_checks.cpp
        test_node_stamper.cpp
        test_primitive_options.cpp
        test_primitive_recorder.cpp
        test_fixed_order_fold.cpp
        test_fixed_order_reduce.cpp
        test_fixed_order_scan.cpp
        test_host_buffer.cpp
        test_host_primitive_recorder.cpp
        test_scratch_region.cpp
        test_invalid_graph.cpp
        test_radix_plan.cpp
        test_reduce_close.cpp
        test_reduce_levels.cpp
        test_scan_passes.cpp
        test_segment_fold.cpp
        test_sort_resolution.cpp
    DEVICE_TESTS
        test_counting_sort.cpp
        test_runtime_primitive_recorder.cpp
        test_prefix_scan.cpp
        test_reduce/test_device_sized_reduce.cpp
        test_reduce/test_reduce.cpp
        test_segmented_reduce.cpp
    COMPILE_CHECKS
        compile_combiners.cpp)
