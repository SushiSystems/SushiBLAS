# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

sushiblas_add_module(
    NAME reductions
    LAYER operations
    DEVICE_SOURCES
        argmax.cpp
        argmax_along.cpp
        argmin.cpp
        asum.cpp
        count_nonfinite.cpp
        logsumexp.cpp
        max.cpp
        max_along.cpp
        mean.cpp
        mean_spatial.cpp
        min.cpp
        min_along.cpp
        nrm2.cpp
        prod.cpp
        std.cpp
        sum.cpp
        sum_along.cpp
        top_k_mask_along.cpp
        var.cpp
    DEPENDS
        core
        launch
        reduction
        reference
        tensor
        engine
        operands
    PRIVATE_DEPENDS
        index_kernels)

sushiblas_add_test_program(
    MODULE reductions
    TESTS
        test_arg_axis_reduction.cpp
        test_axis_split_fold.cpp
        test_planned_partials.cpp
        test_reduction_lender.cpp
        test_reductions/test_count_nonfinite.cpp
        test_reductions/test_count_nonfinite_shared_fold.cpp
        test_reductions/test_graph.cpp
        test_reductions/test_mean_spatial.cpp
        test_reductions/test_reductions.cpp
        test_reductions/test_refusals.cpp
        test_reductions/test_scratch_buffer.cpp
        test_reductions/test_sum_edge_cases.cpp
        test_reductions/test_top_k_mask_along.cpp
    DEVICE_TESTS
        test_arg_reduction.cpp
        test_centred_reduction.cpp
        test_folding_reduction.cpp
        test_reductions/test_axis_reductions.cpp
        test_reductions/test_max_min_nan.cpp
        test_reductions/test_reduce_segments.cpp
        test_reductions/test_reduction_determinism.cpp
        test_reductions/test_sum_shared_fold.cpp
        test_scalar_reduction.cpp
    DEVICE_BENCHMARKS
        benchmark_reductions.cpp
    COMPILE_CHECKS
        compile_count_in_input_dtype.cpp
        compile_count_result.cpp
        compile_dispatch.cpp
        compile_finalize_width.cpp
        compile_index_result.cpp
        compile_reduce_identity_finalize.cpp
        compile_reduce_identity_transform.cpp
        compile_reduction_scratch.cpp
        compile_reduction_spans.cpp
        compile_reduction_task.cpp
        compile_reductions_log_category.cpp
        compile_span_reduction.cpp
        compile_value_result.cpp)
