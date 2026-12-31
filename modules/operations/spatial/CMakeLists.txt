# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

sushiblas_add_module(
    NAME spatial
    LAYER operations
    DEVICE_SOURCES
        broadcast.cpp
        channels.cpp
        col2im.cpp
        convolution.cpp
        convolution_backward.cpp
        convolution_weights_backward.cpp
        im2col.cpp
        pool_avg.cpp
        pool_max.cpp
        pool_max_backward.cpp
        upsample_bilinear.cpp
        upsample_nearest.cpp
        window_dot.cpp
        window_dot_weights_backward.cpp
    DEPENDS
        core
        geometry
        tensor
        engine
    PRIVATE_DEPENDS
        blas
        cost
        launch
        operands
        reduction
        spatial_kernels)

sushiblas_add_test_program(
    MODULE spatial
    TESTS
        test_spatial/test_graph.cpp
        test_spatial/test_spatial_broadcast.cpp
        test_spatial/test_spatial_channels.cpp
        test_spatial/test_spatial_col2im.cpp
        test_spatial/test_spatial_convolution.cpp
        test_spatial/test_spatial_determinism.cpp
        test_spatial/test_spatial_half.cpp
        test_spatial/test_spatial_im2col.cpp
        test_spatial/test_spatial_overlap.cpp
        test_spatial/test_spatial_pool_avg.cpp
        test_spatial/test_spatial_pool_max.cpp
        test_spatial/test_spatial_upsample.cpp
        test_spatial/test_spatial_upsample_bilinear.cpp
        test_spatial/test_spatial_window_dot.cpp
        test_spatial/test_spatial_window_part.cpp
        test_window.cpp
        test_window_part_parameters.cpp
    BENCHMARKS
        benchmark_convolution_gradients.cpp
        benchmark_spatial.cpp)
