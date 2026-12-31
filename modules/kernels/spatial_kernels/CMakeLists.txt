# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

sushiblas_add_module(
    NAME spatial_kernels
    LAYER kernels
    INTERNAL
    DEPENDS
        core
        arithmetic
        launch
        reduction
        reference
        geometry
        blas_seam_kernels)

sushiblas_add_test_program(
    MODULE spatial_kernels
    TESTS
        test_bilinear_taps.cpp
        test_convolution_finish.cpp
        test_convolution_product.cpp
        test_filter_tap_access.cpp
        test_im2col_index.cpp
        test_phase_pixels.cpp
        test_pixel_index.cpp
        test_pool_max_index.cpp
        test_stride_phase.cpp
        test_transpose_index.cpp
        test_upsample_index.cpp
        test_window_access.cpp
        test_window_grid.cpp
        test_window_index.cpp
        test_window_split.cpp
        test_window_walk.cpp
        reference/test_broadcast.cpp
        reference/test_channels.cpp
        reference/test_col2im.cpp
        reference/test_convolution.cpp
        reference/test_im2col.cpp
        reference/test_pool_avg.cpp
        reference/test_pool_max.cpp
        reference/test_upsample.cpp
        reference/test_upsample_bilinear.cpp
        reference/test_window_dot.cpp
        reference/test_window_dot_weights.cpp
        sycl/test_window_combine.cpp
    DEVICE_TESTS
        sycl/test_broadcast.cpp
        sycl/test_channels.cpp
        sycl/test_col2im.cpp
        sycl/test_convolution.cpp
        sycl/test_im2col.cpp
        sycl/test_pool_avg.cpp
        sycl/test_pool_max.cpp
        sycl/test_upsample.cpp
        sycl/test_upsample_bilinear.cpp
        sycl/test_window_dot.cpp
        sycl/test_window_dot_weights.cpp
        sycl/test_window_kernel.cpp
    COMPILE_CHECKS
        compile_spatial.cpp)
