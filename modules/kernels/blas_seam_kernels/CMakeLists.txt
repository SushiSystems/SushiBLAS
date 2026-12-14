# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

sushiblas_add_module(
    NAME blas_seam_kernels
    LAYER kernels
    SOURCES
        sycl/level3/gemm_log.cpp
    DEPENDS
        core
        arithmetic
        launch
        reduction
        reference)

sushiblas_add_test_program(
    MODULE blas_seam_kernels
    TESTS
        level3/test_channel_bias_epilogue.cpp
        level3/test_gemm_depth_slice_plan.cpp
        level3/test_gemm_depth_split_plan.cpp
        level3/test_gemm_epilogue.cpp
        level3/test_gemm_joint_matrix_tile.cpp
        level3/test_gemm_operand_traits.cpp
        level3/test_gemm_strategy.cpp
        level3/test_gemm_tile_candidates.cpp
        level3/test_gemm_tile_catalog.cpp
        level3/test_gemm_tile_choice.cpp
        level3/test_gemm_tile_fetch.cpp
        level3/test_gemm_tile_pipeline.cpp
        level3/test_gemm_tile_shape.cpp
        level3/test_gemm_tile_table.cpp
        level3/test_packed_product_plan.cpp
        level3/test_product_plan.cpp
        level3/test_product_split.cpp
        reference/level3/test_gemm.cpp
        sycl/level3/test_gemm_depth_split.cpp
        sycl/level3/test_gemm_log.cpp
        sycl/level3/test_gemm_staging.cpp
        sycl/level3/test_gemm_store.cpp
        sycl/level3/test_memory_store.cpp
        sycl/level3/test_packed_micro_kernel.cpp
        sycl/level3/test_packed_panel.cpp
        test_band_access.cpp
        test_conjugation.cpp
        test_extent_index.cpp
        test_gemm_index.cpp
        test_givens.cpp
        test_modified_givens.cpp
        test_operand_access.cpp
        test_packed_access.cpp
        test_packed_product_index.cpp
        test_row_cursor.cpp
        test_symmetric_access.cpp
        test_symmetric_row.cpp
    DEVICE_TESTS
        sycl/level3/test_gemm.cpp
        sycl/level3/test_gemm_accessed_packed.cpp
        sycl/level3/test_gemm_block_bricks.cpp
        sycl/level3/test_gemm_depth_sliced.cpp
        sycl/level3/test_gemm_joint_matrix.cpp
        sycl/level3/test_gemm_local_tiled.cpp
        sycl/level3/test_gemm_no_local.cpp
        sycl/level3/test_gemm_packed.cpp
        sycl/level3/test_packed_product.cpp
        sycl/level3/test_run_product.cpp
        sycl/level3/test_stored_product.cpp
    COMPILE_CHECKS
        compile_blas_seam_kernels_log_category.cpp)
