# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

sushiblas_add_module(
    NAME sparse_kernels
    LAYER kernels
    INTERNAL
    DEPENDS
        core
        arithmetic
        launch
        reduction
        reference
        substitution
        blas_seam_kernels
        blas_kernels)

sushiblas_add_test_program(
    MODULE sparse_kernels
    TESTS
        reference/test_level1.cpp
        reference/test_spmm.cpp
        reference/test_spmv.cpp
        reference/test_spsymv.cpp
        reference/test_sptrsv.cpp
        reference/test_structure.cpp
        test_csr_pattern.cpp
        test_csr_row_fold.cpp
        test_csr_row_lanes.cpp
        test_index_list.cpp
        test_rhs_index.cpp
        test_row_block_index.cpp
        test_sparse_row_product_split.cpp
        test_triangle_index.cpp
        sycl/test_csc_solve_rows.cpp
        sycl/test_csr_solve_rows.cpp
    DEVICE_TESTS
        sycl/test_csc_gather.cpp
        sycl/test_csc_view.cpp
        sycl/test_level1.cpp
        sycl/test_row_blocks.cpp
        sycl/test_spmm.cpp
        sycl/test_spmv.cpp
        sycl/test_spsymv.cpp
        sycl/test_sptrsv.cpp
        sycl/test_sptrsv_by_columns.cpp
        sycl/test_sptrsv_levels.cpp
        sycl/test_sptrsv_sweep.cpp
    COMPILE_CHECKS
        compile_sparse_kernels_log_category.cpp
        compile_sparse.cpp
        sycl/compile_solve_row.cpp)
