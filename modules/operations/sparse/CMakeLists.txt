# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

sushiblas_add_module(
    NAME sparse
    LAYER operations
    DEVICE_SOURCES
        axpyi.cpp
        doti.cpp
        gthr.cpp
        gthrz.cpp
        roti.cpp
        sctr.cpp
        spmm.cpp
        spmv.cpp
        spsymv.cpp
        sptrsv.cpp
    DEPENDS
        core
        arithmetic
        tensor
        sparse_storage
        engine
        operands
    PRIVATE_DEPENDS
        blas_kernels
        blas_seam_kernels
        launch
        reduction
        sparse_kernels)

sushiblas_add_test_program(
    MODULE sparse
    TESTS
        test_accumulator_size.cpp
        test_index_check.cpp
        test_sparse_matrix_operand.cpp
        test_sparse_vector_operand.cpp
    DEVICE_TESTS
        test_sparse/test_sparse_level1.cpp
        test_sparse/test_sparse_recording.cpp
        test_sparse/test_sparse_spmm.cpp
        test_sparse/test_sparse_spmv.cpp
        test_sparse/test_sparse_spsymv.cpp
        test_sparse/test_sparse_sptrsv.cpp
        test_sparse/test_sparse_validation.cpp
        test_sparse/test_sparse_row_product_part.cpp
        test_sparse/test_sparse_shared_fold.cpp
    DEVICE_BENCHMARKS
        benchmark_sparse.cpp)
