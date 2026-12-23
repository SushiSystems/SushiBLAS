# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

sushiblas_add_module(
    NAME reduction
    LAYER foundation
    DEPENDS
        arithmetic
        launch)

sushiblas_add_test_program(
    MODULE reduction
    TESTS
        test_leaf_fold.cpp
        test_leaf_fold_split.cpp
        test_leaf_term_reads.cpp
        test_magnitude_key.cpp
        test_wide_term_read.cpp
    DEVICE_TESTS
        test_leaf_fold_kernels.cpp
        test_reduce_1d.cpp
        test_reduce_axis.cpp)
