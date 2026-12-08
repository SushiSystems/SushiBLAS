# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

sushiblas_add_module(
    NAME operands
    LAYER engine
    DEPENDS
        core
        cost
        launch
        reduction
        substitution
        tensor
        engine)

sushiblas_add_test_program(
    MODULE operands
    TESTS
        test_argument_check.cpp
        test_blas_metadata.cpp
        test_leaf_fold_bindings.cpp
        test_matrix_operand.cpp
        test_scalar.cpp
        test_scalar_result.cpp
        test_scratch_lease.cpp
        test_vector_operand.cpp
    DEVICE_TESTS
        test_leaf_fold_part.cpp
        test_shared_fold.cpp
    COMPILE_CHECKS
        compile_operands_log_category.cpp)
