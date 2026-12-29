# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

sushiblas_add_module(
    NAME experimental
    LAYER operations
    DEVICE_SOURCES
        fft.cpp
        gmres.cpp
        lu_factor.cpp
        lu_solve.cpp
    DEPENDS
        core
        tensor
        engine
    PRIVATE_DEPENDS
        operands
        signal_kernels
        linalg_kernels)

sushiblas_add_test_program(
    MODULE experimental
    TESTS
        lapack/test_linalg/test_graph.cpp
        lapack/test_linalg/test_linalg.cpp
        lapack/test_linalg_operand_check.cpp
        signal/test_transforms.cpp
        signal/test_transforms_operand_check.cpp
        test_dense_operand.cpp)
