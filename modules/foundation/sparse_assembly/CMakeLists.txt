# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

sushiblas_add_module(
    NAME sparse_assembly
    LAYER foundation
    DEPENDS
        core
        arithmetic
        reference)

sushiblas_add_test_program(
    MODULE sparse_assembly
    TESTS
        test_sparse_assembly.cpp)
