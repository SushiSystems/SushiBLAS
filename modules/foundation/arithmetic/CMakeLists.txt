# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

sushiblas_add_module(
    NAME arithmetic
    LAYER foundation)

sushiblas_add_test_program(
    MODULE arithmetic
    TESTS
        test_accumulator.cpp
        test_complex_arithmetic.cpp
        test_no_contraction.cpp
        test_ordered_step.cpp
        test_device_math.cpp
        test_mish.cpp
        test_safe_math.cpp
        test_narrow.cpp
        test_prepared_divisor.cpp
        test_unit_divisor.cpp
    COMPILE_CHECKS
        compile_multiply_add.cpp
        compile_accumulator.cpp)
