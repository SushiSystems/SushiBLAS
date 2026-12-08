# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

sushiblas_add_module(
    NAME functor_map
    LAYER engine
    DEPENDS
        core
        launch
        reference
        tensor
        engine)

sushiblas_add_test_program(
    MODULE functor_map
    TESTS
        test_functor_binding.cpp
        test_map_operand.cpp
        test_read_binding/test_include_order.cpp
        test_scalar.cpp
        test_scalar_binding.cpp
    DEVICE_TESTS
        test_broadcast_part.cpp
        test_broadcast_task.cpp
        test_index_task.cpp
        test_map_part.cpp
        test_map_task.cpp
        test_read_binding/test_read_binding.cpp
        test_update_binding.cpp
        test_write_binding.cpp
        test_zip_part.cpp
    COMPILE_CHECKS
        compile_broadcast_task.cpp
        compile_functor_map_log_category.cpp)
