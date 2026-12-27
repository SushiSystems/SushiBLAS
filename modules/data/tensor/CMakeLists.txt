# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

sushiblas_add_module(
    NAME tensor
    LAYER data
    SOURCES
        host_handle_space.cpp
        tensor_factory.cpp
    DEPENDS
        core)

sushiblas_add_test_program(
    MODULE tensor
    TESTS
        test_block_maker.cpp
        test_host_block.cpp
        test_host_data_type.cpp
        test_host_handle_space.cpp
        test_tensor/test_shape_only_tensor.cpp
        test_planned_block.cpp
        test_runtime_block.cpp
        test_storage/test_storage.cpp
        test_storage/test_storage_block_contract.cpp
        test_storage_block.cpp
        test_tensor/test_tensor.cpp
        test_tensor_factory/test_tensor_factory.cpp
        test_tensor_factory/test_tensor_factory_contract.cpp
        test_tensor_factory/test_tensor_factory_threads.cpp
    COMPILE_CHECKS
        compile_owner_queue.cpp
        compile_tensor_log_category.cpp)
