# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# The tensor side of SushiRuntime's distributed layer: packs, their sharing and their tasks.
# Added only when SB_ENABLE_DISTRIBUTED is on, which needs SushiRuntime built with
# SR_ENABLE_DISTRIBUTED, the condition under which SushiRuntime::distributed exists.
if(NOT TARGET SushiRuntime::distributed)
    message(FATAL_ERROR
        "SB_ENABLE_DISTRIBUTED is on and SushiRuntime has no distributed target: build "
        "SushiRuntime with SR_ENABLE_DISTRIBUTED=ON.")
endif()

sushiblas_add_module(
    NAME cluster
    LAYER engine
    SOURCES
        bound_pack.cpp
        cluster_binding.cpp
        cluster_node_buffers.cpp
        pack_layout.cpp
        remote_task.cpp
        tensor_pack.cpp
        worker_part_kernels.cpp
    DEPENDS
        core
        engine
        tensor
    EXTERNAL
        SushiRuntime::distributed)

# SushiBLAS.hpp includes the cluster headers under this macro. A target of this tree gets it here,
# and a consumer of the package from the library target (modules/library/sushiblas/CMakeLists.txt).
target_compile_definitions(sushiblas_cluster INTERFACE SB_DISTRIBUTED)

sushiblas_add_test_program(
    MODULE cluster
    TESTS
        test_bound_pack.cpp
        test_cluster_binding.cpp
        test_cluster_node_buffers.cpp
        test_pack_layout.cpp
        test_tensor_pack.cpp
        test_worker_part_kernels.cpp
    DEVICE_TESTS
        test_remote_task.cpp)
