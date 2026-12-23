# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

sushiblas_add_module(
    NAME linalg_kernels
    LAYER kernels
    INTERNAL
    DEPENDS
        arithmetic
        launch
        reduction)

sushiblas_add_test_program(
    MODULE linalg_kernels
    TESTS
        reference/test_lu.cpp
        reference/test_gmres.cpp
        test_chunked_dot.cpp
        test_gmres_workspace.cpp
        test_lu_index.cpp
        test_lu_panel_plan.cpp
        sycl/test_lu_substitute.cpp
    DEVICE_TESTS
        sycl/test_lu.cpp
        sycl/test_lu_blocked.cpp
        sycl/test_gmres.cpp
        test_linalg.cpp)
