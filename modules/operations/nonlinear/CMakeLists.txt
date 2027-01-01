# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

sushiblas_add_module(
    NAME nonlinear
    LAYER operations
    DEVICE_SOURCES
        elu.cpp
        gelu.cpp
        gelu_erf.cpp
        leaky_relu.cpp
        mish.cpp
        relu.cpp
        sigmoid.cpp
        silu.cpp
        softplus.cpp
        tanh.cpp
    DEPENDS
        core
        arithmetic
        tensor
        engine
        functor_map)

sushiblas_add_test_program(
    MODULE nonlinear
    TESTS
        test_nonlinear/test_complex_nonlinear.cpp
        test_nonlinear/test_elu.cpp
        test_nonlinear/test_gelu.cpp
        test_nonlinear/test_gelu_erf.cpp
        test_nonlinear/test_leaky_relu.cpp
        test_nonlinear/test_mish.cpp
        test_nonlinear/test_relu.cpp
        test_nonlinear/test_sigmoid.cpp
        test_nonlinear/test_silu.cpp
        test_nonlinear/test_softplus.cpp
        test_nonlinear/test_tanh.cpp
    DEVICE_TESTS
        test_dispatch.cpp
        test_nonlinear/test_graph.cpp)
