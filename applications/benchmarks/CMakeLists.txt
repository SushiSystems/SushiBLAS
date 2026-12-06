# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# The benchmarks of this folder. Added only with SB_ENABLE_PROFILER (CMakeLists.txt): they use the
# profiling module. The program is built with SB_BUILD_BENCHMARKS, the tests of its parts with
# SB_BUILD_TESTS.

if(SB_BUILD_BENCHMARKS)
    add_executable(device_ceilings device_ceilings/main.cpp)
    sushiblas_configure_test_target(device_ceilings)
    sushiblas_apply_sycl(device_ceilings DEVICE_SOURCES device_ceilings/main.cpp)
    target_include_directories(device_ceilings PRIVATE device_ceilings)
    set_property(TARGET device_ceilings PROPERTY LABELS benchmark)

    # One program per kernel family the micro benchmarks under tests/ leave out. Each is named
    # benchmark_<folder>, so `sb bench` runs it with the micro benchmarks; one that instantiates a
    # kernel is listed in the device list.
    set(family_benchmarks
        blas_complex blend convert_sum convolution logic nonlinear random_fills reductions_all
        resample signal sparse_vector triangular_blocked)
    set(family_device_benchmarks linalg)
    foreach(folder IN LISTS family_benchmarks family_device_benchmarks)
        set(target benchmark_${folder})
        add_executable(${target} ${folder}/main.cpp)
        sushiblas_configure_test_target(${target})
        if(folder IN_LIST family_device_benchmarks)
            sushiblas_apply_sycl(${target} DEVICE_SOURCES ${folder}/main.cpp)
        else()
            sushiblas_apply_sycl(${target})
        endif()
        set_property(TARGET ${target} PROPERTY LABELS benchmark)
    endforeach()
endif()

sushiblas_add_application_test_program(
    NAME device_ceilings
    DIRECTORY benchmarks/device_ceilings
    TESTS
        test_ceilings_options.cpp
        test_ceilings_statistics.cpp
        test_span_observer.cpp
    DEVICE_TESTS
        test_device_meter.cpp)
