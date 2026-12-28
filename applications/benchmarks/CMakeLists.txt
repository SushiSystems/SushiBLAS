# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# The benchmarks of this folder. Added only with SB_ENABLE_PROFILER (CMakeLists.txt): they use the
# profiling module. The program is built with SB_BUILD_BENCHMARKS, the tests of its parts with
# SB_BUILD_TESTS.

if(SB_BUILD_BENCHMARKS)
    # The matrix-unit kernels have a unit, and so a device image, of their own: a device without
    # such units then never loads them beside the kernels it runs. The program and the tests of its
    # parts link the one object.
    add_library(sushiblas_matrix_unit_probe OBJECT device_ceilings/matrix_unit_probe.cpp)
    sushiblas_configure_test_target(sushiblas_matrix_unit_probe)
    sushiblas_apply_sycl(sushiblas_matrix_unit_probe
        DEVICE_SOURCES device_ceilings/matrix_unit_probe.cpp)
    target_include_directories(sushiblas_matrix_unit_probe PRIVATE device_ceilings)

    add_executable(device_ceilings device_ceilings/main.cpp
        $<TARGET_OBJECTS:sushiblas_matrix_unit_probe>)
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

    # The other side of the comparison in docs/reference/BENCHMARKS.md. Its name has no benchmark_
    # prefix, so neither a plain `sb bench` nor the kit of `sb report` takes it.
    find_package(CUDAToolkit QUIET)
    if(TARGET CUDA::cublas)
        add_executable(cublas_reference cublas/main.cpp)
        sushiblas_configure_test_target(cublas_reference)
        sushiblas_apply_sycl(cublas_reference)
        target_link_libraries(cublas_reference PRIVATE CUDA::cublas CUDA::cudart)
        set_property(TARGET cublas_reference PROPERTY LABELS benchmark)
    else()
        message(STATUS "SushiBLAS: no cuBLAS found; cublas_reference is left out")
    endif()
endif()

# The probes and the meters use the benchmark_harness module, which only SB_BUILD_BENCHMARKS adds.
set(probe_tests)
set(probe_device_tests)
if(SB_BUILD_BENCHMARKS)
    set(probe_tests
        test_characteristic_probe.cpp
        test_rate_protocol.cpp
        test_working_set_walk.cpp)
    set(probe_device_tests
        test_access_latency_probe.cpp
        test_compute_probe.cpp
        test_copy_bandwidth_probe.cpp
        test_copy_rate.cpp
        test_device_meter.cpp
        test_device_survey.cpp
        test_launch_probe.cpp
        test_matrix_unit_probe.cpp
        test_mixed_load.cpp
        test_multiply_add_chains.cpp
        test_read_bandwidth_probe.cpp
        test_round_trip_probe.cpp
        test_span_meter.cpp
        test_transfer_probe.cpp)
endif()

sushiblas_add_application_test_program(
    NAME device_ceilings
    DIRECTORY benchmarks/device_ceilings
    TESTS
        test_ceilings_options.cpp
        test_ceilings_statistics.cpp
        test_host_clock.cpp
        test_slowest_part.cpp
        test_span_observer.cpp
        test_working_set_sizes.cpp
        ${probe_tests}
    DEVICE_TESTS
        ${probe_device_tests})
if(SB_BUILD_BENCHMARKS AND SB_BUILD_TESTS)
    target_sources(sushiblas_device_ceilings_tests PRIVATE
        $<TARGET_OBJECTS:sushiblas_matrix_unit_probe>)
endif()

# All but the product's form include CUDA headers.
set(cublas_tests)
if(SB_BUILD_BENCHMARKS AND TARGET CUDA::cublas)
    set(cublas_tests
        compile_band_packed_rows.cpp
        compile_complex_rows.cpp
        compile_cublas_handle.cpp
        compile_cublas_routines.cpp
        compile_cuda_array.cpp
        compile_gemm_rows.cpp
        compile_level1_rows.cpp
        compile_product_burst.cpp
        compile_reference_timer.cpp
        compile_triangular_rows.cpp
        test_status_check.cpp)
endif()

sushiblas_add_application_test_program(
    NAME cublas_reference
    DIRECTORY benchmarks/cublas
    TESTS
        test_column_major_product.cpp
        ${cublas_tests})
if(cublas_tests AND SB_BUILD_TESTS)
    target_link_libraries(sushiblas_cublas_reference_tests PRIVATE CUDA::cublas CUDA::cudart)
endif()
