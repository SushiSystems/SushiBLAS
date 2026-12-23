# CMakeLists.txt
# SushiBLAS - https://github.com/SushiSystems/SushiBLAS
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# The project umbrella, SushiBLAS/SushiBLAS.hpp, is this module's whole public surface. It
# includes every public header, so it depends on every installed module.
# SushiBLAS.hpp includes the cluster headers under SB_DISTRIBUTED, which the cluster module
# defines, and the profiling headers under SB_ENABLE_PROFILER. A build that leaves either module
# out names it unbuilt (modules/engine/CMakeLists.txt), so the umbrella skips the edge.
sushiblas_add_module(
    NAME umbrella
    LAYER library
    DEPENDS
        arithmetic
        core
        cost
        geometry
        graph_primitives
        launch
        orthonormal
        reduction
        reference
        sparse_assembly
        substitution
        sparse_storage
        tensor
        blas_seam_kernels
        engine
        functor_map
        operands
        blas
        elementwise
        experimental
        io
        logic
        nonlinear
        random
        reductions
        sparse
        spatial
        signal
        blend
        index
        gather
        broadcast
        profile
        cluster
        profiling)

# The tests that cross several operation families and so belong to no single family. Two of them
# need the cluster module, which only SB_ENABLE_DISTRIBUTED builds.
set(sushiblas_umbrella_distributed_tests "")
if(SB_ENABLE_DISTRIBUTED)
    set(sushiblas_umbrella_distributed_tests
        test_SushiBLAS/test_cluster_operations.cpp
        test_SushiBLAS/test_pack_ordered_sum.cpp)
endif()
# The profiler-parts test needs the profiling module, which only SB_ENABLE_PROFILER builds.
set(sushiblas_umbrella_profiler_tests "")
if(SB_ENABLE_PROFILER)
    set(sushiblas_umbrella_profiler_tests test_SushiBLAS/test_profiler_parts.cpp)
endif()

sushiblas_add_test_program(
    MODULE umbrella
    TESTS
        test_SushiBLAS/test_dispatch_checks.cpp
        test_SushiBLAS/test_empty_tensors.cpp
        test_SushiBLAS/test_operand_refusals.cpp
        test_SushiBLAS/test_spatial_random_refusals.cpp
    DEVICE_TESTS
        ${sushiblas_umbrella_distributed_tests}
        ${sushiblas_umbrella_profiler_tests}
        test_SushiBLAS/test_dependency_stress.cpp
        test_SushiBLAS/test_device_conformance.cpp
        test_SushiBLAS/test_dispatch_complex.cpp
        test_SushiBLAS/test_dispatch_seam.cpp
        test_SushiBLAS/test_execution_mode.cpp
        test_SushiBLAS/test_family_rebinding.cpp
        test_SushiBLAS/test_file_backed_product.cpp
        test_SushiBLAS/test_framework_sim.cpp
        test_SushiBLAS/test_integer_dtypes.cpp
        test_SushiBLAS/test_math_validation.cpp
        test_SushiBLAS/test_operand_lifetime.cpp
        test_SushiBLAS/test_regression_accumulator_reads.cpp
        test_SushiBLAS/test_regression_batched_gemm.cpp
        test_SushiBLAS/test_regression_fp64_scalars.cpp
        test_SushiBLAS/test_regression_gemm_column_major.cpp
        test_SushiBLAS/test_regression_nrm2_complex.cpp
        test_SushiBLAS/test_regression_shared_views.cpp
        test_SushiBLAS/test_regression_syrk_half.cpp
        test_SushiBLAS/test_rng_stream.cpp
        test_SushiBLAS/test_run_failure.cpp
        test_SushiBLAS/test_spatial_random_io_validation.cpp
        test_SushiBLAS/test_storage_offset.cpp
        test_SushiBLAS/test_task_handle.cpp
        test_SushiBLAS/test_task_recorder.cpp
        test_SushiBLAS/test_task_dependencies.cpp
        test_SushiBLAS/test_tensor_host_access.cpp
        test_SushiBLAS/test_unsupported_execution.cpp
    BENCHMARKS
        benchmark_elementwise.cpp
    COMPILE_CHECKS
        compile_SushiBLAS.cpp
        compile_SushiBLASTesting.cpp)
