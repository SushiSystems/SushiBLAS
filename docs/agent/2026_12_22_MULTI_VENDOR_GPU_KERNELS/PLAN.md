# Multi-vendor GPU kernels: plan

Carry-out plan for [SPEC.md](SPEC.md). The steps, their order and their acceptance are in
[KERNEL_POLICIES.md](../../design/PUBLIC_SEAM/KERNEL_POLICIES.md); this file tracks the files.

## How it runs

Inline, in one session, in the order below. A job is `built and tested` when the Release build of
2026-12-22 holds its files and its tests passed on the devices of this workstation: the RTX 3080 Ti,
the CPU and, for the kernel tests of jobs 5 and 7, the Radeon `gfx1036`.

## Jobs

`B` is `modules/kernels/blas_seam_kernels/include/SushiBLAS/blas_seam_kernels`, `T` is
`tests/kernels/blas_seam_kernels`.

| Job | Files | Waits on | Status |
| --- | --- | --- | --- |
| 1 | `modules/foundation/launch/include/SushiBLAS/launch/device_architecture.hpp`, `modules/foundation/launch/include/SushiBLAS/launch/device_policy.hpp` and their tests | - | built and tested |
| 2 | `cmake/SushiBLASSyclPresets.cmake`, `cmake/SyclTarget.cmake`, `cli/tests/test_sycl_target_presets.py` | - | built and tested |
| 3 | `B/level3/matrix_tile_layout.hpp`, `B/level3/matrix_fragment_layout.hpp`, `B/level3/matrix_policy_choice.hpp`, `B/level3/gemm_sub_group_layout.hpp`, `B/level3/tile_order.hpp`, `B/gemm_index.hpp` and their tests | 1, 2 | built and tested |
| 4 | `B/level3/gemm_joint_matrix_tile.hpp`, `B/level3/gemm_tile_shape.hpp`, `B/level3/gemm_tile_catalog.hpp`, `B/level3/gemm_tile_choice.hpp`, `B/level3/gemm_depth_slice_plan.hpp`, `B/level3/product_plan.hpp` and their tests | 3 | built and tested |
| 5 | `B/sycl/level3/gemm_joint_matrix.hpp`, `B/sycl/level3/gemm_local_tiled.hpp`, `B/sycl/level3/tiled_kernel.hpp`, `B/sycl/level3/generic_tiled_kernel.hpp`, `B/sycl/level3/tiled_launch.hpp`, `B/sycl/level3/gemm_fast_float.hpp`, `B/sycl/level3/gemm_stream_k.hpp`, `B/level3/tiled_operand_layout.hpp`, the driver, stages and NVIDIA policies under `B/sycl/level3/policies/`, and their tests | 4 | built and tested |
| 6 | `B/sycl/level3/policies/nvptx_mma_sm75_policy.hpp` and its tests | 5 | built and tested |
| 7 | `B/sycl/level3/gemm_half_pairs.hpp`, `B/sycl/level3/policies/amd_*.hpp` and their tests | 5 | built and tested |
| 8 | `B/sycl/level3/policies/sub_group_pinned.hpp`, `B/sycl/level3/policies/intel_*.hpp` and their tests | 5 | built and tested |
| 9 | `tests/kernels/sparse_kernels/test_csr_row_lanes.cpp`, `tests/foundation/reduction/test_reduce_1d.cpp` | 1 | built and tested |
| 10 | The READMEs of `launch` and `blas_seam_kernels`, `docs/architecture/KERNELS.md`, `docs/getting_started/BUILDING.md`, `cli/README.md`, `docs/reference/CHANGELOG.md`, the phase states | 6, 7, 8, 9 | built and tested |
| 11 | `B/level3/matrix_policy_catalog.hpp`, `B/level3/matrix_policy_facts.hpp`, `B/level3/matrix_policy_list.hpp`, `B/level3/plan_product.hpp`, `B/level3/product_steps/`, `B/level3/settle_product_plan.hpp`, `B/sycl/level3/prebuilt_products.hpp`, `B/sycl/level3/run_unscratched_product_extern.hpp`, `modules/operations/benchmark_harness/include/SushiBLAS/benchmark_harness/device_array.hpp` and their tests | 10 | built and tested |
