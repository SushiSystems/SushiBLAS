# Changelog

The entries dated before 2026-09-07 were reshaped to one line each on 2026-10-05, and their
original text is frozen in the changelog document in the version history.

## Unreleased

- 2026-12-25 — cmake: Fixed an installed package naming the CUDA or ROCm folder of the machine that built it; a consumer takes the CUDA folder SushiRuntime's package finds (`SushiBLASToolkitPath.cmake`).
- 2026-12-25 — cli: Fixed `sb build` and `sb test` ignoring the `build_jobs` key of the config, which the help of `sb test --jobs` names (`services/project.py`).
- 2026-12-25 — cli: Raised SushiRuntime to v0.11.0, whose package tells `sushi_sycl_target()` its SYCL toolchain and devices (`cli/sushistack.deps.toml`).
- 2026-12-25 — cli: Took the kernel cache of the build tree from sushicore, in place of a copy of its module (`services/project.py`).
- 2026-12-25 — cli: Refused the options that order or widen a test run with `sb test --package` and `--cli`, which ignored them (`cli.py`).
- 2026-12-25 — cli: Added `sb toolchain`, which chooses the SYCL toolchain of SushiBLAS and of the SushiRuntime it builds (`cli.py`).
- 2026-12-25 — cli: Added a build tree per toolchain, such as `build/sushisycl-debug`, and `sb clean --toolchain` (`tree_choice.py`).
- 2026-12-25 — cmake: Moved the SYCL policy onto sushicore's `sushi_sycl_target()`; on SushiSYCL a unit without a kernel compiles for the host alone (`SyclTarget.cmake`).
- 2026-12-25 — cmake: Removed `SB_SYCL_INCLUDE_DIR` and `SushiBLASSyclHeaders.cmake`; the SYCL headers and library come from SushiRuntime's package (`SyclTarget.cmake`).
- 2026-12-25 — cmake: Changed Intel oneAPI to compile for the devices of SushiRuntime, where it made the SPIR-V image alone, on `icpx` and on `icx-cl` (`SyclTarget.cmake`).
- 2026-12-25 — cmake: Told the host which NVIDIA images a binary carries on Intel oneAPI and SushiSYCL too, so it chooses the kernels with tensor cores there; the images of AdaptiveCpp hold the base kernels alone (`SyclTarget.cmake`).
- 2026-12-25 — cmake: Removed the C language from the project, which holds no C source; a build needs no C compiler (`CMakeLists.txt`).
- 2026-12-25 — cmake: Added `SushiBLAS_SYCL_TARGETS` to the package, the devices it was told to compile for (`SushiBLASConfig.cmake.in`).
- 2026-12-25 — cmake: Refused `SB_SYCL_DEVICE_FLAGS` on a compiler that takes no option of DPC++'s driver, where it changed nothing (`SyclTarget.cmake`).

## v0.5.0 — 2026-12-25

- 2026-12-25 — ci: Fixed the Windows job, whose runner had no SYCL device, and the nightly Benchmarks and Quarantined jobs, which stopped at configure (`.github/workflows/`, B-85).
- 2026-12-25 — ci: Built the benchmarks and the quarantined tests of a release on the SushiRuntime it pins; they took its main (`.github/workflows/nightly.yml`).
- 2026-12-25 — ci: Compiled against the pinned SushiRuntime again, whose v0.10.0 holds the dispatch header that v0.8.1 lacked (`cli/sushistack.deps.toml`, B-246).
- 2026-12-25 — tests: Passed the two medium tests that failed on the CPU device of the Linux CI job (`tests/support/primitive_recorder_contract.hpp`, B-162).
- 2026-12-25 — cmake: Gave every kernel of the SPIR-V image a module of its own, so a device compiles only the kernels it launches; a test shard on a CPU device went from 1,382 to 148 s (`SushiBLASSyclPresets.cmake`).
- 2026-12-25 — cmake: Left debug information out of device code in every build type; it was 97 % of the SPIR-V in a Debug library (`SushiBLASSyclPresets.cmake`).
- 2026-12-25 — cmake: Gave Intel oneAPI the device options of intel-llvm, `SB_SYCL_DEVICE_FLAGS` among them, which a build with `icpx` ignored (`SyclTarget.cmake`).
- 2026-12-25 — ci: Printed the memory and disk left once a minute while the medium tests of the Linux and ThreadSanitizer jobs run, since a runner without either is shut down without a message (`.github/workflows/ci.yml`).
- 2026-12-25 — elementwise: Fixed `ordered_sum`, whose terms the OpenCL CPU compiler added in lanes for many inputs in a debug build; each add is an `OrderedStep` (`ordered_sum_element.hpp`).
- 2026-12-25 — arithmetic: Moved `OrderedStep` here from `graph_primitives`, whose folds and `ordered_sum` both take it (`arithmetic/ordered_step.hpp`).
- 2026-12-25 — ci: Filed the kernel cache under the runner's processor, since the SYCL runtime finds no kernel compiled on another one (`restore-kernel-cache/action.yml`).
- 2026-12-24 — ci: Kept the kernels the CPU runtime compiles from one run to the next (`restore-kernel-cache/action.yml`) and gave the Windows job 330 minutes, since it had stopped at 240 with every test passed (`ci.yml`).
- 2026-12-24 — graph_primitives: Fixed `reduce` and `segmented_reduce`, whose floating-point steps the OpenCL CPU compiler regrouped in some launches; a step now passes through a zero it cannot know (`ordered_step.hpp`, B-222).
- 2026-12-24 — kernels: Fixed triangular solves whose last bits depended on the block width on the OpenCL CPU device; a solve now subtracts each term by one fused multiply-add, on every device (`running_subtraction.hpp`, B-106, B-221).
- 2026-12-24 — ci: Left the vectorizer of the OpenCL CPU runtime on, since without it 55 right tests of sub-group kernels failed, and raised the limits of the jobs, as a kernel compiles twice as long with it (`.github/workflows/ci.yml`).
- 2026-12-24 — cmake: Let a sanitized build pass a host loop that stays rolled against its kernel's `#pragma unroll`; `-Werror` stopped the ASan job on two test units (`cmake/SushiBLASSanitizers.cmake`).
- 2026-12-24 — cluster: Stated how long a worker's first part compiles on a CPU device and which deadline that needs, and took the deadline off the cluster tests (`modules/engine/cluster/README.md`).
- 2026-12-24 — ci: Gave the Windows and ThreadSanitizer jobs three hours, since they had reached 141 of 150 and 103 of 120 minutes (`.github/workflows/ci.yml`).
- 2026-12-24 — guides: Corrected the CMake lines that compile only some units for the device; they use an object library (`docs/guides/INTEGRATION.md`).
- 2026-12-24 — ci: Built and tested the distributed tree in the Linux job, so a change to the `cluster` module is checked (`.github/workflows/ci.yml`).
- 2026-12-24 — cli: Raised SushiRuntime to v0.10.0, the first release that holds the `dispatch_device.hpp` the `engine` module includes (`cli/sushistack.deps.toml`).
- 2026-12-24 — sushiblas: Fixed a distributed package that gave a consumer no cluster header through `SushiBLAS.hpp`: it publishes `SB_DISTRIBUTED` and SushiRuntime's distributed target (`modules/library/sushiblas/CMakeLists.txt`).
- 2026-12-24 — cmake: Refused a distributed package beside a SushiRuntime built without its distributed module (`cmake/SushiBLASConfig.cmake.in`).
- 2026-12-24 — cli: Named the release build that `sb bench` reads in its help (`cli/sushiblas/cli.py`).
- 2026-12-24 — reduction: Corrected the stated error bound of a staged sum, which left out the lane merge and the tree of its second fold (`modules/foundation/reduction/README.md`).
- 2026-12-24 — docs: Left the headers of every internal module out of the API reference (`.config/doxygen/Doxyfile`).
- 2026-12-23 — cluster: Shared a tensor's allocation with the workers, so parts of an operation over it may run on one (`ClusterBinding::share`, `cluster_binding.hpp`).
- 2026-12-23 — cluster: Shared the buffers nodes own as they are allocated, so parts of a fold may run on a worker (`cluster_node_buffers.hpp`).
- 2026-12-23 — cluster: Gave a worker the kernels that run parts of an engine's operations (`register_part_kernels`, `worker_part_kernels.hpp`).
- 2026-12-23 — engine: Listed the kernels of a `PartKernelTable` by rising operation (`PartKernelTable::entries`, `part_kernel_table.hpp`).
- 2026-12-23 — cli: Raised sushicore to 0.27.1 with the other repositories of the stack (`cli/pyproject.toml`).
- 2026-12-23 — blas: Planned a recorded GEMM for the strides of its operands, which gave calls stream-K and took HALF 1024 from 0.110 to 0.072 ms on the RTX 3080 Ti (`describe_operand_strides.hpp`).
- 2026-12-23 — blas_seam_kernels: Ran depth slices of a HALF product on the 64x64 block where it leaves fewer cells empty; RowMajor 64x288x184832 went from 0.281 to 0.227 ms (`gemm_joint_matrix_tile.hpp`).
- 2026-12-23 — blas_seam_kernels: Weighed the depth split against the tile without scratch, which took FLOAT32 722x1024x4608 from 3.997 to 0.692 ms on the RTX 3080 Ti (`plan_depth_split`).
- 2026-12-23 — blas_kernels: Solved dense and packed triangles 32 rows a hand-over, which took FLOAT32 `trsv` 8192 from 3.811 to 0.880 ms on the RTX 3080 Ti (`chained_sweep.hpp`).
- 2026-12-23 — blas_kernels: Ran a wide-band `tbsv` on the chained sweep, which took FLOAT32 8192 with 512 off-diagonals from 44.4 to 0.868 ms on the RTX 3080 Ti (`sweep_band.hpp`, B-241).
- 2026-12-23 — blas_kernels: Took block rows, vectors a group and the widest window band of the solves from the device (`chained_sweep_plan.hpp`, `band_sweep_plan.hpp`).
- 2026-12-23 — sparse_kernels: Solved a transposed `sptrsv` by a sweep over a column view, which took FLOAT32 1M from 3141 to 351 ms on the RTX 3080 Ti (`sptrsv_by_columns.hpp`).
- 2026-12-23 — cli: Raised sushicore to 0.27.0 with the other repositories of the stack (`cli/pyproject.toml`).
- 2026-12-23 — umbrella: Included `KernelSink`, the port of a one-kernel task, and `KernelRun` in `SushiBLAS.hpp` (`kernel_sink.hpp`, `kernel_run.hpp`).
- 2026-12-23 — cli: Raised sushicore to 0.26.0 with the other repositories of the stack (`cli/pyproject.toml`).
- 2026-12-23 — blas_seam_kernels: Replaced the enumerators of `MatrixPolicyId` by one type a policy in `MatrixPolicyCatalog`, which breaks a caller that names a policy (`matrix_policy_catalog.hpp`, `matrix_policy_list.hpp`).
- 2026-12-23 — blas_seam_kernels: Moved `plan_product` and `ProductProblem` out of `product_plan.hpp`, which breaks a file that includes only that header (`plan_product.hpp`, `product_problem.hpp`).
- 2026-12-23 — blas_seam_kernels: Moved `ProductKernels` and `settle_product_plan` to headers of their own (`product_kernels.hpp`, `settle_product_plan.hpp`).
- 2026-12-23 — blas_seam_kernels: Gave each kernel of a level 3 product its own planning step (`product_step_list.hpp`, `product_steps/`).
- 2026-12-23 — blas_seam_kernels: Stopped `gemm` without scratch from compiling the scratch kernels for an epilogue the library does not prebuild (`gemm.hpp`, `prebuilt_products.hpp`).
- 2026-12-23 — blas_seam_kernels: Replaced `K_PASS_IS_AMDGCN` by `K_PASS_MOST_UNROLL` and moved `K_PASS_TILE_LANES` beside it, so vendor checks stay in one header (`device_pass.hpp`).
- 2026-12-23 — blas: Gave each mode of `benchmark_gemm_tiles` a type of its own; its options and rows stay (`benchmark_gemm_tiles.cpp`).
- 2026-12-23 — benchmark_harness: Added `DeviceArray` in place of the two copies in the GEMM benchmarks (`device_array.hpp`).
- 2026-12-23 — launch: Removed `Profile::supports_half_matrix`, which breaks a caller that reads it; `Profile::matrix_unit` answers for every vendor (`device_policy.hpp`).
- 2026-12-23 — blas_seam_kernels: Removed `fragment_stride`, `fragment_inside` and `sub_group_origin`, which nothing called (`gemm_index.hpp`).
- 2026-12-22 — cli: Listed `backlog`, `design` and `map` under a Records panel on the help screen (`cli/sushiblas/cli.py`).
- 2026-12-22 — blas_seam_kernels: Split the HALF matrix-unit GEMM into one driver and a policy per NVIDIA, AMD and Intel instruction set, chosen by unit and compiled image (`matrix_policy_choice.hpp`, `policies/`, B-235).
- 2026-12-22 — blas_seam_kernels: Split the tiled GEMM into a staging per operand, an inner product and a lane map for 16, 32 or 64 lanes (`tiled_kernel.hpp`, `generic_tiled_kernel.hpp`, `gemm_sub_group_layout.hpp`).
- 2026-12-22 — blas_seam_kernels: Added the FLOAT32 tile roles `DenseTall` and `DenseWide` and refused a tile whose accumulators take over half the registers of a work-item (`gemm_tile_catalog.hpp`, `gemm_tile_choice.hpp`).
- 2026-12-22 — cmake: Fixed the link of a Windows consumer against a package built for an AMD target (`SushiBLASAmdLinker.cmake`, `SushiBLASConfig.cmake.in`).
- 2026-12-22 — blas_seam_kernels: Ran HALF products of few blocks on the 64x64 block of the Ampere policy, in 8 to 25 % less time than the 128x64 block at orders up to 768 (`matrix_policy_choice.hpp`, `benchmark_matrix_blocks.cpp`).
- 2026-12-22 — blas_seam_kernels: Bounded the K unroll of the tiled kernels on AMD, which took ColumnMajor FLOAT32 `syrk` 1024 on the `gfx1036` from 26.3 to 357 GFLOP/s (`tiled_kernel.hpp`).
- 2026-12-22 — blas_seam_kernels: Summed HALF products two K-steps an instruction on AMD, which took GEMM 1024 on the `gfx1036` from 376 to at least 680 GFLOP/s (`gemm_half_pairs.hpp`).
- 2026-12-22 — launch: Named every NVIDIA, AMD and Intel GPU architecture from Volta to Blackwell, RDNA 1 to 4, CDNA and Xe-LP to Xe3, with its matrix unit and register budget (`device_architecture.hpp`, `device_policy.hpp`).
- 2026-12-22 — cmake: Added `SB_SYCL_TARGET_PRESET`, which names the ahead-of-time targets of a vendor, and passed the compiled NVPTX architectures to every unit (`cmake/SushiBLASSyclPresets.cmake`, `cmake/SyclTarget.cmake`).
- 2026-12-22 — cli: Fixed `sb test --filter` being described as a ctest regex; it takes a GoogleTest filter (`cli/pyproject.toml`, B-219).
- 2026-12-22 — tests: Shared one seeded value generator among ten kernel and operation tests (`tests/support/seeded_values.hpp`, B-232).
- 2026-12-22 — cmake: Took the SYCL options and link jobs from SushiCore's public function (`cmake/SyclTarget.cmake`, B-237).
- 2026-12-22 — cmake: Kept SushiRuntime's toolkit and precision options for an explicit `SB_SYCL_TARGETS` (`cmake/SushiBLASSyclPresets.cmake`, B-238).
- 2026-12-22 — blas_seam_kernels: Ran plans drawn without scratch on `run_unscratched_product`, so SYR2K, `stored_product` and TRSM updates compile no packed kernel (`run_unscratched_product.hpp`, B-197).
- 2026-12-22 — launch: Inlined the launch wrapper of the ticketed kernels by force, which took stream-K GEMM at 256 x 2304 x 2888 from 0.247 to 0.178 ms on the RTX 3080 Ti (`ticketed_launch.hpp`, B-242).
- 2026-12-22 — engine: Recorded `IndexOps::for_each` with a fixed count as a command group, so a graph of them runs on the runtime's chain and replay (`docs/design/LAYERED_EXECUTION/README.md`).
- 2026-12-17 — cmake: Adopted `SushiBuild` on CMake 3.29, made `sushiblas` device links private, added donor PCH and bounded link jobs, and removed obsolete CMake shims; not built yet (`docs/design/BUILD_THROUGHPUT/README.md`).
- 2026-12-17 — cli: Moved distributed builds to a build tree of their own, selected with the same flag in every command that reads a tree (`cli/`).
- 2026-12-17 — cli: Raised sushicore to 0.25.8 with the other repositories of the stack (`cli/pyproject.toml`).
- 2026-12-17 — cli: Raised sushicore to 0.25.7, the first release that carries `sb map` (`cli/pyproject.toml`).
- 2026-12-17 — cli: Added `sb map`, which opens a zoomable map of the repository's modules and answers who depends on whom (`cli/`).
