# Changelog

The entries dated before 2026-09-07 were reshaped to one line each on 2026-10-05, and their
original text is frozen in the changelog document in the version history.

## Unreleased

- 2026-12-23 — blas: Planned a recorded GEMM for the strides of its operands, which gave calls stream-K and took HALF 1024 from 0.110 to 0.072 ms on the RTX 3080 Ti (`describe_operand_strides.hpp`).
- 2026-12-23 — blas_seam_kernels: Ran depth slices of a HALF product on the 64x64 block where it leaves fewer cells empty; RowMajor 64x288x184832 went from 0.281 to 0.227 ms (`gemm_joint_matrix_tile.hpp`).
- 2026-12-23 — blas_seam_kernels: Weighed the depth split against the tile without scratch, which took FLOAT32 722x1024x4608 from 3.997 to 0.692 ms on the RTX 3080 Ti (`plan_depth_split`).
- 2026-12-23 — blas_kernels: Solved dense and packed triangles 32 rows a hand-over, which took FLOAT32 `trsv` 8192 from 3.811 to 0.880 ms on the RTX 3080 Ti (`chained_sweep.hpp`).
- 2026-12-23 — blas_kernels: Ran a wide-band `tbsv` on the chained sweep, which took FLOAT32 8192 with 512 off-diagonals from 44.4 to 0.868 ms on the RTX 3080 Ti (`sweep_band.hpp`, B-241).
- 2026-12-23 — blas_kernels: Took block rows, vectors a group and the widest window band of the solves from the device (`chained_sweep_plan.hpp`, `band_sweep_plan.hpp`).
- 2026-12-23 — sparse_kernels: Solved a transposed `sptrsv` by a sweep over a column view, which took FLOAT32 1M from 3141 to 351 ms on the RTX 3080 Ti (`sptrsv_by_columns.hpp`).
- 2026-12-23 — cli: Raised sushicore to 0.27.0 with the other repositories of the stack (`cli/pyproject.toml`).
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
- 2026-12-17 — cmake: Adopted `SushiBuild` on CMake 3.29, made `sushiblas` device links private, added donor PCH and bounded link jobs, and removed obsolete CMake shims; not built yet (`docs/design/BUILD_THROUGHPUT/README.md`).
- 2026-12-17 — cli: Moved distributed builds to a build tree of their own, selected with the same flag in every command that reads a tree (`cli/`).
- 2026-12-17 — cli: Raised sushicore to 0.25.8 with the other repositories of the stack (`cli/pyproject.toml`).
- 2026-12-17 — cli: Raised sushicore to 0.25.7, the first release that carries `sb map` (`cli/pyproject.toml`).
- 2026-12-17 — cli: Added `sb map`, which opens a zoomable map of the repository's modules and answers who depends on whom (`cli/`).

## v0.4.2 — 2026-12-17

- 2026-12-17 — tooling: Required sushicore 0.25.6, whose setup survives a refused download on Windows (`cli/pyproject.toml`, `tools/settings.py`).
- 2026-12-17 — build: Staged the example programs' DLLs once, which removes a race that failed parallel Windows builds (`applications/examples/CMakeLists.txt`).
- 2026-12-17 — blas: Cut the packed seam tests to the smallest shapes a profile packs, so they fit the time limit where fp16 is emulated (`packed_product_harness.hpp`).
- 2026-12-17 — tooling: Staged the DLLs of the test programs once, since parallel links on Windows copied over a DLL another link was reading (`cmake/SushiBLASTests.cmake`).
- 2026-12-17 — graph_primitives: Fixed a host buffer and the scratch of a scan getting the same handle, because a program and the library each held a handle counter (`host_buffer.hpp`).
- 2026-12-17 — dependencies: Fixed `sb setup` refusing SushiRuntime v0.8.1, whose pin named the commit of another tag (`cli/sushistack.deps.toml`).
- 2026-12-16 — experimental: Added `FftPlan`, which cooks the tables of one transform shape once for every call of that shape (`transforms.hpp`, `fft_plan.hpp`).
- 2026-12-16 — signal_kernels: Ran a power-of-two line longer than one work-group's local memory in two passes (`fft.hpp`).
- 2026-12-16 — experimental: Fixed a replayed transform that read a scratch block its tables never reached: each run uploads them (`fft.cpp`).
- 2026-12-16 — benchmark_harness: Printed each row's median device span beside its wall time when `SB_BENCH_PROFILE` records the run (`device_span_recorder.hpp`, `benchmark_harness.hpp`).
- 2026-12-16 — engine: Let a scratch lease take an idle block whose last work went to the same in-order queue (`scratch_shelf.hpp`).
- 2026-12-16 — blas_seam_kernels: Planned stream-K for a FLOAT32 product on the fast `Large` tile whose schedule shares work, on full-width staging only, each group waiting on one poller (`product_plan.hpp`, `gemm_stream_k.hpp`).
- 2026-12-16 — blas_seam_kernels: Fixed the rate of the fast FLOAT32 tile on operands every staging load reads four floats of, a width now fixed at compile time (`gemm_local_tiled.hpp`).
- 2026-12-16 — blas_kernels: Narrowed a `gemv`, `trmv` or `tpmv` row block only while its blocks give a compute unit fewer than two groups and half its lanes still read a 128-byte line (`tiled_rows.hpp`).
- 2026-12-16 — blas_kernels: Ran the packed rank updates `spr`, `spr2` and `hpr` one cell a work-item (`rank_update.hpp`).
- 2026-12-16 — sparse_kernels: Computed `spmv_t` and `spmm_t` by gathering each column of a CSC view built in scratch (`csc_view.hpp`, `csc_gather.hpp`).
- 2026-12-16 — sparse_kernels: Solved `sptrsv` by a band sweep when its level count nears its row count, and by level sets otherwise (`sptrsv_sweep.hpp`, `sptrsv_levels.hpp`).
- 2026-12-16 — linalg_kernels: Ran GMRES on several work-groups that meet at a grid barrier, and loaded the factors of four LU steps into a trailing tile at once (`gmres.hpp`, `grid_barrier.hpp`, `lu_blocked.hpp`).
- 2026-12-16 — linalg_kernels: Fixed GMRES on the OpenCL CPU device, whose one-lane sub-group broadcast returns zero: a sub-group sum is an xor tree that leaves the total on every lane (`gmres.hpp`).
- 2026-12-16 — signal_kernels: Removed the Bailey four-step FFT, which nothing called (`fft.hpp`).
- 2026-12-16 — blas_seam_kernels: Removed `cp_async_block`, which nothing called (`gemm_staging.hpp`).
- 2026-12-16 — blas_seam_kernels: Removed `K_LOCAL_ACC_BYTES` and `K_SLICE_ITEMS_PER_UNIT`, which nothing read (`gemm_local_tiled.hpp`, `gemm_depth_slice_plan.hpp`).
- 2026-12-16 — elementwise: Removed the `safe_ew_*` helpers, which nothing called (`dispatch.hpp`).
- 2026-12-15 — build: Let a SYCL device link compile three split device modules at once, set by `SB_SYCL_LINK_JOBS` (`cmake/SyclTarget.cmake`).
- 2026-12-15 — launch: Added `supports_group_progress` to the device profile (`device_policy.hpp`).
- 2026-12-15 — launch: Added the ticketed launch, start-ordered tickets run root-synchronised where work-group progress is not promised (`group_tickets.hpp`, `ticketed_launch.hpp`).
- 2026-12-15 — launch: Fixed the device-scope fence check of a CUDA device, which reads the fence through its atomics when the backend lists no fence scope (`device_policy.hpp`).
- 2026-12-15 — reduction: Read the Level 1 reductions through a contiguous 128-bit reader and compared `iamax` magnitudes as integer keys (`wide_term_read.hpp`, `magnitude_key.hpp`).
- 2026-12-15 — reduction: Planned an axis reduction by its layout, a strided extent split across groups with its partials in leased scratch and folded by the last group (`reduce_axis.hpp`, `axis_split_fold.hpp`).
- 2026-12-15 — blas: Computed `nrm2` by Blue's three sums (`level1_fold.hpp`).
- 2026-12-15 — blas_kernels: Ran the rank updates on row-fixed factors, four cells a work-item on full and triangle storage (`rank_one_term.hpp`, `rank_two_term.hpp`, `rank_update.hpp`).
- 2026-12-15 — blas_kernels: Summed the complex row terms through fused parts (`row_terms.hpp`).
- 2026-12-15 — blas_kernels: Ran `sbmv` in one kernel (`sbmv.hpp`).
- 2026-12-15 — blas_kernels: Solved `trsv`, `tpsv` and `trsm` below 32 vectors as one chained block sweep, with its tiles staged before each wait and 16 loads an item in flight (`chained_sweep.hpp`, `sweep_triangle.hpp`).
- 2026-12-15 — blas_kernels: Solved `tbsv` as one band sweep in windows of one sub-group (`band_sweep.hpp`, `sweep_band.hpp`).
- 2026-12-15 — blas_kernels: Solved a whole triangle's diagonal block for 32 vectors or more in 4-row strips (`substitution_strip_solve.hpp`, `strip_solve.hpp`).
- 2026-12-15 — blas_seam_kernels: Chose the fast FLOAT32 staging width from the lead dimension (`gemm_tile_fetch.hpp`).
- 2026-12-15 — blas_seam_kernels: Staged COMPLEX32 operands two elements a load (`gemm_local_tiled.hpp`).
- 2026-12-15 — blas_seam_kernels: Sized the HALF slice plan from the tile that runs (`gemm_depth_slice_plan.hpp`).
- 2026-12-15 — blas_seam_kernels: Kept the HALF Tensor Core tile at any M, N and K through zero-filled 16-byte copies and a masked store (`gemm_joint_matrix.hpp`, `gemm_staging.hpp`, `gemm_index.hpp`).
- 2026-12-15 — blas_seam_kernels: Added the stream-K schedule and launch of the fast FLOAT32 tile (`stream_k_schedule.hpp`, `stream_k_plan.hpp`, `gemm_stream_k.hpp`).
- 2026-12-15 — engine: Added profile zones around the scratch lease's return, its reclaim and the task body (`engine_profile.cpp`, `graph_task_sink.cpp`).
- 2026-12-15 — sparse_kernels: Gave each CSR row of `spmv` a power-of-two lane count from the mean row length, four entries a lane (`csr_row_lanes.hpp`, `spmv.hpp`).
- 2026-12-15 — linalg_kernels: Factored LU in panels of up to 32 columns with a group-wide pivot search, and ran GMRES with sub-group rows and classical Gram-Schmidt applied twice (`lu_blocked.hpp`, `lu_panel_plan.hpp`, `gmres.hpp`).
- 2026-12-15 — signal_kernels: Ran `conv1d` on a tile of input and taps in local memory, eight outputs an item (`convolve_1d_tile.hpp`, `convolve_tile_plan.hpp`).
- 2026-12-15 — random_kernels: Drew the normal pair through one `sycl::sincos` call (`philox.hpp`).
- 2026-12-15 — dependencies: Moved the exact sushicore 0.25.4 pin to `.github/constraints.txt`, read through `PIP_CONSTRAINT`; `cli/pyproject.toml` keeps the lower bound the pin checker requires.
- 2026-12-15 — launch: Fixed the Windows SPIR-V device link: `FastDivisor` and Philox take high multiplies from `sycl::mul_hi` in SPIR-V code, since the translator refuses `llvm.umulh`.
- 2026-12-15 — graph_primitives: Fixed the Linux link of the foundation tests: the primitive recorders, buffers, options and windows are exported, so `prefix_scan` and `counting_sort` leave the library.
