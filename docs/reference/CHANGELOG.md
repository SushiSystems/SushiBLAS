# Changelog

The entries dated before 2026-09-07 were reshaped to one line each on 2026-10-05, and their
original text is frozen in the changelog document in the version history.

## Unreleased

- 2026-12-28 — deps: Raised SushiRuntime to v0.12.0 (`cli/sushistack.deps.toml`).
- 2026-12-28 — benchmarks: Measured the comparison with cuBLAS again, three rounds on 0.7.0, with its raw output in the repository; closed B-224 (`BENCHMARKS.md`).
- 2026-12-28 — deps: Raised `sushicore` to 0.31.1, which goes on after a build error with `--keep-going` (`cli/pyproject.toml`).
- 2026-12-28 — docs: Removed the rocBLAS comparison from the benchmarks page and the README; the repository holds no program that measures rocBLAS (`BENCHMARKS.md`).
- 2026-12-28 — benchmarks: Added `cublas_reference`, which times cuBLAS on the rows of five BLAS benchmarks where CMake finds the CUDA toolkit; `sb bench cublas` runs it (`cublas/main.cpp`).
- 2026-12-28 — test_runner: Changed `TestEnvironment::cpu_queue()` to return an optional reference, empty without a CPU device, in place of a pointer that could be null (`test_environment.hpp`).
- 2026-12-28 — tensor: Changed `StorageBlock::queue()` to return an `OwnerQueue`, an optional reference that is empty when no device owns the memory, in place of a pointer that could be null (`owner_queue.hpp`).
- 2026-12-28 — graph_primitives: Changed both forms of `reduce` to take the scratch, the operands of a level and the node of an empty reduction from one place; no result changes (`reduce_levels.hpp`).
- 2026-12-28 — cli: Removed `PKG_CONFIG_EXECUTABLE` from the configure, which no CMake file here reads and CMake warned of (`configure_flags.py`).
- 2026-12-27 — cli: Changed the rules for the packages of a tree to sushicore's `PackageRules`, with the names of the libraries declared here (`library_packages.py`).
- 2026-12-27 — cli: Changed `services/build.py` to take one `BuildRequest` in place of eleven parameters, and the package rules to take the tree they serve; no command changes (`build_request.py`).
- 2026-12-27 — cli: Added `sb build --keep-going`, which goes on after an error with every step that does not need the failed one; it needs `sushicore` 0.31.1.
- 2026-12-27 — deps: Raised `sushicore` to 0.31.0, which reads both versions of a benchmark's results and leaves slowed rows out of a report (`cli/pyproject.toml`).
- 2026-12-27 — benchmarks: Fixed a tree without `SB_BUILD_BENCHMARKS` not compiling; five tests of `device_ceilings` include `benchmark_harness`, which only that switch adds (`applications/benchmarks/CMakeLists.txt`).
- 2026-12-27 — kernels: Closed B-51; a GEMM batch above 65,535 entries, a rank-one update above 65,535 rows and a transpose of that many images run on NVIDIA cards, where an axis of a launch takes no more groups (`outer_groups.hpp`).
- 2026-12-27 — kernels: Fixed a kernel with no element to write returning an event that was complete before its dependencies, in 20 places of the spatial, index, signal, blend and GEMM kernels (`submit_nothing.hpp`).
- 2026-12-27 — blas: Fixed `syrk`, `herk` and `gemm` launching a range of zero groups when the order or the batch is zero (`run_product.hpp`).
- 2026-12-27 — kernels: Changed the wide loads and stores to one aligned copy; they read a `sycl::vec` through a pointer to another type (`launch_1d.hpp`).
- 2026-12-27 — random: Fixed the HALF normal draw returning infinity for the largest words; it is computed in FLOAT32 and rounded once (`philox.hpp`).
- 2026-12-27 — spatial: Closed B-73; the eight older spatial operations refuse a written tensor that overlaps a read one (`test_spatial_overlap.cpp`).
- 2026-12-27 — blas: Closed B-168; the 15 YOLOv4 products of `benchmark_gemm` take 5.4 to 6.3 ms on an RTX 3080 Ti, against a target of 11.56 ms (`gemm_tile_choice.hpp`).
- 2026-12-27 — deps: Raised `sushicore` to 0.30.0, whose commands know what a build is for (`cli/pyproject.toml`).
- 2026-12-27 — benchmark_harness: Changed a row to start at the device's full speed, to be timed again when it slowed down, and to end after 3 s and at least 3 iterations; `full_speed` tells (`device_warmer.hpp`).
- 2026-12-27 — benchmarks: Fixed `device_ceilings` measuring a GPU below its clock; `--warmup-ms` works its cores and its memory first, and each run waits until both are back at speed (`mixed_load.hpp`).
- 2026-12-27 — reduction: Changed `nrm2` to find the rare ranges of an element with one integer test; 2^24 FLOAT64 elements on an RTX 3080 Ti take 0.297 ms in place of 0.585 with Intel LLVM (`reduce_1d.hpp`).
- 2026-12-26 — blas: Fixed `syr2k` and `her2k` telling the runtime of their second product alone, so a profile showed half their device time (`syr2k.hpp`).
- 2026-12-26 — blas: Fixed `trsm` solving a large system in one block when its right-hand sides fill the device, where order 2048 ran over 100 s on a Radeon of one unit (`triangular_solve_plan.hpp`).
- 2026-12-26 — cost: Added cost rules for 74 operations of the BLAS, sparse, random, reduction and LU families, with three shapes for matrix work (`cost_shape.hpp`).
- 2026-12-26 — engine: Added `OperandSet::reads`, `writes` and `updates` with an element count; a task's stated bytes now leave out what it does not touch (`operand_set.hpp`).
- 2026-12-26 — benchmarks: Added the HALF rate of the matrix units and the copy bandwidth at each working-set size to `device_ceilings --survey` (`matrix_unit_probe.hpp`).
- 2026-12-26 — benchmarks: Changed the HALF ceiling to the higher rate of single and paired halves, and the copy to the faster of one kernel and a kernel a pass (`multiply_add_chains.hpp`, `copy_rate.hpp`).
- 2026-12-26 — benchmark_harness: Added `skip_rows`, `kernel_work.hpp` and a row's `matrix_unit`, so a skipped row says why and a kernel launched on a queue states its cost (`benchmark_harness.hpp`).
- 2026-12-26 — launch: Added `uses_matrix_unit(KernelVariant)` (`kernel_variant.hpp`).
- 2026-12-26 — blas: Changed the `gemm deep` and `gemm strided` rows to name their product, since several shared one size (`benchmark_gemm.cpp`).
- 2026-12-26 — cli: Added `sb setup --runs-on any-machine`, which installs the CUDA and ROCm toolkits such a build needs, also without a card of theirs (`cli.py`).
- 2026-12-26 — cli: Added `--runs-on any-machine`, which compiles kernels for every GPU in `build/any-machine-<type>`, and `SUSHI_RUNS_ON` and the `runs_on` key (`SyclTarget.cmake`).
- 2026-12-26 — cli: Changed `sb package` to pack `build/any-machine-release` of the chosen SYCL toolchain (breaking); it packed `build/default-debug` (`cli.py`).
- 2026-12-26 — kernels: Fixed the HALF kernel for pairs returning no result on an AMD card that runs the code of its family, such as `gfx1034` (`amd_dot2_inner_product.hpp`).
- 2026-12-26 — cli: Changed the kernels of a build to those for the GPUs whose level in `sb devices` is `build` or above; the SushiRuntime package below holds the same (`cli/README.md`).
- 2026-12-26 — cli: Added `sb devices`, which lists the GPUs and the processor and sets what each is used for by every Sushi program (`cli/sushiblas/cli.py`).
- 2026-12-26 — cli: Removed `sb setup --no-gpu` (breaking); `SUSHI_DEVICES=cpu` in the environment leaves the GPU toolkits out (`cli/README.md`).
- 2026-12-26 — tests: Shortened two tests that ran products they never read, over their time limit on a slow runner (`test_blas_band.cpp`, `gemm_cases.hpp`).
- 2026-12-26 — blas: Added a benchmark of the GEMM kernel with an epilogue bare and inside `OffsetEpilogue` (`benchmark_gemm_epilogue.cpp`).
- 2026-12-26 — docs: Added a guide to sharing one operation among the cards and the processor of a machine (`docs/guides/SEVERAL_DEVICES.md`).
- 2026-12-26 — cmake: Fixed `SB_NVPTX_IMAGE_ARCHS` naming images a DPC++ build does not hold; the kernel choice of a build for several NVIDIA cards now follows the one image it has (`cmake/SyclTarget.cmake`).
- 2026-12-26 — cli: Added AMD's HIP runtime to a kit on Windows and Linux, and dropped the forced adapter list; `setup` puts the HIP adapter where the SYCL runtime looks (`services/sycl_plugins.py`).
- 2026-12-26 — cli: Added `sb report`, which measures every device of a machine into one file, packs a kit for a machine without a checkout and compares reports (`services/report_source.py`).
- 2026-12-26 — benchmarks: Added `--list` and `--survey` to `device_ceilings`: read bandwidth and latency at each working-set size, round trip and transfers (`device_survey.hpp`).
- 2026-12-26 — benchmark_harness: Added the result stream a benchmark program writes to the file `SUSHI_BENCH_RESULTS` names, with raw samples, stated costs and kernel variants (`result_session.hpp`).
- 2026-12-26 — launch: Added `to_string(KernelVariant)` and `K_LAST_KERNEL_VARIANT` (`kernel_variant.hpp`).
- 2026-12-26 — blas: Changed a GEMM with a caller's epilogue to launch the same kernels whole and in parts, so the caller compiles one set in place of two (`dispatch.hpp`).
- 2026-12-26 — blas_seam_kernels: Moved the depth slices of GEMM into the library, so a caller's epilogue compiles only their fold (`sum_depth_slices_extern.hpp`).
- 2026-12-26 — cmake: Moved 66 more tests without a kernel to the host sources of their programs (`umbrella`, `random_kernels`, `blas`).
- 2026-12-26 — blas: Changed six tests that need any epilogue to take the one whose kernels the library holds (`BoundChannelBiasEpilogue`).
- 2026-12-26 — blas: Compiled the triangular kernels five test files call once (`triangular_kernels.hpp`), and split the GEMM tests by the kernels they compile (`test_gemm_strategies.cpp`).
- 2026-12-26 — cmake: Moved four tests without a kernel to the host sources of their programs, where they take no device pass (`blas_seam_kernels`, `graph_primitives`).
- 2026-12-26 — cmake: Added a precompiled header the units with kernels share on SushiSYCL (`SushiBLASPrecompiledHeaders.cmake`).
- 2026-12-26 — cli: Raised sushicore to 0.29.4, whose target gives sources with kernels a precompiled header on SushiSYCL (`cli/pyproject.toml`).
- 2026-12-26 — blas_seam_kernels: Fixed three tests of the matrix product over the time limit of the sanitizer build (`tests/kernels/blas_seam_kernels/level3/`).
- 2026-12-25 — cli: Raised sushicore to 0.29.3 with the other repositories of the stack (`cli/pyproject.toml`).
- 2026-12-25 — cli: Fixed `sb test --package` compiling its consumer without reading the `build_jobs` key (`services/package_check.py`).

## v0.6.0 — 2026-12-25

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
