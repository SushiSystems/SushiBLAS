# Changelog

The entries dated before 2026-09-07 were reshaped to one line each on 2026-10-05, and their
original text is frozen in the changelog document in the version history.

## Unreleased

- 2026-12-10 — ci: Removed the job that built SushiAI against each commit (`.github/workflows/ci.yml`).
- 2026-12-10 — tooling: Set the tooling minimum to sushicore 0.23.0, gave the design topics the Solution and Literature review sections and phase ids 1 to n (`tools/settings.py`, `docs/design/`).
- 2026-12-09 — deps: Pinned SushiRuntime v0.8.0, whose work sharing the split of each operation states, and SushiLog v0.5.3 (`cli/sushistack.deps.toml`).
- 2026-12-08 — cli: Made `sb test` and `sb run` keep the SYCL runtime's persistent kernel cache in `sycl_cache/` of the build tree, so a kernel family compiles from SPIR-V once per tree, not per process (B-213, `sycl_jit_cache.py`).
- 2026-12-08 — tests: Removed 26 time-limit exemptions; with the kernel cache every GEMM, run_product, HER2K and substitution device test runs under 5 s (B-192, B-198, B-213).
- 2026-12-07 — engine: Added `ScratchPool::pending_block_count`, the returned blocks that wait for the work that used them (`scratch_pool.hpp`).
- 2026-12-07 — reduction: Set `K_COMPENSATION_BLOCK` to one, a Neumaier step per term, so a compensated sum keeps a small term beside a large one and the device matches the reference bit for bit (`reduce_1d.hpp`).
- 2026-12-07 — engine: Found the device of a task body's queue through `AdvancedControls::device_of`, so a body run on an in-order or profiling queue leases scratch (`runtime_scratch_source.hpp`).
- 2026-12-07 — build: Built the blas tests into their own program, `sushiblas_blas_tests`, through `OWN_PROGRAM`; with them the operations program passed the 2 GB a Windows program can load (`cmake/SushiBLASTests.cmake`).
- 2026-12-07 — blas: Refused a dtype outside a split's domain with `std::invalid_argument` before the split is stated, as every other refusal does (`level1_part.hpp`).
- 2026-12-07 — sparse: Stated the shared fold of `doti`, whose parts read the index and value bands of their leaves and the dense vector whole (B-104, `sparse/source/doti.cpp`).
- 2026-12-07 — engine: Added `Engine::set_work_sharing`, passed to the runtime, and the `PartKernelTable` an engine installs once, through which every split names the kernel of its parts (B-104, `part_kernel_table.hpp`).
- 2026-12-07 — engine: Added the writer and reader that pack a part's state into the words of the runtime's split cap, and the one binding pack (B-104, `part_parameters.hpp`, `part_binding.hpp`).
- 2026-12-07 — engine: Added an optional part kernel table and node buffer source to the recorder, the recording graph and its fixture, and made `TaskSink::states_splits()` pure (B-104, `task_recorder.hpp`).
- 2026-12-07 — engine: Added `NodeBufferSource`, the buffer a recorded node owns, with a runtime and a host form, beside the scratch pool (B-104, `node_buffer_source.hpp`).
- 2026-12-07 — engine: Added `OperandPart` and `make_operand_split`, the one part over a list of operands that the maps, the zips, broadcast, random and the spatial bricks share (B-104, `operand_part.hpp`).
- 2026-12-07 — blas: Changed a GEMM epilogue to `fn(value, row, col, ptrs...)` with `.reads`, `.writes` and `.writes_at`, bound by handle, so a GEMM with an epilogue states a split (B-104, `blas/dispatch.hpp`).
- 2026-12-07 — blas: Stated the split of GEMM and batched GEMM through one statement over the product's plan, and planned each part at submit for the queue it runs on (B-104, `gemm_split.hpp`).
- 2026-12-07 — blas: Stated the row split of GEMV, GBMV, and SYMV, SPMV and SBMV with their Hermitian kin when they take no workspace (B-104, `row_product_part.hpp`, `mirrored_product_part.hpp`).
- 2026-12-07 — blas: Stated the row split of GER and of SYR, HER, SYR2 and HER2 on the lower triangle, priced by the area of each part's trapezoid (B-104, `rank_update_part.hpp`).
- 2026-12-07 — blas: Stated the split of axpy, copy, scal, swap and rot over their elements, strided included (B-104, `level1_part.hpp`).
- 2026-12-07 — reduction: Added the leaf fold: a reduction cut into 1024-element leaves folded in ascending order, so its bits do not depend on where the runtime cuts (B-104, `leaf_fold.hpp`, `leaf_fold_split.hpp`).
- 2026-12-07 — reductions: Stated the shared fold of sum, mean, prod, max, min, asum, nrm2, argmax, argmin, `count_nonfinite`, `all` and `any` (B-104, `shared_fold.hpp`).
- 2026-12-07 — blas: Stated the shared fold of dot, dotu, dotc, asum, nrm2 and iamax (B-104, `level1_fold.hpp`).
- 2026-12-07 — sparse: Stated the row split of SpMV and SpMM without a transpose; a part reads the index and value arrays whole (B-104, `sparse_row_product_part.hpp`).
- 2026-12-07 — spatial: Stated the split over batch entries of pooling, `window_dot`, `col2im` and the nearest upsample backward (B-104, `window_part_parameters.hpp`).
- 2026-12-07 — random: Stated the split of every per-element fill on whole counter blocks, so each part writes the bytes the whole run writes there (B-104, `fill_part.hpp`).
- 2026-12-07 — functor_map: Stated the split of `BroadcastTask` over its outer index (B-104, `broadcast_part.hpp`).
- 2026-12-07 — engine: Fixed scratch blocks returned before the work that used them ended: a failed body, a closed shelf and every noted event now hold the block (B-104, `scratch_lease.hpp`).
- 2026-12-07 — engine: Changed scratch block sizes to include a fold counter cell at the end, and made `return_after` able to throw (B-104, `scratch.hpp`).
- 2026-12-07 — reduction: Folded a reduction's partials in the launch that writes them, through a counter cell, and compensated its sums in blocks of eight (B-194, `reduce_1d.hpp`).
- 2026-12-07 — blas_kernels: Fixed the group solve sizing its local memory without the device's reserve and alignment (B-194, `solve_local_memory.hpp`).
- 2026-12-07 — test_runner: Called `SushiLog::shut_down_logging()` last in both test mains (`test_main.cpp`, `small_test_main.cpp`).
- 2026-12-07 — tests: Moved the engine tests that call operations to the library tier's tests (B-190, `tests/library/umbrella`).
- 2026-12-07 — benchmark_harness: Added `RowFilter`: `--only=<text>` times only the rows whose label contains the text, in `benchmark_triangular` first (B-194, `benchmark_harness/row_filter.hpp`).
- 2026-12-06 — blas_kernels: Solved a diagonal block of the four triangular solves in a work-group on a GPU; a 4096 FLOAT64 TRSV on the RTX 3080 Ti takes 10.1 ms against 44.6 ms (B-194, `sycl/level3/blocked_substitution.hpp`).
- 2026-12-06 — blas_kernels: Ran the level 2 products on one `row_product`, the rank updates on one `rank_update` and the four triangular solves on one `substitute_in_blocks`, each over a matrix brick (B-194, `sycl/level2/row_product.hpp`).
- 2026-12-06 — blas: Fixed TRSV refusing a strided `b`; it takes the increment through the shared substitution (B-194, `sycl/level2/trsv.hpp`).
- 2026-12-06 — blas_seam_kernels: Chose every level 3 product with one `plan_product`, drawn once at recording, and launched it with one `run_product` (B-194, `level3/product_plan.hpp`).
- 2026-12-06 — blas: Fixed SYMM and HEMM leasing only the packed scratch, so they take the depth-sliced variant where GEMM would; their float results there follow the slice order (B-194, `symm.cpp`).
- 2026-12-06 — blas_seam_kernels: Fixed the depth split being decided on the Balanced tile whatever tile ran, and an unusable slice pin being dropped without a warning (B-194, `level3/product_plan.hpp`).
- 2026-12-06 — sparse_kernels: Fixed SYCL `spmm` with a transpose applying alpha to every term; it scatters per row block and applies alpha and beta once, so its float results can differ in the last bit (B-194, `sycl/spmm.hpp`).
- 2026-12-06 — logic: Changed `all` and `any` to a fixed-order count through the shared reduction, which also refuses a device-only input under `ForceReference` (B-194, `all.cpp`).
- 2026-12-06 — reduction: Added `group_fold`, the one work-group fold, with three endings, and the accumulator contract; the row fold, `orthonormalize` and the LU singular bound run on it (B-194, `reduce_1d.hpp`).
- 2026-12-06 — launch: Added `ElementView`, `IndexedView`, `strided_map` and `strided_zip_inplace`; level 1, the functor maps, broadcast, the gather family and the spatial element maps launch through them (B-194, `launch/strided_map.hpp`).
- 2026-12-06 — spatial_kernels: Ran pooling, `window_dot`, `col2im` and the nearest upsample backward on one `window_kernel` over a walk and a combine (B-194, `sycl/window_kernel.hpp`).
- 2026-12-06 — random_kernels: Ran every fill on one kernel over a Philox counter and a transform, on the device and the host, and moved it out of the operations module (B-194, `sycl/fill.hpp`).
- 2026-12-06 — benchmarks: Added twelve benchmark programs for the families that had none, `benchmark_gemm_tiles -- --variants` and the HALF deep rows of `benchmark_gemm` (B-194, `applications/benchmarks`).

- 2026-12-06 — umbrella: Kept the umbrella rule with `check_umbrella`: modules and tests include narrow headers, and `SushiBLAS.hpp` and the new `SushiBLASTesting.hpp` carry the caller surface (`SushiBLAS.hpp`, `tools/settings.py`).
- 2026-12-06 — engine: Kept scratch blocks above 4096 bytes idle for the next lease, up to 256 MiB a device; a depth-sliced GEMM no longer allocates and frees its partial sums each call (B-168, `scratch_large_idle.hpp`).
- 2026-12-06 — blas_seam_kernels: Changed the depth-slice plan to the shape whose block lies within C and to 512 work-items a compute unit; the fifteen YOLOv4 rows sum to 7.86 ms against 13.59 ms (B-168, `gemm_depth_slice_plan.hpp`).
- 2026-12-06 — blas: Added `benchmark_gemm_tiles -- --slices`, which times each role over a range of depth-slice counts (B-168, `benchmark_gemm_tiles.cpp`).
- 2026-12-06 — blas_seam_kernels: Changed the `Large` GEMM tile to an 8-deep K tile fetched inline; on the RTX 3080 Ti a 4096 FLOAT32 square takes 8.2 ms against 21.7 ms (B-168, `gemm_tile_catalog.hpp`).
- 2026-12-06 — blas_seam_kernels: Added the `Dense` GEMM tile role, a 64 x 64 block on 256 work-items, and named it for the small class of `NvidiaSm86` (B-168, `gemm_tile_table.hpp`).
- 2026-12-05 — blas_seam_kernels: Inlined `GemmStore::operator()`, so the store loop unrolls and release compiles again; the phase 3 store had made the tiled kernels about ten times slower (B-168, `gemm_store.hpp`).
- 2026-12-05 — blas_seam_kernels: Added the fetch of a K tile as a type, called or inlined, and an item aspect on the tile shape (B-168, `gemm_tile_fetch.hpp`).
- 2026-12-05 — blas_seam_kernels: Added four candidate tiles that take their K depth, timed by `benchmark_gemm_tiles` (B-168, `gemm_tile_candidates.hpp`).
- 2026-12-05 — blas_seam_kernels: Made a tile pipeline a type the kernel loop calls, `GemmStagedPipeline` or `GemmPrefetchedPipeline`, in place of an enum it branched on (`level3/gemm_tile_pipeline.hpp`, B-168).
- 2026-12-05 — blas_seam_kernels: Listed the tile roles once, so their names, traits and visitor are drawn from one list (`level3/gemm_tile_catalog.hpp`, B-168).
- 2026-12-05 — blas_seam_kernels: Split the SYCL GEMM kernels into a header each, `gemm_local_tiled.hpp`, `gemm_no_local.hpp`, `gemm_depth_split.hpp` and `gemm_staging.hpp`; `sycl/level3/gemm.hpp` keeps the selection (B-168).
- 2026-12-05 — blas_seam_kernels: Stored C through `GemmStore` in every GEMM kernel (`sycl/level3/gemm_store.hpp`, B-168).
- 2026-12-05 — blas_seam_kernels: Refused depth-slice scratch that is not aligned for a vector load, and made the tile pin an argument of `plan_gemm_depth_slices` (`level3/gemm_depth_slice_plan.hpp`, B-168).
- 2026-12-05 — blas: Fixed a GEMM that leased scratch and still built a split whose parts ran without it (`blas/dispatch.hpp`, B-168).
- 2026-12-05 — blas: Included only its own kernel headers in each BLAS operation source, so an edit to the GEMM kernel recompiles the sources that call it (`modules/operations/blas/source/`).
- 2026-12-05 — tests: Included the headers a test uses in place of the library umbrella, so a header edit recompiles the tests that read it (`tests/operations/`).
- 2026-12-05 — tests: Took the tolerance helper from the sushicore package in place of two copies (`cmake/SushiBLASTests.cmake`).
- 2026-12-05 — tooling: Moved to sushicore 0.21.1 and Python 3.11: one backlog of `B-<n>` ids, and `tomli` dropped (`cli/pyproject.toml`, `docs/backlog/ID_MAP.md`).
- 2026-12-01 — blas_seam_kernels: Summed the depth slices of a C within one `Balanced` block in the sparsest admitted shape, `Compact` on sm_86 (`level3/gemm_tile_choice.hpp`, B-168).
- 2026-12-01 — blas_seam_kernels: Fixed a depth-sliced GEMM node timed by its fold kernel alone, by returning the slice kernel's event too (`sycl/level3/gemm_depth_sliced.hpp`, B-169).
- 2026-12-01 — benchmark_harness: Fixed a profiled benchmark whose session did not start, by registering SushiProfiler's writers (`benchmark_harness/profile_session.hpp`).
- 2026-12-01 — cmake: Added `SB_HEADER_CHECKS`, which compiles every module header alone (`cmake/SushiBLASModule.cmake`, B-76).
- 2026-12-01 — broadcast: Added `BroadcastOps::apply`, which records a caller's functor (`broadcast/broadcast.hpp`, RW-163).
- 2026-12-01 — reductions: Added `top_k_mask_along`, the mask of the k largest of each row (`source/top_k_mask_along.cpp`, RW-99).
- 2026-12-01 — gather: Added `select_rows`, the index of the rows a mask selects (`source/select_rows.cpp`, RW-100).
- 2026-12-01 — blas: Added a `rot` that reads c and s from scalar tensors (`source/level1/rot.cpp`, RW-34).
- 2026-12-01 — arithmetic: Added `narrow`, which rounds a host value to HALF as a device does (`include/SushiBLAS/arithmetic/narrow.hpp`, RW-50).
- 2026-12-01 — kernels: Stored every reference result through `narrow` (`modules/kernels/`, RW-50).
- 2026-12-01 — nonlinear: Added `gelu_erf` and `gelu_erf_backward`, GELU by the error function (`source/gelu_erf.cpp`, RW-98).
- 2026-12-01 — operands: Added an implicit `BLASScalar` from `std::complex<float>` (`operands/scalar.hpp`, RW-42).
- 2026-12-01 — source: Spelled every function-local constexpr value `K_UPPER_SNAKE` (`modules/`, `tests/`, RW-9).
- 2026-12-01 — core: Removed `core/export.hpp`, whose `SUSHIBLAS_API` nothing used (`core/export.hpp`, RW-3).
- 2026-12-01 — nonlinear: Removed the unused C++20 `<numbers>` include (`source/gelu.cpp`, RW-3).
- 2026-12-01 — blas: Removed the placeholder `SparseBLAS` header; the sparse operations are `SparseOps` (`blas/sparse.hpp`, RW-2).
- 2026-12-01 — source: Grouped the includes of every C++ file as the contributing guide states (`modules/`, `tests/`, `applications/`, RW-75).
- 2026-12-01 — umbrella: Split the regression sentinels into one file per defect over a shared `sentinel_fixture.hpp`, each naming its tolerance (`test_SushiBLAS/`, RW-71).
- 2026-12-01 — cli: Tested the four services that had no test: discovery, diagnostics, the store package source and the project factory (`cli/tests/test_service_wiring.py`, B-65).
- 2026-12-01 — tests: Moved two suites that reach no runtime from Medium to Small (`Small_ScopedLogLevel`, `Small_TypedSuiteNaming`, RW-87).
- 2026-12-01 — tests: Cleared every known checker finding: test names spell no sign, one suite no longer mixes `TEST` and `TYPED_TEST`, and two accept-only tests check their refusal too (`tools/known_findings.toml` removed, B-133, B-159).
- 2026-12-01 — tools: Reported a function that is given dependency events and never uses them (`layering/check_engine_seams.py`, B-78).
- 2026-12-01 — reductions: Spelled the constants in two test messages by their current names (`test_reductions/`, RW-66).
- 2026-12-01 — spatial: Refused a written tensor that overlaps a read one in `im2col`, `col2im`, the pools, their backwards and `upsample_nearest` (`source/`, RW-73).
- 2026-12-01 — cli: Ended a `sb test --package` run whose DLL another process holds with one line instead of a traceback (`services/project.py`, B-84).
- 2026-12-01 — cli: Linked sushicore's configuration reference for colours and themes, and stated the default run target in one place (`cli/README.md`, B-82, B-83).
- 2026-12-01 — io: Printed a rank-0 tensor as its value (`source/print.cpp`, RW-64).
- 2026-12-01 — random: Checked that Poisson draws at the cap vary (`test_random_large_lambda.cpp`, B-138).
- 2026-12-01 — manifest: Named the repository's real address (`sushi-module.toml`, B-77).
- 2026-11-30 — blas_seam_kernels: Added the `Large` tile role, 128 x 128 in FLOAT32, which loads the next K tile while it computes one (`level3/gemm_tile_catalog.hpp`, B-168).
- 2026-11-28 — backlog: Closed six entries a reading of the code found finished and one whose engine call is gone, and unblocked RW-100 (`docs/backlog/`, RW-46, RW-93, RW-94, RW-96, RW-97, RW-101, RW-102).

## v0.3.1 — 2026-11-24

- 2026-11-24 — cli: Required SushiCore 0.17.1 with no upper bound and pinned SushiRuntime 0.7.2, SushiLog and SushiProfiler 0.5.2 (`pyproject.toml`, `sushistack.deps.toml`).
