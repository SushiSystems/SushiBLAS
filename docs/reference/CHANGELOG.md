# Changelog

The entries dated before 2026-09-07 were reshaped to one line each on 2026-10-05, and their
original text is frozen in the changelog document in the version history.

## Unreleased

- 2026-12-17 — tooling: Required sushicore 0.25.6, whose setup survives a refused download on Windows (`cli/pyproject.toml`, `tools/settings.py`).
- 2026-12-17 — build: Staged the example programs' DLLs once, which removes a race that failed parallel Windows builds (`applications/examples/CMakeLists.txt`).
- 2026-12-17 — blas: Cut the packed seam tests to the smallest shapes a profile packs, so they fit the time limit where fp16 is emulated (`packed_product_harness.hpp`).
- 2026-12-17 — tooling: Staged the DLLs of the test programs once, since parallel links on Windows copied over a DLL another link was reading (`cmake/SushiBLASTests.cmake`).
- 2026-12-17 — graph_primitives: Fixed a host buffer and the scratch of a scan getting the same handle, because a program and the library each held a handle counter (`host_buffer.hpp`).
- 2026-12-17 — dependencies: Fixed `sb setup` refusing SushiRuntime v0.8.1, whose pin named the commit of another tag (`cli/sushistack.deps.toml`).
- 2026-12-15 — dependencies: Moved the exact sushicore 0.25.4 pin to `.github/constraints.txt`, read through `PIP_CONSTRAINT`; `cli/pyproject.toml` keeps the lower bound the pin checker requires.
- 2026-12-15 — launch: Fixed the Windows SPIR-V device link: `FastDivisor` and Philox take high multiplies from `sycl::mul_hi` in SPIR-V code, since the translator refuses `llvm.umulh`.
- 2026-12-15 — graph_primitives: Fixed the Linux link of the foundation tests: the primitive recorders, buffers, options and windows are exported, so `prefix_scan` and `counting_sort` leave the library.

## v0.4.1 — 2026-12-15

- 2026-12-15 — dependencies: Pinned SushiRuntime v0.8.1, whose CLI starts on sushicore 0.25.1 and later (`cli/sushistack.deps.toml`).
- 2026-12-15 — tooling: Required sushicore 0.25.4, whose unlinked checker leaves Unity projects out (`cli/pyproject.toml`, `tools/settings.py`).
- 2026-12-15 — tooling: Required sushicore 0.25.3, which reads binary Unity references and FindAssets type filters (`cli/pyproject.toml`, `tools/settings.py`).
- 2026-12-15 — docs: Added the headline cuBLAS comparison to the root README and stated what is measured (`README.md`).
- 2026-12-15 — tooling: Required sushicore 0.25.2, whose unlinked checker keeps each stack's rules in its adapters (`cli/pyproject.toml`, `tools/settings.py`).
- 2026-12-15 — cluster: Said that TensorPack packs into pinned host memory and that `ForceReference` refuses a device-only tensor (`tensor_pack.hpp`).
- 2026-12-14 — umbrella: Made `SushiBLAS.hpp` include `core/export.hpp`, the export macros of the shared library (`SushiBLAS.hpp`).
- 2026-12-14 — tooling: Required sushicore 0.25.1, whose unlinked checker no longer reports vendored, harness, route and excused files (`cli/pyproject.toml`, `tools/settings.py`).
- 2026-12-14 — blas_kernels: Padded and widened the mirrored level 2 tiles, with one work-group per active stored tile of the band (`mirrored_tiles.hpp`).
- 2026-12-14 — random_kernels: Stored the Philox output of an aligned block in one 128-bit write when the element type is real and 4 or 8 bytes wide (`fill.hpp`).
- 2026-12-14 — blend_kernels: Specialized the blend of 3x4 and 4x4 transforms at compile time, with the transform accumulated in registers (`blend_transforms.hpp`).
- 2026-12-14 — signal_kernels: Fused the small FFTs in work-group local memory and added a Bailey 4-step transform for square lengths (`fft.hpp`).
- 2026-12-14 — index_kernels: Gathered `add_rows` through an inverted index, a deterministic path that takes device scratch from the caller (`rows.hpp`, `add_rows.cpp`).
- 2026-12-14 — sparse_kernels: Added the sub-group SpMV kernel and the level-set SpTRSV, whose levels `SptrsvLevels` partitions by Kahn's algorithm (`spmv.hpp`, `sptrsv.hpp`).
- 2026-12-14 — spatial_kernels: Precomputed the bilinear taps with fast divisors, vectorized im2col in 128-bit steps and added a vectorized bilinear backward (`bilinear_taps.hpp`, `im2col.hpp`).
- 2026-12-14 — blas_seam_kernels: Added the tensor core GEMM paths, a joint-matrix tile with double-buffered local staging (`gemm_joint_matrix.hpp`).
- 2026-12-14 — blas_seam_kernels: Bounded the depth-slice count of a GEMM by occupancy, a work-per-slice floor and a scratch budget in bytes (`gemm_depth_slice_plan.hpp`).
- 2026-12-14 — engine: Forwarded `TaskDescription::orders_after_dependencies` to the task graph, cleared under ForceReference, so the runtime can release successors at submit time (`task_description.hpp`, `graph_task_sink.cpp`).
- 2026-12-14 — reduction: Planned the axis reduction by occupancy, choosing between one item, one sub-group and one work-group per segment (`reduce_axis.hpp`).
- 2026-12-14 — reduction: Folded the ragged tail of a 1D reduction into the lane partials, which read aligned input in 128-bit blocks (`reduce_1d.hpp`).
- 2026-12-14 — launch: Vectorized `strided_map` and `strided_zip_inplace` with 128-bit inner-axis loads over contiguous or broadcast views (`strided_map.hpp`).
- 2026-12-14 — launch: Added the SYCL-free `FastDivisor32` and `FastDivisor64` and `CoordinateSplit`, which splits a flat index without hardware division (`fast_divisor.hpp`, `coordinate_split.hpp`).
- 2026-12-14 — core: Built the library as a shared library with hidden visibility and exported symbols through `SUSHIBLAS_API` (`export.hpp`, `SushiBLASModule.cmake`).
