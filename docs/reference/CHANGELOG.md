# Changelog

The entries dated before 2026-09-07 were reshaped to one line each on 2026-10-05, and their
original text is frozen in the changelog document in the version history.

## Unreleased

- 2026-12-31 — blas_kernels: Chose between the staged and the stored solution once per row of a triangular solve with many right sides, not at each step (`substitution_lane_solve.hpp`).
- 2026-12-31 — linalg_kernels: Moved the panel steps of the blocked LU into one function and forced `finish_panel` and `solve_upper_rows` inline, which leaves the device kernel without a stack (`lu_blocked.hpp`).
- 2026-12-31 — index_kernels: Changed `outranks` to take whether the first value comes first in place of two positions, and split the loop of `is_in_top_k` so that the compiler tests the ranked value for a NaN once (`selection.hpp`).

## v0.7.2 — 2026-12-31

- 2026-12-31 — cli: Added SushiSYCL and the NVIDIA tools it needs to what `sb setup` installs after `sb toolchain sushisycl` (`cli.py`).
- 2026-12-31 — deps: Changed the pinned SushiRuntime to v0.13.2, whose runtimes have SYCL contexts of their own: arguments of two no longer mix, and a kernel cannot read USM of a `sycl::queue` you made (`sushistack.deps.toml`).
- 2026-12-30 — deps: Changed the pinned SushiRuntime to v0.13.1, which lists a GPU before the processor on SushiSYCL and AdaptiveCpp too (`sushistack.deps.toml`).
- 2026-12-30 — ci: Added a job that builds SushiBLAS on SushiSYCL, on Linux and Windows, and runs its tests as often as the workflow's input `repeat` says, once by default (`ci.yml`).
