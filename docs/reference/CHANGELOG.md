# Changelog

The entries dated before 2026-09-07 were reshaped to one line each on 2026-10-05, and their
original text is frozen in the changelog document in the version history.

## Unreleased

## v0.8.0 — 2026-12-31

- 2026-12-31 — ci: Named the kernel cache of a runner after the processor's features and the runner image as well as the processor (`restore-kernel-cache/action.yml`).
- 2026-12-31 — blas_kernels: Chose between the staged and the stored solution once per row of a triangular solve with many right sides, not at each step (`substitution_lane_solve.hpp`).
- 2026-12-31 — linalg_kernels: Moved the panel steps of the blocked LU into one function and forced `finish_panel` and `solve_upper_rows` inline, which leaves the device kernel without a stack (`lu_blocked.hpp`).
- 2026-12-31 — index_kernels: Changed `outranks` to take whether the first value comes first in place of two positions, and split the loop of `is_in_top_k` so that the compiler tests the ranked value for a NaN once (`selection.hpp`).
