# Changelog

The entries dated before 2026-09-07 were reshaped to one line each on 2026-10-05, and their
original text is frozen in the changelog document in the version history.

## Unreleased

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
- 2026-12-01 — tests: Moved two suites that reach no runtime from Medium to Small (`Small_ScopedLogLevel`, `Small_TypedSuiteNaming`, RW-87).
- 2026-12-01 — reductions: Spelled the constants in two test messages by their current names (`test_reductions/`, RW-66).
- 2026-12-01 — spatial: Refused a written tensor that overlaps a read one in `im2col`, `col2im`, the pools, their backwards and `upsample_nearest` (`source/`, RW-73).
- 2026-12-01 — io: Printed a rank-0 tensor as its value (`source/print.cpp`, RW-64).
- 2026-11-28 — backlog: Closed six entries a reading of the code found finished and one whose engine call is gone, and unblocked RW-100 (`docs/backlog/`, RW-46, RW-93, RW-94, RW-96, RW-97, RW-101, RW-102).

## v0.3.1 — 2026-11-24

- 2026-11-24 — cli: Required SushiCore 0.17.1 with no upper bound and pinned SushiRuntime 0.7.2, SushiLog and SushiProfiler 0.5.2 (`pyproject.toml`, `sushistack.deps.toml`).
