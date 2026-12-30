# Changelog

The entries dated before 2026-09-07 were reshaped to one line each on 2026-10-05, and their
original text is frozen in the changelog document in the version history.

## Unreleased

- 2026-12-31 — cli: Added SushiSYCL and the NVIDIA tools it needs to what `sb setup` installs after `sb toolchain sushisycl` (`cli.py`).
- 2026-12-31 — deps: Changed the pinned SushiRuntime to v0.13.2, whose runtimes have SYCL contexts of their own: arguments of two no longer mix, and a kernel cannot read USM of a `sycl::queue` you made (`sushistack.deps.toml`).
- 2026-12-30 — deps: Changed the pinned SushiRuntime to v0.13.1, which lists a GPU before the processor on SushiSYCL and AdaptiveCpp too (`sushistack.deps.toml`).
- 2026-12-30 — ci: Added a job that builds SushiBLAS on SushiSYCL, on Linux and Windows, and runs its tests as often as the workflow's input `repeat` says, once by default (`ci.yml`).

## v0.7.1 — 2026-12-29

- 2026-12-29 — benchmarks: Added the ColumnMajor deep products to the known gaps; the three rounds of 2026-12-28 had measured them and no table showed them (`BENCHMARKS.md`).
- 2026-12-29 — benchmarks: Fixed `sb bench cublas` without sizes printing no sized row on Windows, where the table of the families copied its sizes before they were made (`row_families.hpp`).
- 2026-12-29 — benchmarks: Added `SB_CUBLAS_ROOT`, a folder of cuBLAS outside the CUDA toolkit, and a line that names each file `cublas_reference` is left out for (`SushiBLASCuBLAS.cmake`).
- 2026-12-29 — deps: Raised SushiRuntime to v0.13.0 (`cli/sushistack.deps.toml`).
- 2026-12-28 — operations: Changed the operations that record a pair to promise fixed work, so a replay can hold them; triangular solves, `sptrsv`, the FFT and the largest FLOAT32 products do not (`ENGINE_AND_RECORDER.md`).
- 2026-12-28 — engine: Added `TaskDescription::submits_fixed_work`, the promise by which a command graph may record a body that submits several kernels or leases scratch (`task_description.hpp`, `graph_task_sink.hpp`).
- 2026-12-28 — engine: Added scratch that stays with a recorded body until the graph drops its task, at most 256 MiB a device (`recorded_scratch.hpp`, `scratch_recorded_hold.hpp`).
- 2026-12-28 — launch: Added `Device::records_commands()`, which tells a queue that records a command graph from one that runs; a launch of resident groups throws on the first (`recording_queue.hpp`).
- 2026-12-28 — operations: Changed the one-kernel elementwise, logic, nonlinear and broadcast operations to record a command group outside `ForceReference`, so a graph of them can run chained or replayed (`task_recorder.hpp`).
- 2026-12-28 — functor_map: Changed the map, zip, broadcast and index tasks to name their kernel in `launch(KernelRun&)`, which their pair form calls too (`map_task.hpp`, `zip_part.hpp`, `broadcast_task.hpp`, `index_task.hpp`).
