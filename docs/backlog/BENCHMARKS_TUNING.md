# Benchmarks tuning

| ID | Pri | State | Title | Done when | Blocked by | Source | Origin | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-217 | P1 | open | Close the kernel gaps the benchmarks of 2026-12-15 measured | every phase docs/agent/2026_12_15_KERNEL_GAPS/PLAN.md implements is verified or withdrawn in its topic |  | `docs/design/README.md` |  | 2026-12-15 |
| B-224 | P1 | open | Track the cuBLAS and rocBLAS harnesses behind the published speedup ratios | Every cuBLAS and rocBLAS number in BENCHMARKS.md is produced by a program in this repository, run through sb |  | `docs/reference/BENCHMARKS.md` |  | 2026-12-15 |
| B-228 | P1 | open | Time gemv, trmv and tpmv at 8192 against a device-memory baseline | The 2026-12-14 kernels on device-memory tensors run no faster than the 2026-12-16 medians in the detail file, on the RTX 3080 Ti |  | `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/sycl/level2/tiled_rows.hpp` |  | 2026-12-16 |
