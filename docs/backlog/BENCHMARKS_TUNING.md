# Benchmarks tuning

| ID | Pri | State | Title | Done when | Blocked by | Source | Origin | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-168 | P1 | open | Run the YOLOv4 GEMM products at twice the speed of the Balanced tiled kernel | benchmark_gemm's 15 gemm yolov4 rows on the RTX 3080 Ti sum to at most half their Balanced sum, five runs, and every GEMM bits test passes |  | `docs/agent/2026_11_25_GEMM/PLAN.md` |  | 2026-11-30 |
| B-217 | P1 | open | Close the kernel gaps the benchmarks of 2026-12-15 measured | every phase docs/agent/2026_12_15_KERNEL_GAPS/PLAN.md implements is verified or withdrawn in its topic |  | `docs/agent/2026_12_15_KERNEL_GAPS/PLAN.md` |  | 2026-12-15 |
| B-224 | P1 | open | Track the cuBLAS and rocBLAS harnesses behind the published speedup ratios | Every cuBLAS and rocBLAS number in BENCHMARKS.md is produced by a program in this repository, run through sb |  | `docs/reference/BENCHMARKS.md` |  | 2026-12-15 |
| B-228 | P1 | open | Time gemv, trmv and tpmv at 8192 against a device-memory baseline | The 2026-12-14 kernels on device-memory tensors run no faster than the 2026-12-16 medians in the detail file, on the RTX 3080 Ti |  | `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/sycl/level2/tiled_rows.hpp` |  | 2026-12-16 |
