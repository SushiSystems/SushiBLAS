# Benchmarks tuning

## Remaining work

| ID | Pri | State | Title | Done when | Blocked by | Source | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RW-19 | P2 | unmeasured | Tune the blocking of the packed GEMM on the CPU | `benchmark_gemm_blocking` has run on the CPU device and the blocking follows the procedure of `DESIGN_GEMM_CPU`, section 10.4, answering the eight unknowns of… |  |  | 2026-10-19 |
| RW-20 | P2 | unmeasured | Settle the solve block widths | `benchmark_triangular` has set the two widths, 256 and 128 today, and whether a small TRMV needs a serial arm (`DESIGN_BLAS_L3`, sections 8 and 13) |  |  | 2026-10-19 |
| RW-21 | P2 | blocked | Decide from the runs whether `ScratchShelf` gets size classes above 4 KiB | the runs show whether a recorded `trmv`, a packed GEMM and a scattering sparse product need classes above 4 KiB, and the shelf follows | RW-19, RW-20 |  | 2026-10-19 |
| RW-22 | P2 | unmeasured | Run the benchmarks on a device other than the CPU | the benchmark figures exist for a GPU; those of 2026-10-07 are from one Ryzen 5 7600X on the tree before the break |  |  | 2026-10-19 |
| RW-110 | P2 | unmeasured | Measure the GEMM tile shapes on the RTX 3080 Ti and fill its table entries | `K_GEMM_TILE_TABLE` holds the sm_86 entries `benchmark_gemm_tiles` printed, and `benchmark_gemm` on `cuda:0` with the chosen shapes is no slower than with… |  | `docs/agent/2026_10_19_PARAMETRIC_GEMM_TILES/PLAN.md` | 2026-10-26 |
| RW-111 | P2 | unmeasured | Measure the binary size each GEMM tile shape adds | the size of the library and of the test binary with one, two and three shapes per dtype is recorded, and the catalog limit of three shapes is kept or moved by… |  | `docs/agent/2026_10_19_PARAMETRIC_GEMM_TILES/SPEC.md` | 2026-10-26 |
| RW-112 | P2 | open | Choose the SYRK and SYR2K tiles per device | the `syrk` and `syr2k` kernels take their tile from a catalog and a chooser, as the tiled GEMM does |  |  | 2026-10-26 |
| RW-113 | P2 | open | Choose the no-local GEMM register block per device | `GemmNoLocalTile` comes from a measured choice per device instead of one budget |  |  | 2026-10-26 |
| RW-114 | P2 | open | Read the HALF `joint_matrix` shapes from `matrix_combinations` | the HALF matrix kernel runs a shape the device lists, not only 16 x 16 x 16 |  |  | 2026-10-26 |
| RW-115 | P2 | open | Read the work-group limit of each compiled GEMM tile kernel | `admits_gemm_tile` refuses a shape whose compiled kernel accepts fewer work-items than it launches, through `get_kernel_info` on a named kernel |  |  | 2026-10-26 |
| RW-116 | P2 | open | Let the GEMM tile tuner write a user cache file | entries `benchmark_gemm_tiles` measured on a user's device are read at start without a rebuild, through a format `file-formats` defines |  |  | 2026-10-26 |
| RW-139 | P3 | open | Build each module's micro benchmarks into one benchmark program of Benchmark_ suites | Each module with benchmark_*.cpp files builds one benchmark program, and each file holds Benchmark_ suites instead of its own main() |  | `tests/library/umbrella/benchmark_elementwise.cpp` | 2026-11-07 |
| RW-168 | P1 | open | Run the YOLOv4 GEMM products at twice the speed of the Balanced tiled kernel | benchmark_gemm's 15 gemm yolov4 rows on the RTX 3080 Ti sum to at most half their Balanced sum, five runs, and every GEMM bits test passes |  | `docs/agent/2026_11_25_GEMM_YOLOV4/PLAN.md` | 2026-11-30 |
| RW-169 | P1 | open | Report the slice kernel of a depth-split GEMM as a device span of its node | A depth-split GEMM's record has the slice and fold kernels as spans of the node, with a test |  | `modules/kernels/blas_seam_kernels/include/SushiBLAS/blas_seam_kernels/sycl/level3/gemm_depth_sliced.hpp` | 2026-12-01 |

## Known issues

| ID | Origin | Symptom | Workaround | Fix | Source | Opened |
| --- | --- | --- | --- | --- | --- | --- |
