# Benchmarks

Measured GPU performance of SushiBLAS on two accelerators in one Windows 10 IoT LTSC workstation: an NVIDIA GeForce RTX 3080 Ti compared against NVIDIA cuBLAS 12.6, and the AMD Ryzen 5 7600X integrated AMD Radeon Graphics compared against AMD rocBLAS 10.1.0, alongside full-suite results for the non-BLAS operation families on both devices.

## Environment and methodology

Unless a section names another date, the RTX 3080 Ti measurements on this page were taken on 2026-12-14 and the AMD Radeon Graphics integrated GPU measurements on 2026-12-15, on the same machine under the same warm-up and timing rules.

| Parameter | Setting |
| --- | --- |
| Host OS | Windows 10 IoT LTSC |
| Device | NVIDIA GeForce RTX 3080 Ti (Ampere GA102, SM 8.6, 80 SMs, 6 MB L2, 100 KiB local memory per SM) |
| Hardware reference rates | 34.1 TFLOP/s FP32, 0.53 TFLOP/s FP64, 68.0 TFLOP/s FP16+FP32 Tensor Core at 1665 MHz (79.9 TFLOP/s at 1950 MHz boost), 816 GB/s DRAM copy |
| SushiBLAS build | Release (`sb build --type release --benchmarks`), the intel-llvm SYCL compiler targeting `nvidia_gpu_sm_86`, record mode `Auto` |
| Reference library | NVIDIA cuBLAS 12.6 (version 120600), default math (exact FP32 SIMT, no TF32), FP16 Tensor Ops with FP32 accumulation, compiled with `nvcc -O3 -arch=sm_86` |
| Timing harness | 2 warm-up iterations followed by 10 timed iterations around full device synchronisation; tables report median wall time and derived throughput, and with `SB_BENCH_PROFILE` set a `device ms` column, the median device span of the timed iterations |

Sustained `FLOAT64` 4096 runs draw enough board power on this consumer GPU to drop the graphics clock from 1950 MHz to 780 MHz for subsequent kernels. `FLOAT32`, `HALF` and cuBLAS runs were timed with `FLOAT64` 4096 isolated and verified at boost clock through `nvidia-smi`.

For Level 2 rank updates (`ger`, `syr`, `syr2`, `spr`, `spr2`, `her`, `her2`), SushiBLAS's benchmark harness uses `alpha = 0` to keep the target matrix bounded across iterations while executing the full kernel. Because cuBLAS short-circuits `alpha = 0` on the host in under 0.001 ms, the cuBLAS rank-update harness uses a non-zero scalar (`1e-7` for 32-bit, `1e-12` for 64-bit) so both libraries time real kernel execution.

Reproduce the SushiBLAS suites with `sb bench <name>`, for example `sb bench gemm -- 4096`, `sb bench triangular -- 512 4096`, `sb bench level1`, `sb bench band_packed` and `sb bench blas_complex`.

## Summary against cuBLAS 12.6

Where SushiBLAS matches or exceeds cuBLAS 12.6 on RTX 3080 Ti (ratio above 1.00x means SushiBLAS is faster):

| Family | Operation (RTX 3080 Ti) | SushiBLAS | cuBLAS 12.6 | Speedup vs cuBLAS |
| --- | --- | --- | --- | --- |
| Level 3 Tensor Core | `gemm` HALF 4096 ColumnMajor | 1.867 ms (73.62 TFLOP/s) | 2.266 ms (60.66 TFLOP/s) | **1.21x** |
| Level 3 Tensor Core | `gemm` HALF 4096 RowMajor | 1.917 ms (71.70 TFLOP/s) | 2.270 ms (60.55 TFLOP/s) | **1.18x** |
| Level 3 FP64 | `gemm` FLOAT64 4096 ColumnMajor | 234.50 ms (586.10 GFLOP/s) | 263.79 ms (521.02 GFLOP/s) | **1.12x** |
| Level 3 FP64 | `symm` FLOAT64 4096 ColumnMajor | 227.91 ms (603.05 GFLOP/s) | 265.24 ms (518.16 GFLOP/s) | **1.16x** |
| Level 3 Symmetric | `syr2k` FLOAT32 4096 ColumnMajor | 6.008 ms (22.88 TFLOP/s) | 6.886 ms (19.96 TFLOP/s) | **1.15x** |
| Level 3 Symmetric | `syrk` FLOAT32 4096 ColumnMajor | 3.136 ms (21.91 TFLOP/s) | 3.439 ms (19.98 TFLOP/s) | **1.10x** |
| Level 3 Symmetric | `symm` FLOAT32 4096 ColumnMajor / RowMajor | 11.212 ms / 7.974 ms | 12.028 ms (ColumnMajor) | **1.07x / 1.51x** |
| Level 3 Deep GEMM | `gemm` deep FLOAT32 128x576x46208 RowMajor | 0.383 ms (17.78 TFLOP/s) | 0.616 ms (11.06 TFLOP/s) | **1.61x** |
| Level 3 Deep GEMM | `gemm` deep FLOAT32 64x288x184832 RowMajor | 0.487 ms (13.98 TFLOP/s) | 0.547 ms (12.46 TFLOP/s) | **1.12x** |
| Level 2 Triangular | `trmv` FLOAT32 8192 ColumnMajor | 0.261 ms (128.5 Gelem/s) | 0.799 ms (42.0 Gelem/s) | **3.06x** |
| Level 2 Packed Rank | `spr` / `spr2` FLOAT64 8192 ColumnMajor | 0.685 / 0.784 ms | 2.080 / 2.325 ms | **3.04x / 2.97x** |
| Level 2 Symmetric | `symv` FLOAT32 8192 ColumnMajor | 0.384 ms (174.8 Gelem/s) | 0.434 ms (154.8 Gelem/s) | **1.13x** |
| Level 1 | `swap` FLOAT32 16M | 0.353 ms (760.98 GB/s) | 0.378 ms (709.68 GB/s) | **1.07x** |

## Level 3 BLAS: GEMM

### Square GEMM

| Shape and layout | Dtype | SushiBLAS median | SushiBLAS rate | cuBLAS median | cuBLAS rate | Ratio |
| --- | --- | --- | --- | --- | --- | --- |
| 1024 RowMajor | HALF | 0.111 ms | 19.38 TFLOP/s | 0.054 ms | 40.10 TFLOP/s | 0.49x |
| 2048 ColumnMajor | HALF | 0.331 ms | 51.87 TFLOP/s | 0.300 ms | 57.30 TFLOP/s | 0.91x |
| 2048 RowMajor | HALF | 0.354 ms | 48.55 TFLOP/s | 0.300 ms | 57.30 TFLOP/s | 0.85x |
| 4096 ColumnMajor | HALF | 1.867 ms | 73.62 TFLOP/s | 2.266 ms | 60.66 TFLOP/s | **1.21x** |
| 4096 RowMajor | HALF | 1.917 ms | 71.70 TFLOP/s | 2.270 ms | 60.55 TFLOP/s | **1.18x** |
| 1024 RowMajor | FLOAT32 | 0.192 ms | 11.18 TFLOP/s | 0.127 ms | 16.90 TFLOP/s | 0.66x |
| 2048 ColumnMajor | FLOAT32 | 1.088 ms | 15.79 TFLOP/s | 0.780 ms | 22.03 TFLOP/s | 0.72x |
| 2048 RowMajor | FLOAT32 | 1.067 ms | 16.11 TFLOP/s | 0.781 ms | 22.00 TFLOP/s | 0.73x |
| 4096 ColumnMajor | FLOAT32 | 6.832 ms | 20.12 TFLOP/s | 5.626 ms | 24.43 TFLOP/s | 0.82x |
| 4096 RowMajor | FLOAT32 | 6.754 ms | 20.35 TFLOP/s | 5.635 ms | 24.39 TFLOP/s | 0.83x |
| 2048 ColumnMajor | FLOAT64 | 33.253 ms | 516.64 GFLOP/s | 39.337 ms | 436.74 GFLOP/s | **1.18x** |
| 2048 RowMajor | FLOAT64 | 34.082 ms | 504.08 GFLOP/s | 35.614 ms | 482.39 GFLOP/s | **1.05x** |
| 4096 ColumnMajor | FLOAT64 | 234.496 ms | 586.10 GFLOP/s | 263.786 ms | 521.02 GFLOP/s | **1.12x** |
| 4096 RowMajor | FLOAT64 | 235.856 ms | 582.72 GFLOP/s | 263.693 ms | 521.21 GFLOP/s | **1.12x** |

At 4096 `HALF`, SushiBLAS reaches 92.2% of the RTX 3080 Ti's 79.9 TFLOP/s boost-clock Tensor Core ceiling. At 2048 `HALF`, a standalone cool RowMajor run measures 0.321 ms (53.44 TFLOP/s, 0.93x cuBLAS); the table records the full default suite median (0.354 ms).

### Deep-K and YOLOv4 GEMM (RowMajor)

| Shape (M x N x K) | Dtype | SushiBLAS median | SushiBLAS rate | cuBLAS median | cuBLAS rate | Ratio |
| --- | --- | --- | --- | --- | --- | --- |
| Deep 32 x 27 x 739328 | FLOAT32 | 0.336 ms | 3.80 TFLOP/s | 0.231 ms | 5.53 TFLOP/s | 0.69x |
| Deep 64 x 288 x 184832 | FLOAT32 | 0.487 ms | 13.98 TFLOP/s | 0.547 ms | 12.46 TFLOP/s | **1.12x** |
| Deep 128 x 576 x 46208 | FLOAT32 | 0.383 ms | 17.78 TFLOP/s | 0.616 ms | 11.06 TFLOP/s | **1.61x** |
| Deep 256 x 1152 x 11552 | FLOAT32 | 0.389 ms | 17.52 TFLOP/s | 0.330 ms | 20.65 TFLOP/s | 0.85x |
| Deep 512 x 2304 x 2888 | FLOAT32 | 0.387 ms | 17.62 TFLOP/s | 0.303 ms | 22.45 TFLOP/s | 0.78x |
| Deep 32 x 27 x 739328 | HALF | 0.299 ms | 4.27 TFLOP/s | 0.147 ms | 8.71 TFLOP/s | 0.49x |
| Deep 64 x 288 x 184832 | HALF | 0.270 ms | 25.22 TFLOP/s | 0.236 ms | 28.88 TFLOP/s | 0.87x |
| Deep 128 x 576 x 46208 | HALF | 0.200 ms | 34.08 TFLOP/s | 0.148 ms | 45.91 TFLOP/s | 0.74x |
| Deep 256 x 1152 x 11552 | HALF | 0.199 ms | 34.20 TFLOP/s | 0.150 ms | 45.27 TFLOP/s | 0.75x |
| YOLOv4 15-shape sum | FLOAT32 | 5.791 ms | 15 shapes | 4.322 ms | 15 shapes | 0.75x |

Inside the 15-shape YOLOv4 FP32 workload, SushiBLAS beats cuBLAS on `dW 64x288x184832` (0.489 vs 0.546 ms) and `dW 128x1152x11552` (0.221 vs 0.279 ms), and trails on the forward (`F`) and input-gradient (`dX`) rectangular shapes where cuBLAS dispatches specialised 128x64 and 64x128 warp tiles.

## Level 3 BLAS: symmetric and triangular (`N = 4096`, ColumnMajor)

| Operation | Dtype | SushiBLAS median | SushiBLAS rate | cuBLAS median | cuBLAS rate | Ratio |
| --- | --- | --- | --- | --- | --- | --- |
| `symm` (Left, Lower) | FLOAT32 | 11.212 ms | 12.26 TFLOP/s | 12.028 ms | 11.43 TFLOP/s | **1.07x** |
| `syrk` (Lower, NoTrans) | FLOAT32 | 3.136 ms | 21.91 TFLOP/s | 3.439 ms | 19.98 TFLOP/s | **1.10x** |
| `syr2k` (Lower, NoTrans) | FLOAT32 | 6.008 ms | 22.88 TFLOP/s | 6.886 ms | 19.96 TFLOP/s | **1.15x** |
| `trsm` r=8 | FLOAT32 | 4.928 ms | 27.23 GFLOP/s | 0.903 ms | 148.64 GFLOP/s | 0.18x |
| `trsm` r=n | FLOAT32 | 17.472 ms | 3.93 TFLOP/s | 6.682 ms | 10.28 TFLOP/s | 0.38x |
| `trmv` (Lower, NonUnit) | FLOAT32 | 0.092 ms | 182.06 GFLOP/s | 0.151 ms | 110.89 GFLOP/s | **1.64x** |
| `trsv` (Lower, NonUnit) | FLOAT32 | 4.994 ms | 3.36 GFLOP/s | 0.274 ms | 61.33 GFLOP/s | 0.05x |
| `symm` (Left, Lower) | FLOAT64 | 227.905 ms | 603.05 GFLOP/s | 265.244 ms | 518.16 GFLOP/s | **1.16x** |
| `syrk` (Lower, NoTrans) | FLOAT64 | 119.936 ms | 572.97 GFLOP/s | 132.748 ms | 517.67 GFLOP/s | **1.11x** |
| `syr2k` (Lower, NoTrans) | FLOAT64 | 235.584 ms | 583.40 GFLOP/s | 263.836 ms | 520.93 GFLOP/s | **1.12x** |
| `trsm` r=8 | FLOAT64 | 7.245 ms | 18.52 GFLOP/s | 1.783 ms | 75.27 GFLOP/s | 0.25x |
| `trsm` r=n | FLOAT64 | 160.970 ms | 426.91 GFLOP/s | 152.920 ms | 449.38 GFLOP/s | 0.95x |
| `trmv` (Lower, NonUnit) | FLOAT64 | 0.193 ms | 86.84 GFLOP/s | 0.250 ms | 66.99 GFLOP/s | **1.30x** |
| `trsv` (Lower, NonUnit) | FLOAT64 | 12.029 ms | 1.39 GFLOP/s | 0.494 ms | 33.94 GFLOP/s | 0.04x |

In RowMajor at `N = 4096`, SushiBLAS reaches 7.974 ms (17.24 TFLOP/s) on `symm` FP32, 16.557 ms (4.15 TFLOP/s) on `trsm` r=n FP32, 159.491 ms (430.87 GFLOP/s, 0.96x cuBLAS) on `trsm` r=n FP64, and 0.071 ms (237.30 GFLOP/s) on `trmv` FP32.

## Level 2 BLAS (`N = 8192`, ColumnMajor, bandwidth `K_BAND = 8`)

| Operation | FLOAT32 SushiBLAS | FLOAT32 cuBLAS | FP32 ratio | FLOAT64 SushiBLAS | FLOAT64 cuBLAS | FP64 ratio |
| --- | --- | --- | --- | --- | --- | --- |
| `gemv` | 0.336 ms | 0.335 ms | 1.00x | 0.793 ms | 0.682 ms | 0.86x |
| `gemv` T | 0.331 ms | 0.322 ms | 0.97x | 0.712 ms | 0.641 ms | 0.90x |
| `gbmv` | 0.020 ms | 0.024 ms | **1.20x** | 0.023 ms | 0.026 ms | **1.13x** |
| `symv` | 0.384 ms | 0.434 ms | **1.13x** | 0.811 ms | 0.723 ms | 0.89x |
| `sbmv` | 0.030 ms | 0.019 ms | 0.63x | 0.036 ms | 0.019 ms | 0.53x |
| `spmv` | 0.731 ms | 0.569 ms | 0.78x | 1.022 ms | 0.799 ms | 0.78x |
| `trmv` (Upper, Unit) | 0.261 ms | 0.799 ms | **3.06x** | 0.543 ms | 0.951 ms | **1.75x** |
| `tbmv` | 0.024 ms | 0.027 ms | **1.13x** | 0.025 ms | 0.028 ms | **1.12x** |
| `tpmv` | 0.347 ms | 0.339 ms | 0.98x | 0.613 ms | 0.614 ms | 1.00x |
| `trsv` | 8.976 ms | 0.518 ms | 0.06x | 9.670 ms | 0.947 ms | 0.10x |
| `tbsv` | 3.707 ms | 3.506 ms | 0.95x | 5.736 ms | 3.816 ms | 0.67x |
| `tpsv` | 8.803 ms | 5.220 ms | 0.59x | 10.734 ms | 5.691 ms | 0.53x |
| `ger` | 0.681 ms | 0.661 ms | 0.97x | 1.330 ms | 1.323 ms | 0.99x |
| `syr` | 0.398 ms | 0.383 ms | 0.96x | 0.686 ms | 0.677 ms | 0.99x |
| `syr2` | 0.410 ms | 0.385 ms | 0.94x | 0.781 ms | 0.679 ms | 0.87x |
| `spr` | 0.418 ms | 1.177 ms | **2.82x** | 0.685 ms | 2.080 ms | **3.04x** |
| `spr2` | 0.431 ms | 1.157 ms | **2.68x** | 0.784 ms | 2.325 ms | **2.97x** |

In RowMajor at `N = 8192`, SushiBLAS reaches 0.194 ms on `trmv` FP32, 0.196 ms on `tpmv` FP32, 0.407 ms on `trmv` FP64 and 0.398 ms on `tpmv` FP64.

## Level 1 BLAS (`N = 16,777,216`)

| Operation | FLOAT32 SushiBLAS | FLOAT32 cuBLAS | FP32 ratio | FLOAT64 SushiBLAS | FLOAT64 cuBLAS | FP64 ratio |
| --- | --- | --- | --- | --- | --- | --- |
| `axpy` | 0.267 ms (754.9 GB/s) | 0.252 ms (798.6 GB/s) | 0.95x | 0.532 ms (757.4 GB/s) | 0.496 ms (811.1 GB/s) | 0.93x |
| `copy` | 0.182 ms (737.9 GB/s) | 0.171 ms (784.0 GB/s) | 0.94x | 0.346 ms (775.9 GB/s) | 0.335 ms (801.2 GB/s) | 0.97x |
| `scal` | 0.182 ms (736.3 GB/s) | 0.172 ms (780.8 GB/s) | 0.94x | 0.353 ms (761.4 GB/s) | 0.336 ms (797.9 GB/s) | 0.95x |
| `swap` | 0.353 ms (761.0 GB/s) | 0.378 ms (709.7 GB/s) | **1.07x** | 0.688 ms (780.5 GB/s) | 0.662 ms (811.2 GB/s) | 0.96x |
| `rot` | 0.358 ms (749.1 GB/s) | 0.337 ms (796.8 GB/s) | 0.94x | 0.716 ms (750.3 GB/s) | 0.663 ms (809.2 GB/s) | 0.93x |
| `dot` | 0.181 ms (743.0 GB/s) | 0.169 ms (794.4 GB/s) | 0.94x | 0.369 ms (727.8 GB/s) | 0.327 ms (821.7 GB/s) | 0.89x |
| `nrm2` | 0.125 ms (535.8 GB/s) | 0.102 ms (658.6 GB/s) | 0.81x | 0.607 ms (221.1 GB/s) | 0.334 ms (401.9 GB/s) | 0.55x |
| `asum` | 0.103 ms (653.1 GB/s) | 0.097 ms (695.1 GB/s) | 0.94x | 0.318 ms (421.5 GB/s) | 0.175 ms (766.3 GB/s) | 0.55x |
| `iamax` | 0.124 ms (542.1 GB/s) | 0.094 ms (715.5 GB/s) | 0.76x | 0.345 ms (388.8 GB/s) | 0.184 ms (731.0 GB/s) | 0.53x |

`dot`, `nrm2` and `asum` run a compensated fold whose order the launch geometry fixes, so a repeated run gives the same bits on one device; the compensation adds register and instruction work to every term. `iamax` folds a running (value, index) maximum and carries no compensation.

## Complex BLAS (ColumnMajor)

| Operation and size | Dtype | SushiBLAS median | SushiBLAS rate | cuBLAS median | cuBLAS rate | Ratio |
| --- | --- | --- | --- | --- | --- | --- |
| `hemm` 1024 | COMPLEX32 | 0.944 ms | 9.10 TFLOP/s | 0.638 ms | 13.47 TFLOP/s | 0.68x |
| `herk` 1024 | COMPLEX32 | 0.468 ms | 9.19 TFLOP/s | 0.348 ms | 12.35 TFLOP/s | 0.74x |
| `her2k` 1024 | COMPLEX32 | 0.964 ms | 8.91 TFLOP/s | 0.689 ms | 12.46 TFLOP/s | 0.71x |
| `hemm` 1024 | COMPLEX64 | 21.117 ms | 406.78 GFLOP/s | 19.734 ms | 435.28 GFLOP/s | 0.93x |
| `herk` 1024 | COMPLEX64 | 10.453 ms | 410.87 GFLOP/s | 10.306 ms | 416.74 GFLOP/s | 0.99x |
| `her2k` 1024 | COMPLEX64 | 20.024 ms | 428.99 GFLOP/s | 19.638 ms | 437.41 GFLOP/s | 0.98x |
| `gemv` 4096 | COMPLEX32 | 0.183 ms | 91.75 Gelem/s | 0.166 ms | 101.28 Gelem/s | 0.91x |
| `hemv` 4096 | COMPLEX32 | 0.149 ms | 112.60 Gelem/s | 0.113 ms | 149.06 Gelem/s | 0.76x |
| `her` 4096 | COMPLEX32 | 0.185 ms | 45.34 Gelem/s | 0.179 ms | 46.80 Gelem/s | 0.97x |
| `her2` 4096 | COMPLEX32 | 0.188 ms | 44.69 Gelem/s | 0.179 ms | 46.94 Gelem/s | 0.95x |
| `gemv` 4096 | COMPLEX64 | 0.865 ms | 19.39 Gelem/s | 0.334 ms | 50.17 Gelem/s | 0.39x |
| `hemv` 4096 | COMPLEX64 | 0.721 ms | 23.26 Gelem/s | 0.443 ms | 37.87 Gelem/s | 0.61x |
| `her` 4096 | COMPLEX64 | 0.403 ms | 20.83 Gelem/s | 0.344 ms | 24.42 Gelem/s | 0.85x |
| `her2` 4096 | COMPLEX64 | 1.082 ms | 7.75 Gelem/s | 0.560 ms | 14.98 Gelem/s | 0.52x |

## Kernel optimisation progression

The table below tracks the main RTX 3080 Ti throughput gains across the three kernel engineering waves recorded in [the GEMM and TRSM design](../design/PUBLIC_SEAM/GEMM_AND_TC.md) and [the domain kernels design](../design/PUBLIC_SEAM/DOMAIN_KERNELS.md).

| Workload | Baseline | After wave 1 and 2 | Current | Total gain |
| --- | --- | --- | --- | --- |
| `gemm` HALF 4096 ColumnMajor | 21.3 TFLOP/s (2048 peak) | 33.61 TFLOP/s | **73.62 TFLOP/s** | 3.46x |
| `gemm` HALF 4096 RowMajor | 18.8 TFLOP/s (2048 peak) | 39.79 TFLOP/s | **71.70 TFLOP/s** | 3.81x |
| `gemm` deep HALF K=184832 RowMajor | 22.31 ms (0.31 TFLOP/s) | 0.516 ms (13.23 TFLOP/s) | **0.270 ms (25.22 TFLOP/s)** | 82.6x |
| `gemm` FLOAT32 4096 RowMajor | 14.73 TFLOP/s | 20.40 TFLOP/s | **20.35 TFLOP/s** | 1.38x |
| `gemm` yolov4 15-shape FP32 sum | 24.44 ms | 5.80 ms | **5.791 ms** | 4.22x |
| `syrk` / `syr2k` FP32 4096 ColumnMajor | 15.11 / 15.15 TFLOP/s | 19.7 / 20.0 TFLOP/s | **21.91 / 22.88 TFLOP/s** | 1.45x / 1.51x |
| `symm` FP32 4096 RowMajor / ColumnMajor | 7.25 / 14.42 TFLOP/s | 14.0 / 5.13 TFLOP/s | **17.24 / 12.26 TFLOP/s** | 2.38x (RM) |
| `trsm` r=n FP32 4096 RowMajor / ColumnMajor | 44.87 / 27.36 ms | 26.22 / 26.13 ms | **16.56 / 17.47 ms** | 2.71x / 1.57x |
| `add_rows` FP32 8192 x 384 | 7.26 GB/s | 234.73 GB/s | **234.73 GB/s** | 32.3x |
| `fft` COMPLEX32 256 (64 rows) | 0.224 ms | 0.044 ms | **0.044 ms** | 5.09x |
| `fft` COMPLEX32 65536 (64 rows) | 3.07 ms | 1.338 ms | **1.338 ms** | 2.29x |
| `blend` 4x4 FP32 4M points | 238 GB/s | 646.99 GB/s | **646.99 GB/s** | 2.72x |
| `im2col` / `ups dx` FP32 128 | 418 / 86 GB/s | 603.66 / 580.33 GB/s | **603.66 / 580.33 GB/s** | 1.44x / 6.75x |

### Key engineering changes

- **Ampere Tensor Core pipeline (`modules/kernels/blas_seam_kernels/include/SushiBLAS/blas_seam_kernels/sycl/level3/gemm_joint_matrix.hpp`):** On SM 8.0 and newer, the kernel replaces generic SYCL matrix loads (which compiled to device function calls and 32-bit generic loads inside the inner K-loop) with a 128x128x32 CTA using 3-stage asynchronous copies into XOR-swizzled shared memory (36,864 B, zero bank conflicts, 2 blocks per SM), `ldmatrix` x4 fragment loads, `mma.sync` m16n8k16 FP16-to-FP32 instructions with ping-pong register fragments and a direct register epilogue. Portable SYCL `joint_matrix` stays active for other devices.
- **SIMT GEMM and symmetric tiles (`modules/kernels/blas_seam_kernels/include/SushiBLAS/blas_seam_kernels/sycl/level3/gemm_local_tiled.hpp`):** Multi-stage asynchronous global-to-shared copies, 4x8 warp tiling, 8-wide CTA L2 swizzling, register-budgeted fragment double-buffering (127 to 128 registers per thread, zero spills) and off-diagonal 128-bit vector loads for symmetric operands lift `syrk`, `syr2k`, `symm` and `FLOAT64` `gemm` above cuBLAS 12.6.
- **Depth slicing with FP32 partials (`modules/kernels/blas_seam_kernels/include/SushiBLAS/blas_seam_kernels/sycl/level3/gemm_depth_sliced.hpp`):** Scratch-budgeted slice selection fills all 80 SMs on skinny deep-K shapes and routes `HALF` through Tensor Cores into `float` partial buffers with a single final rounding pass.
- **Coalesced SMEM triangular solve (`modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/sycl/level3/substitution_lane_solve.hpp`):** Recursive divide-and-conquer `trsm` combines padded shared-memory caching of right-hand-side tiles (coalesced global load and store), adaptive 32-lane occupancy for `FLOAT32` and `FLOAT64`, strict-order 4-way unrolled inner substitution and `Dense` 64x64 leaf trailing updates.
- **Domain kernels:** Inverted-index deterministic gather for `add_rows`, local-memory radix-4 FFT stages and a two-pass transform for power-of-two lines longer than one group in `modules/kernels/signal_kernels`, channel-vectorised `im2col` and bilinear backward in `modules/kernels/spatial_kernels`, 128-bit Philox fills in `modules/kernels/random_kernels` and specialised 4-influence transforms in `modules/kernels/blend_kernels`.

## Full SushiBLAS domain benchmark suite

Representative largest-size results across all 18 non-BLAS benchmark programs on RTX 3080 Ti (Release, RowMajor, 2 warm-up, 10 timed):

| Benchmark program | Representative operations (largest tested size) | Median ms | Throughput |
| --- | --- | --- | --- |
| `elementwise` | `add` / `exp` / `relu` FP32 16M; `add` FP64 16M | 0.265 / 0.182 / 0.182; 0.517 | 759.7 / 738.3 / 735.4; 778.1 GB/s |
| `broadcast` | `mul trail` / `mul lead` / `affine` FP32 25M | 0.270 / 0.270 / 0.281 | 746.2 / 745.7 / 716.2 GB/s |
| `reductions` | `max` / `sum` FP32 16M; `sum` FP64 16M | 0.104 / 0.107; 0.203 | 646.5 / 626.0; 660.2 GB/s |
| `reductions_all` | `sum ax1` / `prod` FP32 16M; `nonfinite` FP64 16M | 0.096 / 0.101; 0.178 | 698.0 / 664.4; 755.9 GB/s |
| `nonlinear` | `elu` / `tanh` / `relu dx` FP32 16M; `leaky dx` FP64 16M | 0.182 / 0.182 / 0.263; 0.525 | 738.9 / 737.1 / 764.5; 767.2 GB/s |
| `logic` | `where` / `less` FP32 16M; `where` / `less` FP64 16M | 0.335 / 0.262; 0.654 / 0.511 | 800.8 / 769.5; 820.5 / 787.8 GB/s |
| `convert_sum` | `cvt f64>f16` / `f64>f32` / `f32>f64` 16M; `osum 2` FP64 | 0.220 / 0.268 / 0.274; 0.805 | 760.9 / 752.3 / 736.1; 499.9 GB/s |
| `spatial` | `to nhwc` / `im2col` / `ups dx` FP32 128; `ups dx` / `col2im` FP64 128 | 0.098 / 0.556 / 0.289; 0.431 / 0.906 | 685.5 / 603.7 / 580.3; 778.0 / 740.7 GB/s |
| `resample` | `ups nn dx x4` / `bilinear x4` FP32 64; `ups nn dx x4` FP64 64 | 0.227 / 0.238; 0.364 | 627.3 / 598.1; 784.1 GB/s |
| `convolution` | YOLOv4 FP32 `722x1024x4608` / `2888x256x2304` / `2888x512x2304` | 0.592 / 0.345 / 0.724 | 11.51 / 9.88 / 9.41 TFLOP/s |
| `blend` | `blend 4x4` / `blend 3x4` FP32 4M (64 transforms, 4 influences) | 0.415 / 0.465 | 647.0 / 504.7 GB/s |
| `random` | `bernoulli_at` / `uniform` / `normal` FP32 16M | 0.097 / 0.100 / 0.136 | 172.3 / 168.1 / 123.0 Gelem/s |
| `random_fills` | `constant` / `xavier_unif` / `he_normal` FP32 16M | 0.098 / 0.100 / 0.138 | 170.6 / 167.4 / 121.6 Gelem/s |
| `index_rows` | `take_rows` / `add_rows` / `put_along` FP32 8192x384; FP64 `put_along` | 0.048 / 0.107 / 0.503; 0.738 | 523.3 / 234.7 / 533.4; 727.2 GB/s |
| `signal` | `fft` 256 / 4096 / 65536 COMPLEX32 (64 rows); `conv1d` 65536 FP32 | 0.044 / 0.093 / 1.338; 0.284 | 14.9 / 169.5 / 250.8; 1861.4 GFLOP/s |
| `sparse` | `spmv_at` 1M FP32 / FP64; `spmm` 131K FP32; `spmv` 131K FP32 | 0.380 / 0.510; 0.084; 0.062 | 375.5 / 428.0; 300.3; 286.4 GB/s |
| `sparse_vector` | `gthr` / `roti` / `sctr` FP32 16M; `gthr` FP64 16M | 0.069 / 0.125 / 0.094; 0.073 | 181.6 / 168.3 / 133.2; 286.5 GB/s |
| `linalg` | `gmres` FP32 256 / 1024; `lu_factor` FP32 256 (batch 8) | 0.212 / 2.357; 13.055 | 308.6 / 444.8 Melem/s; 6.85 GFLOP/s |

## Integrated GPU: AMD Radeon Graphics (gfx1036) vs rocBLAS 10.1.0

Measured on 2026-12-15 on the AMD Ryzen 5 7600X integrated GPU (RDNA2 Raphael, gfx1036, 1 workgroup processor / 2 compute units, 128 stream processors at 2200 MHz, 4 MB L2, 64 KiB local memory per compute unit, 6.17 GiB unified system memory, wave32). SushiBLAS compiled the same Release build with AMD ROCm 10.1.0 device offload targeting gfx1036 and ran through the Unified Runtime HIP adapter (HIP 71626.38) with `Residency::Device` tensors. `device_ceilings` measures 262.76 GFLOP/s FP32 single-chain FMA (theoretical dual-issue peak 563.2 GFLOP/s), 264.97 GFLOP/s scalar FP16, 34.92 GFLOP/s FP64 (theoretical peak 35.2 GFLOP/s), 14.36 GB/s 256 MiB stream copy, and a 43.46 us launch floor. The rocBLAS 10.1.0 baseline uses 2 warm-up iterations and 10 timed iterations around full device synchronisation on the same GPU, with FP16 inputs and FP32 accumulation for `HALF` GEMM and non-zero rank-update scalars (`1e-7` / `1e-12`).

### Level 3 GEMM on gfx1036

| Routine | Dtype | Size | SushiBLAS CM (ms / GFLOP/s) | SushiBLAS RM (ms / GFLOP/s) | rocBLAS 10.1.0 (ms / GFLOP/s) | Ratio (best / rocBLAS) |
| --- | --- | --- | --- | --- | --- | --- |
| `gemm` | `FLOAT32` | 128 | 0.112 / 37.58 | 0.096 / 43.62 | 0.128 / 32.76 | **1.33x** |
| `gemm` | `FLOAT32` | 512 | 0.748 / 358.66 | 0.758 / 354.14 | 1.174 / 228.65 | **1.57x** |
| `gemm` | `FLOAT32` | 1024 | 5.261 / 408.21 | 5.260 / 408.26 | 4.272 / 502.71 | 0.81x |
| `gemm` | `FLOAT32` | 2048 | 54.232 / 316.78 | 73.537 / 233.62 | 88.496 / 194.13 | **1.63x** |
| `gemm` | `FLOAT64` | 128 | 0.212 / 19.78 | 0.205 / 20.46 | 0.203 / 20.65 | 0.99x |
| `gemm` | `FLOAT64` | 512 | 7.973 / 33.67 | 8.278 / 32.43 | 8.145 / 32.96 | **1.02x** |
| `gemm` | `FLOAT64` | 1024 | 64.275 / 33.41 | 68.425 / 31.38 | 68.077 / 31.54 | **1.06x** |
| `gemm` | `FLOAT64` | 2048 | 790.230 / 21.74 | 737.918 / 23.28 | 600.115 / 28.63 | 0.81x |
| `gemm` | `HALF` | 128 | 0.140 / 29.91 | 0.115 / 36.55 | 0.083 / 50.78 | 0.72x |
| `gemm` | `HALF` | 512 | 0.460 / 583.87 | 0.499 / 538.32 | 0.679 / 395.40 | **1.48x** |
| `gemm` | `HALF` | 1024 | 3.157 / 680.32 | 2.985 / 719.52 | 2.601 / 825.70 | 0.87x |
| `gemm` | `HALF` | 2048 | 23.499 / 731.10 | 27.701 / 620.20 | 21.658 / 793.25 | 0.92x |

The `HALF` rows from 512 up are from 2026-12-22; rocBLAS was not run again.

SushiBLAS reaches 408.3 GFLOP/s FP32 (72.5% of the 563.2 GFLOP/s theoretical FMA peak) and 33.7 GFLOP/s FP64 (95.6% of the 35.2 GFLOP/s FP64 peak) on two RDNA2 compute units. At 512 and 2048 `FLOAT32`, SushiBLAS beats rocBLAS 10.1.0 by 1.57x and 1.63x. For `HALF`, both libraries use the packed FP16 dot product of RDNA2: SushiBLAS reaches 731.1 GFLOP/s and rocBLAS 825.7 GFLOP/s.

### Symmetric, Hermitian and triangular Level 3 on gfx1036 (512 and 1024)

| Routine | Dtype | Size | SushiBLAS CM (ms / GFLOP/s) | SushiBLAS RM (ms / GFLOP/s) | rocBLAS 10.1.0 (ms / GFLOP/s) | Ratio (best / rocBLAS) |
| --- | --- | --- | --- | --- | --- | --- |
| `symm` | `FLOAT32` | 512 | 0.941 / 285.40 | 0.872 / 307.70 | 6.027 / 44.54 | **6.91x** |
| `symm` | `FLOAT32` | 1024 | 7.147 / 300.48 | 9.303 / 230.83 | 26.383 / 81.40 | **3.69x** |
| `syrk` | `FLOAT32` | 512 | 5.599 / 23.97 | 0.504 / 266.49 | 0.517 / 259.63 | **1.03x** (RM) |
| `syrk` | `FLOAT32` | 1024 | 2.978 / 360.59 | 2.951 / 363.84 | 3.902 / 275.20 | **1.32x** |
| `syr2k` | `FLOAT32` | 512 | 11.859 / 22.63 | 0.960 / 279.72 | 5.282 / 50.82 | **5.50x** (RM) |
| `syr2k` | `FLOAT32` | 1024 | 5.880 / 365.20 | 5.866 / 366.09 | 25.968 / 82.70 | **4.43x** |
| `trsm` r=8 | `FLOAT32` | 1024 | 2.305 / 3.64 | 2.123 / 3.95 | 0.634 / 13.24 | 0.30x |
| `trsm` r=n | `FLOAT32` | 1024 | 37.120 / 28.93 | 34.652 / 30.99 | 4.623 / 232.26 | 0.13x |
| `symm` | `FLOAT64` | 1024 | 68.110 / 31.53 | 78.246 / 27.45 | 87.597 / 24.52 | **1.29x** |
| `syrk` | `FLOAT64` | 1024 | 33.415 / 32.13 | 33.870 / 31.70 | 34.713 / 30.93 | **1.04x** |
| `syr2k` | `FLOAT64` | 1024 | 82.951 / 25.89 | 68.555 / 31.32 | 87.271 / 24.61 | **1.27x** |
| `trsm` r=n | `FLOAT64` | 1024 | 110.937 / 9.68 | 108.023 / 9.94 | 39.175 / 27.41 | 0.36x |
| `hemm` | `COMPLEX32` | 1024 | 26.600 / 322.93 | 29.827 / 287.99 | 77.091 / 111.43 | **2.90x** |
| `herk` | `COMPLEX32` | 1024 | 11.800 / 363.99 | 12.695 / 338.32 | 17.096 / 251.22 | **1.45x** |
| `her2k` | `COMPLEX32` | 1024 | 28.220 / 304.39 | 26.779 / 320.78 | 76.028 / 112.98 | **2.84x** |
| `hemm` | `COMPLEX64` | 1024 | 255.935 / 33.56 | 265.405 / 32.37 | 292.234 / 29.39 | **1.14x** |
| `herk` | `COMPLEX64` | 1024 | 133.295 / 32.22 | 132.786 / 32.34 | 157.771 / 27.22 | **1.19x** |
| `her2k` | `COMPLEX64` | 1024 | 281.188 / 30.55 | 268.090 / 32.04 | 316.911 / 27.11 | **1.18x** |

The `FLOAT32` `syrk` and `syr2k` rows at 1024 are from 2026-12-22; rocBLAS was not run again.

### Level 1 (16,777,216 elements) and Level 2 (4096) on gfx1036

| Family | Routine | Dtype | SushiBLAS (ms / rate) | rocBLAS 10.1.0 (ms / rate) | Speedup vs rocBLAS |
| --- | --- | --- | --- | --- | --- |
| Level 1 | `axpy` | `FLOAT32` | 6.225 ms / 32.34 GB/s | 7.351 ms / 27.39 GB/s | **1.18x** |
| Level 1 | `copy` | `FLOAT32` | 4.150 ms / 32.34 GB/s | 5.981 ms / 22.44 GB/s | **1.44x** |
| Level 1 | `scal` | `FLOAT32` | 4.250 ms / 31.58 GB/s | 6.169 ms / 21.76 GB/s | **1.45x** |
| Level 1 | `swap` | `FLOAT32` | 9.281 ms / 28.92 GB/s | 9.237 ms / 29.06 GB/s | 1.00x |
| Level 1 | `dot` | `FLOAT32` | 5.608 ms / 23.93 GB/s | 11.259 ms / 11.92 GB/s | **2.01x** |
| Level 1 | `nrm2` | `FLOAT32` | 5.082 ms / 13.21 GB/s | 10.993 ms / 6.10 GB/s | **2.17x** |
| Level 1 | `asum` | `FLOAT32` | 4.634 ms / 14.48 GB/s | 12.679 ms / 5.29 GB/s | **2.74x** |
| Level 1 | `iamax` | `FLOAT32` | 6.053 ms / 11.09 GB/s | 31.075 ms / 2.16 GB/s | **5.13x** |
| Level 1 | `axpy` | `FLOAT64` | 12.375 ms / 32.54 GB/s | 14.598 ms / 27.58 GB/s | **1.18x** |
| Level 1 | `copy` | `FLOAT64` | 8.207 ms / 32.71 GB/s | 12.173 ms / 22.05 GB/s | **1.48x** |
| Level 1 | `scal` | `FLOAT64` | 8.137 ms / 32.99 GB/s | 12.696 ms / 21.14 GB/s | **1.56x** |
| Level 1 | `dot` | `FLOAT64` | 7.818 ms / 34.33 GB/s | 16.385 ms / 16.38 GB/s | **2.10x** |
| Level 1 | `nrm2` | `FLOAT64` | 16.995 ms / 7.90 GB/s | 12.375 ms / 10.85 GB/s | 0.73x |
| Level 1 | `asum` | `FLOAT64` | 5.875 ms / 22.85 GB/s | 12.195 ms / 11.01 GB/s | **2.08x** |
| Level 1 | `iamax` | `FLOAT64` | 6.211 ms / 21.61 GB/s | 30.790 ms / 4.36 GB/s | **4.96x** |
| Level 2 | `gemv` (RM) | `FLOAT32` | 3.928 ms / 4270.9 Melem/s | 4.260 ms / 3937.9 Melem/s | **1.08x** |
| Level 2 | `gemv T` (CM) | `FLOAT32` | 3.943 ms / 4254.9 Melem/s | 5.616 ms / 2987.3 Melem/s | **1.42x** |
| Level 2 | `symv` (RM) | `FLOAT32` | 7.360 ms / 2279.6 Melem/s | 3.114 ms / 5388.4 Melem/s | 0.42x |
| Level 2 | `trmv` (RM) | `FLOAT32` | 4.887 ms / 1717.0 Melem/s | 3.739 ms / 2244.2 Melem/s | 0.77x |
| Level 2 | `trsv` (CM) | `FLOAT32` | 11.197 ms / 749.4 Melem/s | 11.444 ms / 733.2 Melem/s | **1.02x** |
| Level 2 | `syr` (CM) | `FLOAT32` | 10.664 ms / 786.8 Melem/s | 21.365 ms / 392.7 Melem/s | **2.00x** |
| Level 2 | `syr2` (CM) | `FLOAT32` | 11.334 ms / 740.3 Melem/s | 11.639 ms / 720.9 Melem/s | **1.03x** |
| Level 2 | `syr` (CM) | `FLOAT64` | 11.726 ms / 715.6 Melem/s | 21.630 ms / 387.9 Melem/s | **1.84x** |
| Level 2 | `syr2` (CM) | `FLOAT64` | 14.001 ms / 599.3 Melem/s | 22.755 ms / 368.7 Melem/s | **1.63x** |

### Non-BLAS domain suite highlights on gfx1036

| Suite | Representative rows | Median (ms) | Throughput |
| --- | --- | --- | --- |
| `elementwise` | `add` / `exp` FP32 16M; `relu` FP64 16M | 6.163 / 4.146; 8.162 | 32.7 / 32.4; 32.9 GB/s |
| `broadcast` | `mul lead` / `mul trail` FP32 25.2M | 6.286 / 9.408 | 32.0 / 21.4 GB/s |
| `reductions` | `sum` / `max` FP32 16M; `sum` / `max` FP64 16M | 2.099 / 2.308; 4.133 / 4.266 | 32.0 / 29.1; 32.5 / 31.5 GB/s |
| `reductions_all` | `nonfinite` / `asum` / `mean` FP32 16M; `mean` FP64 16M | 2.060 / 2.100 / 2.103; 4.111 | 32.6 / 32.0 / 31.9; 32.7 GB/s |
| `nonlinear` | `silu` / `tanh` / `gelu_erf` FP32 16M; `elu` FP64 16M | 4.159 / 4.189 / 4.200; 8.145 | 32.3 / 32.0 / 32.0; 33.0 GB/s |
| `logic` | `not` / `greater` FP32 16M; `all` / `any` FP64 16M | 4.232 / 6.431; 4.006 / 4.045 | 31.7 / 31.3; 33.5 / 33.2 GB/s |
| `convert_sum` | `cvt f64>f32` / `f32>f64` 16M; `osum 2` FP64 16M | 7.990 / 8.099; 33.048 | 25.2 / 24.9; 12.2 GB/s |
| `spatial` | `slice` / `concat` / `im2col` FP32 128; `concat` FP64 128 | 2.604 / 2.671 / 24.092; 4.463 | 25.8 / 25.1 / 13.9; 30.1 GB/s |
| `resample` | `ups nn dx x4` / `bilin dx x4` FP32 64; `ups nn dx x4` FP64 64 | 8.340 / 13.288; 11.030 | 17.1 / 10.7; 25.9 GB/s |
| `convolution` | YOLOv4 FP32 `2888x512x2304` / `722x1024x4608` / `2888x256x2304` | 19.737 / 21.238 / 11.630 | 345.2 / 320.8 / 292.9 GFLOP/s |
| `blend` | `blend 4x4` / `blend 3x4` FP32 4M (64 transforms, 4 influences) | 15.057 / 15.829 | 17.8 / 14.8 GB/s |
| `random` | `bernoulli` / `uniform` / `normal` FP32 16M | 2.874 / 2.912 / 5.560 | 5.84 / 5.76 / 3.02 Gelem/s |
| `random_fills` | `constant` / `xavier_unif` / `he_normal` FP32 16M | 2.785 / 2.908 / 5.489 | 6.02 / 5.77 / 3.06 Gelem/s |
| `index_rows` | `take_rows` / `add_rows` FP32 8192x384; `take_rows` FP64 | 1.054 / 1.278; 2.077 | 23.9 / 19.7; 24.3 GB/s |
| `signal` | `fft` 4096 COMPLEX32 (64 rows); `conv1d` 4096 FP32 | 0.698; 0.761 | 22.5; 42.7 GFLOP/s |
| `sparse` | `spmm` / `spmv_at` 16K FP32; `spmv` 131K FP32 | 0.434 / 0.391; 3.192 | 7.25 / 5.70; 5.58 GB/s |
| `sparse_vector` | `gthr` / `sctr` FP32 16M; `gthr` FP64 16M | 2.385 / 4.276; 4.564 | 5.28 / 2.94; 4.60 GB/s |
| `linalg` | `gmres` FP32 1024; `lu_factor` FP32 256 (batch 8) | 5.905; 28.334 | 177.6 Melem/s; 3.16 GFLOP/s |

## After the kernel-gap work (RTX 3080 Ti, 2026-12-15)

The 2026-12-15 numbers were taken with the same `sb bench` programs and timing rules after the
kernel-gap changes, one run each, and set beside the 2026-12-14 rows above and the target of the
design phase that made the change. cuBLAS was not run again.

| Call | 2026-12-14 | 2026-12-15 | Phase target |
| --- | --- | --- | --- |
| `asum` FLOAT64 16M | 0.318 ms | 0.302 ms | at most 0.20 ms (Kernel throughput, phase 10) |
| `nrm2` FLOAT64 16M | 0.607 ms | 0.592 ms | at most 0.22 ms (Kernel throughput, phase 11) |
| `iamax` FLOAT64 16M | 0.345 ms | 0.244 ms | a stated gain (Kernel throughput, phase 3) |
| `sum ax0` FLOAT32 16M | 11.96 ms (5.61 GB/s) | 0.127 ms (528.4 GB/s) | above 400 GB/s (Kernel throughput, phase 9) |
| `max ax0` / `argmax ax0` FLOAT32 16M | 22.63 / 23.95 ms | 0.175 / 0.234 ms (383.8 / 286.8 GB/s) | above 400 GB/s (Kernel throughput, phase 9) |
| `her2` COMPLEX64 4096 | 1.082 ms | 0.523 ms | at most 0.45 ms (Public seam, phase 42) |
| `gemv` COMPLEX64 4096 | 0.865 ms | 0.502 ms | at most 0.40 ms (Public seam, phase 42) |
| `sbmv` FLOAT32 8192 | 0.030 ms | 0.016 ms | at most 0.022 ms (Public seam, phase 42) |
| `hemm` COMPLEX32 1024 | 0.944 ms | 0.896 ms | at most 0.75 ms (Public seam, phase 41) |
| `trsm` r=8 FLOAT32 4096 | 4.928 ms | 0.961 ms | none of its own (Public seam, phase 36) |
| `trsv` FLOAT32 4096 ColumnMajor / RowMajor | 4.994 ms / not recorded | 1.786 / 2.033 ms | at most 0.35 ms RowMajor (Public seam, phase 36) |
| `trsv` FLOAT64 4096 | 12.029 ms | 1.904 ms | none of its own (Public seam, phase 36) |
| `tbsv` FLOAT32 8192 | 3.707 ms | 0.903 ms | at most 0.5 ms (Public seam, phase 37) |
| `trsm` r=n FLOAT32 4096 ColumnMajor / RowMajor | 17.472 / 16.557 ms | 10.130 / 12.300 ms | at most 9.0 ms in both (Public seam, phase 38) |
| YOLOv4 15-shape FLOAT32 sum | 5.791 ms | 6.489 ms | at most 4.8 ms (Public seam, phase 39) |
| FLOAT32 2048 square, tiled `Large` | 1.07 ms | 1.378 ms | none: a regression |
| gemm deep HALF 512x2304x2888 | 0.797 ms | 0.210 ms | at most 0.30 ms (Public seam, phase 40) |
| gemm HALF 1024 RowMajor | 0.111 ms | 0.104 ms | at most 0.075 ms (Public seam, phase 40) |
| YOLOv4 dX 4608x722x1024 FLOAT32 | 0.714 ms | 0.565 ms | at most 0.55 ms (Public seam, phase 41) |
| `spmv` FLOAT32 131K | 286.4 GB/s | 355.8 GB/s | above 400 GB/s (Public seam, phase 34) |
| `lu_factor` FLOAT32 256, batch 8 | 13.055 ms | 0.884 ms | at most 0.5 ms (Public seam, phase 43) |
| `gmres` FLOAT32 1024 | 2.357 ms | 0.779 ms | at most 0.5 ms (Public seam, phase 43) |
| `conv1d` FLOAT32 65536 | 0.284 ms | 0.147 ms | at most 0.06 ms (Public seam, phase 44) |
| `normal` FLOAT32 16M | 0.136 ms | 0.123 ms | at most 0.105 ms (Public seam, phase 44) |

The FLOAT64 Level 1 reductions keep their fixed-order compensated fold, and on this GeForce card
its FP64 instructions, not the reads, set the time: `asum` and `nrm2` FLOAT32 16M take 0.098 and
0.102 ms. A SushiProfiler record of `dot` FLOAT32 65536 puts 21.2 µs of submit against 16.9 µs for
`copy`; the scratch lease, its return and its reclaim take 1.2 µs of the difference.

The FLOAT32 tiled `Large` kernel took 1.378 ms at 2048 on 2026-12-15, 29 % over 2026-12-14: a
staging width chosen at run time raised it from 128 to 129-131 registers, so a unit held one
256-item group. A width fixed at compile time for operands every load reads four floats of gives
1.080 ms. `benchmark_gemm_tiles --stream-k` times stream-K under depth slices on three YOLOv4
shapes (F 722x1024x4608: 0.426 against 0.479 ms; dW 256x2304x2888: 0.207 against 0.226 ms;
F 2888x256x2304: 0.232 against 0.268 ms) and under the tiled `Large` kernel at 1024 and 2048
square, and `plan_product` picks it for a product on that tile whose schedule shares work.

## Measured on 2026-12-16 (RTX 3080 Ti)

These rows were taken after the regression fixes with the same programs, one run unless a range
or a run count is given. The 2026-12-14 rows of this page were measured on tensors in shared
memory and the 2026-12-15 and 2026-12-16 rows on tensors in device memory (`Bench::create_tensor`),
so a row set against its 2026-12-14 value changes the allocation as well as the kernel.

| Call | 2026-12-15 | 2026-12-16 | Phase target |
| --- | --- | --- | --- |
| FLOAT32 2048 square, tiled `Large` / stream-K | 1.378 ms / not timed | 1.080 / 0.982 ms | none: a regression of 2026-12-15 |
| YOLOv4 15-shape FLOAT32 sum | 6.489 ms | 5.449 ms | at most 4.8 ms (Public seam, phase 39) |
| YOLOv4 dX 4608x722x1024 FLOAT32 | 0.565 ms | 0.592 ms | at most 0.55 ms (Public seam, phase 41) |
| gemm deep HALF 512x2304x2888 | 0.210 ms | 0.215 ms | at most 0.30 ms (Public seam, phase 40) |
| gemm HALF 1024 RowMajor | 0.104 ms | 0.104 to 0.133 ms, three runs | at most 0.075 ms (Public seam, phase 40) |
| gemm deep HALF 32x27x739328 RowMajor | not measured; 0.299 ms on 2026-12-14 | 0.291 ms | none of its own |
| `gemv` / `trmv` / `tpmv` FLOAT32 8192 ColumnMajor | not recorded; 0.336 / 0.261 / 0.347 ms on 2026-12-14 | 0.337 / 0.263 / 0.348 ms, median of five | none of its own |
| `gemv` / `trmv` / `tpmv` FLOAT64 8192 ColumnMajor | not recorded; 0.793 / 0.543 / 0.613 ms on 2026-12-14 | 0.642 / 0.541 / 0.617 ms, median of five | none of its own |
| `spr` / `spr2` FLOAT32 8192 | not recorded; 0.418 / 0.431 ms on 2026-12-14 | 0.427 / 0.444 ms, median of five | none of its own |
| `tbsv` FLOAT32 8192 ColumnMajor / RowMajor | 0.903 / 0.959 ms | 0.992 to 1.327 / 0.911 to 0.925 ms, four runs | at most 0.5 ms (Public seam, phase 37) |
| `sptrsv` FLOAT32 1M | 2774 ms | 278.4 ms | at most 60 ms (Public seam, phase 37) |
| `spmv` FLOAT32 131K | 355.8 GB/s | 433.2 GB/s | above 400 GB/s (Public seam, phase 34) |
| `spmv_t` / `spmm_t` FLOAT32 1M | 299.8 ms / not measured | 18.87 ms (7.2 GB/s) / 15.44 ms | above 100 GB/s; below 50 ms (Public seam, phase 34) |
| `lu_factor` FLOAT32 256, batch 8 | 0.884 ms | 0.777 ms | at most 0.5 ms (Public seam, phase 43) |
| `gmres` FLOAT32 1024 | 0.779 ms | 0.203 ms | at most 0.5 ms (Public seam, phase 43) |
| `fft` 65536 (64 rows), with an `FftPlan` | 1.348 ms, no plan | 1.229 ms; 0.505 ms with the plan | at most 0.35 ms (Public seam, phase 44) |
| `conv1d` FLOAT32 65536 | 0.147 ms | 0.112 ms | at most 0.06 ms (Public seam, phase 44) |
| `normal` FLOAT32 16M | 0.123 ms | 0.121 ms | at most 0.105 ms (Public seam, phase 44) |

## Measured on 2026-12-22 (RTX 3080 Ti)

`benchmark_gemm` ran nine times on the build before the GEMM policies and nine times on each of two
builds with them, in the order the columns show. Each value is the median of nine run medians. The
card's clock moved between 1665 and 1950 MHz from run to run, so two columns differ by up to 15 %
with no change of code; the last build also runs `HALF` products of few blocks on the 64x64 block.

| Call | Before | With the policies | With the 64x64 block | Phase target |
| --- | --- | --- | --- | --- |
| gemm HALF 1024 ColumnMajor / RowMajor | 0.142 / 0.120 ms | 0.109 / 0.099 ms | 0.118 / 0.106 ms | above 35 TFLOP/s, 0.061 ms (Public seam, phase 33) |
| gemm HALF 2048 ColumnMajor / RowMajor | 0.354 / 0.361 ms | 0.296 / 0.308 ms | 0.328 / 0.341 ms | none of its own |
| gemm deep HALF K = 184832 ColumnMajor / RowMajor | 0.363 / 0.312 ms | 0.334 / 0.241 ms | 0.349 / 0.279 ms | above 28 TFLOP/s, 0.244 ms (Public seam, phase 33) |
| YOLOv4 15-shape FLOAT32 sum | 5.701 ms | 4.683 ms | 5.222 ms | below 5.0 ms (Public seam, phase 33) |

Over the 83 rows of the program, the last build takes 0.59 to 1.01 of the time before the change.

## Measured on 2026-12-23 (RTX 3080 Ti)

Each value is the median of three run medians on one build. The triangular solves come from a later build of the same
day and have a table of their own below.

| Call | 2026-12-22, last column | 2026-12-23 |
| --- | --- | --- |
| gemm HALF 1024 ColumnMajor / RowMajor | 0.118 / 0.106 ms | 0.121 / 0.110 ms |
| gemm HALF 2048 ColumnMajor / RowMajor | 0.328 / 0.341 ms | 0.329 / 0.341 ms |
| gemm deep HALF K = 184832 ColumnMajor / RowMajor | 0.349 / 0.279 ms | 0.350 / 0.281 ms |
| YOLOv4 15-shape FLOAT32 sum | 5.222 ms | 5.242 ms |

| Call | Median, ColumnMajor / RowMajor |
| --- | --- |
| `symm` FLOAT32 1024 / 4096 | 0.214 / 0.173 ms; 8.298 / 7.885 ms |
| `syrk` FLOAT32 1024 / 4096 | 0.148 / 0.163 ms; 2.995 / 4.098 ms |
| `syr2k` FLOAT32 1024 / 4096 | 0.282 / 0.345 ms; 6.312 / 8.115 ms |
| `symm` / `syrk` / `syr2k` FLOAT64 4096 | 229.6 / 230.4; 118.9 / 119.4; 237.6 / 237.7 ms |

The solves ran beside a browser and an editor that used 6 to 85 % of the card, with the core at 1665 MHz in the short
runs. A cell gives the lowest and the middle of the run medians, over the runs in brackets.

| Call | Build of 2026-12-22, lowest / middle | 2026-12-23, lowest / middle |
| --- | --- | --- |
| `trsv` FLOAT32 8192, Upper, Unit, RowMajor | 3.811 / 5.884 ms (3) | 0.880 / 0.895 ms (5) |
| `trsv` FLOAT64 8192, Upper, Unit, RowMajor | 5.074 / 5.688 ms (3) | 2.020 / 2.044 ms (5) |
| `tpsv` FLOAT32 8192, Upper, Unit, ColumnMajor | 3.893 / 4.311 ms (9) | 1.022 / 1.051 ms (6) |
| `tpsv` FLOAT64 8192, Upper, Unit, ColumnMajor | 4.584 / 4.983 ms (9) | 2.139 / 2.212 ms (6) |
| `tbsv` FLOAT32 8192, 512 off-diagonals, ColumnMajor | 44.37 / 46.01 ms (9) | 0.868 / 0.889 ms (6) |
| `tbsv` FLOAT32 8192, 2048 off-diagonals, ColumnMajor | 157.7 / 158.3 ms (9) | 0.878 / 0.898 ms (6) |
| `tbsv` FLOAT64 8192, 512 off-diagonals, ColumnMajor | 49.48 / 51.56 ms (9) | 2.114 / 2.568 ms (6) |
| `tbsv` FLOAT64 8192, 2048 off-diagonals, ColumnMajor | 174.1 / 174.7 ms (9) | 2.158 / 2.162 ms (6) |
| `trsv` FLOAT32 4096, Lower, NonUnit, ColumnMajor | 1.783 / 1.851 ms (9) | 0.447 / 0.466 ms (3) |
| `trsv` FLOAT32 4096, Lower, NonUnit, RowMajor | 1.964 / 2.216 ms (3) | 0.456 / 0.511 ms (3) |
| `trsm` r=8 FLOAT32 4096, ColumnMajor | 0.883 / 0.944 ms (9) | 0.455 / 0.861 ms (4) |
| `trsm` r=8 FLOAT32 4096, RowMajor | 1.124 / 1.331 ms (3) | 0.460 / 0.517 ms (4) |
| `trsm` r=8 FLOAT64 4096, ColumnMajor | 4.154 / 4.185 ms (9) | 1.423 / 2.754 ms (4) |
| `trsm` r=8 FLOAT64 4096, RowMajor | 9.060 / 10.37 ms (3) | 1.454 / 1.663 ms (4) |
| `trsm` r=n FLOAT32 4096, ColumnMajor | 7.985 / 9.035 ms (9) | 7.236 / 13.51 ms (4) |
| `trsm` r=n FLOAT32 4096, RowMajor | 16.07 / 17.76 ms (3) | 6.811 / 9.417 ms (4) |
| `sptrsv` FLOAT32 1M | 276.3 / 276.3 ms (3) | 178.1 / 308.6 ms (4) |
| `sptrsv_t` FLOAT32 1M | 3141 / 3141 ms (3) | 351.3 / 398.5 ms (4) |

A build of the same evening plans a `gemm` call for the strides of its operands
([the rule](../design/PUBLIC_SEAM/GEMM_DECOMPOSITION.md)). `benchmark_gemm` ran 17 times on it, each 3 to 6 s with the
core at a mean of 1675 MHz. HALF 2048 took 7 % (ColumnMajor) and 9 % (RowMajor) longer at the middle than in the
column before, whose clock and whose kernel choice were not recorded.

| Call | Build before | Lowest / middle of 17 runs |
| --- | --- | --- |
| gemm HALF 1024 ColumnMajor / RowMajor | 0.121 / 0.110 ms | 0.062 / 0.073; 0.065 / 0.072 ms |
| gemm HALF 2048 ColumnMajor / RowMajor | 0.329 / 0.341 ms | 0.329 / 0.352; 0.346 / 0.372 ms |
| gemm deep HALF K = 184832 ColumnMajor / RowMajor | 0.350 / 0.281 ms | 0.355 / 0.385; 0.208 / 0.227 ms |
| gemm deep HALF 512x2304x2888 ColumnMajor / RowMajor | not recorded | 0.192 / 0.225; 0.152 / 0.177 ms |
| YOLOv4 15-shape FLOAT32 sum | 5.242 ms | 5.416 / 5.603 ms |

The sum is no lower than before, though its calls now run stream-K where the plan asks for it. `SB_GEMM_TILE=Large`
turns stream-K off, so the same build was timed with and without it, five runs each in turn, RowMajor:

| FLOAT32 product | With stream-K, lowest / middle | Without |
| --- | --- | --- |
| Square 1024 | 0.158 / 0.174 ms | 0.191 / 0.194 ms |
| Square 2048 | 0.975 / 1.038 ms | 1.079 / 1.104 ms |
| dW 256x2304x2888 | 0.191 / 0.198 ms | 0.233 / 0.272 ms |
| F 722x1024x4608 | 0.497 / 0.522 ms | 0.548 / 0.562 ms |
| F 2888x512x2304 | 0.516 / 0.542 ms | 0.679 / 0.690 ms |
| F 2888x256x2304 | 0.266 / 0.277 ms | 0.307 / 0.315 ms |

The four YOLOv4 shapes take 0.30 ms less together. `hemm` COMPLEX32 1024 took 0.933 to 1.139 ms in three runs of
`blas_complex`, both layouts, and `trsv` and `tpsv` at 8192 stayed within 2 % of the table above.

`trsm` at 4096 ran nine times on this build, and its solve code is the same as in the table above. The lowest runs
of the rows both tables hold are 12 to 18 % slower, `r=8` RowMajor FLOAT32 1 %. SushiRuntime is not the cause: `r=n`
FLOAT32 ColumnMajor takes 7.91 to 8.23 ms on three of its builds, the oldest of 2026-12-22. The cause is not measured.

| `trsm` 4096, lowest / middle of nine runs | ColumnMajor | RowMajor |
| --- | --- | --- |
| r=8 FLOAT32 | 0.536 / 0.557 ms | 0.464 / 0.556 ms |
| r=8 FLOAT64 | 1.657 / 1.703 ms | 1.663 / 1.695 ms |
| r=n FLOAT32 | 8.235 / 9.900 ms | 7.657 / 8.489 ms |
| r=n FLOAT64 | 134.8 / 152.6 ms | 134.7 / 145.8 ms |

| Sparse call, FLOAT32 | 131K rows | 1M rows |
| --- | --- | --- |
| `spmv` | 0.042 ms, 424 GB/s | 0.215 ms, 664 GB/s |
| `spmv_at` | 0.041 ms, 438 GB/s | 0.216 ms, 660 GB/s |
| `spmm` | 0.080 ms, 313 GB/s | 0.918 ms, 219 GB/s |
| `spmv_t` | 1.499 ms, 11.9 GB/s | 15.01 ms, 9.5 GB/s |
| `spmm_t` | 1.492 ms, 16.9 GB/s | 15.12 ms, 13.3 GB/s |

`benchmark_gemm_tiles -- --variants` ran the FLOAT32 tile shapes on the YOLOv4 products, RowMajor, one tiled launch a
product. `Dense` leads the deep products and `Large` the wide ones; `DenseWide` leads one of fifteen, by 2 %.

| Product | `Large` | `Dense` | `DenseTall` | `DenseWide` |
| --- | --- | --- | --- | --- |
| dW 256x1152x11552 | 1.256 ms | 0.543 ms | 0.996 ms | 0.978 ms |
| dW 256x2304x2888 | 0.286 ms | 0.235 ms | 0.232 ms | 0.231 ms |
| dW 512x2304x2888 | 0.305 ms | 0.450 ms | 0.350 ms | 0.372 ms |
| F 722x1024x4608 | 0.669 ms | 0.590 ms | 0.649 ms | 0.641 ms |
| dX 4608x722x1024 | 0.427 ms | 0.534 ms | 0.493 ms | 0.487 ms |

On square products, one run of the program without an option, `DenseTall` took 0.155 ms at 1024 and 0.962 ms at 2048
against 0.158 and 0.969 ms for `Large`, and 8.560 against 7.790 ms at 4096. The program picks `Dense` for the small
class and `Large` for the large one.

## Hardware reports of 2026-12-26 and 2026-12-27

`sb report collect` ran the 27 benchmark programs on three devices of one machine: the Radeon Graphics (gfx1036) on
2026-12-26, the RTX 3080 Ti at its default power limit of 350 W and the Ryzen 5 7600X as a CPU device on 2026-12-27.
Each ceiling is the one its report measured before the programs.

| Ceiling | RTX 3080 Ti | Radeon gfx1036 | Ryzen 5 7600X |
| --- | --- | --- | --- |
| FLOAT32 multiply-adds | 34.2 TFLOP/s | 556 GFLOP/s | 888 GFLOP/s |
| FLOAT64 multiply-adds | 448 GFLOP/s | 35 GFLOP/s | 426 GFLOP/s |
| HALF multiply-adds | 38.9 TFLOP/s | 1.10 TFLOP/s | 147 GFLOP/s |
| HALF on the matrix units | 67.1 TFLOP/s | none | none |
| Copy of 512 MiB | 782 GB/s | 29.5 GB/s | 34.5 GB/s |
| Launch of an empty kernel | 10.2 µs | 33.7 µs | 7.1 µs |

The FLOAT64 ceiling of the RTX is too low: `gemm` FLOAT64 4096 reached 546 GFLOP/s in the same report. The cause was not
measured. A share of a FLOAT64 kernel that computes more than it moves therefore reads up to 22 % too high there.

A share is the shortest time the ceilings allow, for the operations and the bytes of the call, over the device time it
took. The table holds kernels that stay under 15 % on all three devices, with the share and the device time.

| Kernel, size | RTX 3080 Ti | Radeon gfx1036 | Ryzen 5 7600X |
| --- | --- | --- | --- |
| `shuffle` FP32 1M | under 0.01 %, 517 ms | 0.02 %, 516 ms | 0.09 %, 11.3 ms |
| `lu_solve` FP32 1024 | 0.02 %, 165 ms | 0.43 %, 192 ms | 1.21 %, 25.0 ms |
| `sptrsv_t` FP32 131072 | 0.04 %, 45.1 ms | 0.37 %, 117 ms | 2.50 %, 2.47 ms |
| `spsymv` FP32 131072 | 0.06 %, 29.5 ms | 0.32 %, 137 ms | 8.95 %, 0.689 ms |
| `sptrsv` FP32 131072 | 0.08 %, 22.7 ms | 1.15 %, 38.0 ms | 3.92 %, 1.58 ms |
| `orthogonal` FP32 1024 | 0.20 %, 47.7 ms | 1.83 %, 318 ms | 1.03 %, 352 ms |
| `fft` C32 65535, not a power of two | 0.58 %, 10.7 ms | 0.36 %, 757 ms | 0.96 %, 181 ms |
| `spmv_t` FP32 1M | 1.04 %, 15.9 ms | 1.60 %, 220 ms | 4.01 %, 61.3 ms |
| `spmm_t` FP32 131072 | 1.51 %, 1.59 ms | 1.62 %, 37.9 ms | 0.79 %, 11.0 ms |
| `tbsv` FP32 8192, 512 off-diagonals, RowMajor | 1.92 %, 0.822 ms | 2.46 %, 16.4 ms | 0.91 %, 6.24 ms |
| `wdot dx` FP32 128 | 10.2 %, 0.700 ms | 1.96 %, 81.8 ms | 0.99 %, 34.9 ms |
| `fft` C32 65536 | 13.2 %, 0.475 ms | 4.90 %, 32.8 ms | 1.00 %, 37.7 ms |
| `pavg dx` FP32 128 | 13.8 %, 0.284 ms | 4.20 %, 23.9 ms | 0.95 %, 14.9 ms |

`shuffle`, `lu_solve`, `sptrsv`, `sptrsv_t` and `spsymv` take less time on the processor than on either GPU. On the RTX,
`spmm_t_w1` FP32 8192 spends 17.4 of its 21.7 ms off the device, `fft` C64 65535 10.5 of 29.5 ms and `spmv_t` FP32 1M
5.5 of 21.5 ms.

No other build or test ran beside the reports of the RTX and the processor; document checks ran on the host for up to
three minutes of the RTX's. A row is marked when the device ran below full speed: 8 of the RTX's 1,602 rows and 40 of the
processor's 1,498. Of the rows above only `orthogonal` on the RTX is marked. On the Radeon `triangular` reached its time
limit in `trsm` FP32 4096, so its later rows are missing.

## Known gaps and next targets

Each row is a gap against the vendor library or against the bytes the call moves, with the cause
that was measured or read in the source on 2026-12-15 or 2026-12-16 and the design phase that answers it. RTX
3080 Ti unless the row names gfx1036. A SushiProfiler record (`SB_BENCH_PROFILE`) splits a call
into host time, mostly SushiRuntime's submit, and device time.

| Gap | Measured | Reference | Where the time goes | Design |
| --- | --- | --- | --- | --- |
| Host time per call | `copy` FP32 65536: 24.5 µs wall, 6.1 µs on the device; `dot`: 47.7 µs wall, 22.5 µs on the device | 9.17 µs empty-kernel floor | 15 to 18 µs of submit for a call with no scratch, 31 to 50 µs for one that leases scratch (reductions, depth-sliced GEMM). At 16M, `copy` runs at 780 to 797 GB/s on the device; its 0.94x against cuBLAS is the submit | [Layered execution](../design/LAYERED_EXECUTION/CALL_COST.md), phase 27 |
| `trsv`, `tpsv` | On 2026-12-23, `trsv` FP32 4096: 0.447 ms ColumnMajor, 0.456 ms RowMajor; `trsv` FP32 8192: 0.880 ms | cuBLAS 0.274 ms at 4096 | One chained sweep launch over blocks of 128 rows, about 14 µs a block at 1665 MHz, which the solve of the diagonal block and its hand-over fill | [Public seam](../design/PUBLIC_SEAM/SOLVE_SWEEPS.md), phases 50 and 53 |
| `sptrsv`, `sptrsv_t` | On 2026-12-23, FP32 1M: 178 to 349 ms and 351 to 580 ms | none recorded | A window sweep, its transpose over a column view; the runs shared the card with a browser, so the spread is not the kernel's alone | Public seam, phase 51 |
| `trsm` | On 2026-12-23, r=n FP32 4096: 7.236 ms ColumnMajor, 6.811 ms RowMajor; gfx1036 r=n FP32 1024: 34.65 ms, not measured since | cuBLAS 6.682 ms; rocBLAS 4.623 ms | The products of the recursion on the FLOAT32 tile | Public seam, phases 38 and 49 |
| GEMM wave fill | On 2026-12-23, YOLOv4 15-shape FP32 sum: 5.416 to 6.405 ms, 17 runs at 1675 MHz; FP32 1024: 0.172 ms; FP32 2048: 1.008 ms | cuBLAS 4.322, 0.127 and 0.781 ms | A call runs stream-K where `plan_product` picks it. dW 64x288x184832, two F shapes and dX 4608x722x1024 take 0.51 to 0.55 ms each and lead the sum | [Public seam](../design/PUBLIC_SEAM/GEMM_DECOMPOSITION.md), phases 39 and 41 |
| HALF GEMM | On 2026-12-23, HALF 1024: 0.073 ms ColumnMajor, 0.072 ms RowMajor; deep HALF 32x27x739328 RowMajor: 0.324 ms; deep HALF 64x288x184832 ColumnMajor: 0.385 ms | cuBLAS 0.054 and 0.147 ms | The 1024 square takes 0.060 ms on the device, so the rest is the call. A lead dimension that is not a multiple of 8 halves keeps the SIMT tile: a Tensor Core tile that read such operands in 4- and 2-byte loads lost on RowMajor 2047 square and 32x27x739328 | Public seam, phase 33 |
| Deep FP32 GEMM without scratch | On 2026-12-23, dW 128x1152x11552: 0.482 to 0.545 ms; dW 64x288x184832: 4.302 ms | `Dense` 0.486 ms; 0.622 ms in depth slices | A call without scratch cannot hold the partial sums of slices, so it keeps the depth split on the four products of K = 184832 and above; an engine call leases scratch and slices them | Public seam, phase 55 |
| Ragged FP32 and COMPLEX32 GEMM | YOLOv4 dX 4608x722x1024: 0.592 ms; `hemm` C32 1024: 0.933 to 1.139 ms (2026-12-23) | cuBLAS `hemm` 0.638 ms | dX takes the fast tile with 8-byte staging | Public seam, phase 41 |
| FP32 GEMM main loop | 20.35 TFLOP/s at 4096 | cuBLAS 24.43 TFLOP/s | Not measured: stall reasons and bank conflicts need Nsight Compute | [GPU validation](../design/GPU_VALIDATION/README.md), phase 3 |
| Level 1 FP64 reductions | `asum` / `iamax` / `nrm2` FP64 16M: 0.302 / 0.244 / 0.592 ms | cuBLAS 0.175 / 0.184 / 0.334 ms | The compensated fold's FP64 instructions: FLOAT32 `asum` and `nrm2` at 16M take 0.098 and 0.102 ms on the same reader | [Kernel throughput](../design/KERNEL_THROUGHPUT/LEVEL1_REDUCTIONS.md), phases 10 and 11 |
| Level 2 complex and packed | `her2` / `gemv` C64 4096: 0.523 / 0.502 ms; packed `spmv` FP32 8192: 0.722 ms | cuBLAS 0.560 / 0.334 / 0.569 ms | `gemv` C64 runs at 33.4 Gelem/s against cuBLAS's 50.2, cause not measured; packed `spmv` takes 0.35 ms over `symv` on the same tile kernel, cause not measured (B-218) | [Public seam](../design/PUBLIC_SEAM/LEVEL2_ARITHMETIC.md), phase 42 |
| Axis reductions | `max ax0` / `min ax0` / `argmax ax0` FP32 16M: 383.8 / 173.6 / 286.8 GB/s (`sum ax0`: 528.4 GB/s); gfx1036 `sum ax1`: 83.77 ms, not measured since | 698 GB/s for `sum ax1` on the RTX | Not measured: the split launch reads at `sum`'s rate, so the comparison per element is the suspect; `min ax0` varied from 0.182 to 0.387 ms in one run | [Kernel throughput](../design/KERNEL_THROUGHPUT/REDUCTION_TAIL_AND_AXIS.md), phase 9 |
| Sparse products | `spmv_t` / `spmm_t` FP32 1M: 18.87 / 15.44 ms; `spmv` 131K: 433.2 GB/s; `spmv_at` FP64 1M: 0.626 ms | `spmv_at` 454.8 GB/s at 1M | `spmv_t` and `spmm_t` gather each column of a CSC view; `spmv` gives a lane four entries; `spmv_at` FP64 1M took 0.510 ms on 2026-12-14 on shared-memory tensors, and one item a row takes 0.92 ms on device memory, cause of the rest not measured | [Public seam](../design/PUBLIC_SEAM/DOMAIN_KERNELS.md), phase 34 |
| LU and GMRES | `lu_factor` FP32 256, batch 8: 0.777 ms; `gmres` FP32 1024: 0.203 ms | 35 µs of LU arithmetic on 8 units | Blocked LU on one work-group a matrix; GMRES on several work-groups that meet at a grid barrier | [Public seam](../design/PUBLIC_SEAM/SOLVERS_AND_SIGNAL.md), phase 43 |
| FFT, `conv1d`, `normal` | `fft` 65536 (64 rows): 1.229 ms, 0.505 ms with an `FftPlan`; `conv1d` 65536: 0.112 ms; `normal` 16M: 0.121 ms | 0.16 ms for two passes; 0.041 ms; `uniform` 0.094 ms | A call without a plan cooks its tables; `conv1d` and `normal`, cause of the rest not measured | Public seam, phase 44 |
| `ordered_sum` FP64 | `osum 2` 16M: 0.805 ms (499.9 GB/s) | 816 GB/s | A scalar `Launch::indexed` path; no topic owns `modules/operations/elementwise` | Backlog |
| gfx1036 GEMM | On 2026-12-23, HALF 1024: 442 to 722 GFLOP/s ColumnMajor, 87 to 596 GFLOP/s RowMajor; HALF 2048: 454 to 704 and 273 to 531 GFLOP/s; deep HALF 32x27x739328: 59 to 61 ms ColumnMajor, 516 to 523 ms RowMajor | rocBLAS 825.7 and 793.3 GFLOP/s | The GPU shares its memory with the desktop, which was in use, so the squares spread up to sevenfold. The deep RowMajor row runs the same tiled kernel as the ColumnMajor one; cause of the ninefold gap not measured | Public seam, phase 35 |
| gfx1036, cause not measured | `symv` RowMajor FP32: 7.360 ms (0.42x); `trmv` RowMajor: 4.887 ms (0.77x); FP64 GEMM 2048: 21.74 GFLOP/s against 33.41 at 1024; `im2col` FP32 128: 13.9 GB/s | ColumnMajor runs and rocBLAS | Needs a counter profile on that GPU before a design | Backlog |
