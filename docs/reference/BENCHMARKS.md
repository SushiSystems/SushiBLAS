# Benchmarks

Measured GPU performance of SushiBLAS on two accelerators in one Windows 10 IoT LTSC workstation: an NVIDIA GeForce RTX 3080 Ti compared against NVIDIA cuBLAS 12.6, and the AMD Ryzen 5 7600X integrated AMD Radeon Graphics compared against AMD rocBLAS 10.1.0, alongside full-suite results for the non-BLAS operation families on both devices.

## Environment and methodology

All RTX 3080 Ti measurements on this page were taken on 2026-12-14, and all AMD Radeon Graphics integrated GPU measurements were taken on 2026-12-15, on the same machine under identical warm-up and timing rules.

| Parameter | Setting |
| --- | --- |
| Host OS | Windows 10 IoT LTSC |
| Device | NVIDIA GeForce RTX 3080 Ti (Ampere GA102, SM 8.6, 80 SMs, 6 MB L2, 100 KiB local memory per SM) |
| Hardware reference rates | 25.8 TFLOP/s FP32, 0.59 TFLOP/s FP64, 68.0 TFLOP/s FP16+FP32 Tensor Core at 1665 MHz (79.9 TFLOP/s at 1950 MHz boost), 816 GB/s DRAM copy |
| SushiBLAS build | Release (`sb build --type release --benchmarks`), Intel oneAPI SYCL targeting `nvidia_gpu_sm_86`, record mode `Auto` |
| Reference library | NVIDIA cuBLAS 12.6 (version 120600), default math (exact FP32 SIMT, no TF32), FP16 Tensor Ops with FP32 accumulation, compiled with `nvcc -O3 -arch=sm_86` |
| Timing harness | 2 warm-up iterations followed by 10 timed iterations around full device synchronisation; tables report median wall time and derived throughput |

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

SushiBLAS Level 1 reductions use a fixed-order compensated fold across 1024-element leaves so GPU and host runs remain bit-reproducible regardless of split boundaries, which adds register and instruction work on `FLOAT64` `nrm2`, `asum` and `iamax`.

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
- **Domain kernels:** Inverted-index deterministic gather for `add_rows`, radix-4 Stockham and Bailey 4-step 2-D FFT in `modules/kernels/signal_kernels`, channel-vectorised `im2col` and bilinear backward in `modules/kernels/spatial_kernels`, 128-bit Philox fills in `modules/kernels/random_kernels` and specialised 4-influence transforms in `modules/kernels/blend_kernels`.

## Full SushiBLAS domain benchmark suite

Representative largest-size results across all 17 non-BLAS benchmark programs on RTX 3080 Ti (Release, RowMajor, 2 warm-up, 10 timed):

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
| `gemm` | `HALF` | 512 | 0.876 / 306.61 | 0.909 / 295.41 | 0.679 / 395.40 | 0.78x |
| `gemm` | `HALF` | 1024 | 5.771 / 372.11 | 6.024 / 356.47 | 2.601 / 825.70 | 0.45x |
| `gemm` | `HALF` | 2048 | 46.702 / 367.86 | 72.790 / 236.02 | 21.658 / 793.25 | 0.46x |

SushiBLAS reaches 408.3 GFLOP/s FP32 (72.5% of the 563.2 GFLOP/s theoretical FMA peak) and 33.7 GFLOP/s FP64 (95.6% of the 35.2 GFLOP/s FP64 peak) on two RDNA2 compute units. At 512 and 2048 `FLOAT32`, SushiBLAS beats rocBLAS 10.1.0 by 1.57x and 1.63x. For `HALF`, rocBLAS uses RDNA2 packed dual-rate FP16 dot-product instructions to reach 825.7 GFLOP/s, whereas SushiBLAS executes its portable FP16-to-FP32 SIMT path at 372.1 GFLOP/s.

### Symmetric, Hermitian and triangular Level 3 on gfx1036 (512 and 1024)

| Routine | Dtype | Size | SushiBLAS CM (ms / GFLOP/s) | SushiBLAS RM (ms / GFLOP/s) | rocBLAS 10.1.0 (ms / GFLOP/s) | Ratio (best / rocBLAS) |
| --- | --- | --- | --- | --- | --- | --- |
| `symm` | `FLOAT32` | 512 | 0.941 / 285.40 | 0.872 / 307.70 | 6.027 / 44.54 | **6.91x** |
| `symm` | `FLOAT32` | 1024 | 7.147 / 300.48 | 9.303 / 230.83 | 26.383 / 81.40 | **3.69x** |
| `syrk` | `FLOAT32` | 512 | 5.599 / 23.97 | 0.504 / 266.49 | 0.517 / 259.63 | **1.03x** (RM) |
| `syrk` | `FLOAT32` | 1024 | 40.779 / 26.33 | 3.647 / 294.38 | 3.902 / 275.20 | **1.07x** (RM) |
| `syr2k` | `FLOAT32` | 512 | 11.859 / 22.63 | 0.960 / 279.72 | 5.282 / 50.82 | **5.50x** (RM) |
| `syr2k` | `FLOAT32` | 1024 | 80.205 / 26.78 | 6.600 / 325.39 | 25.968 / 82.70 | **3.93x** (RM) |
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

## Known gaps and next targets

- **Triangular solves (`trsv` and `trsm` FP32):** `trsv` 4096 runs at 4.99 ms vs cuBLAS's 0.27 ms on RTX 3080 Ti, and `trsm` r=n FP32 4096 runs at 16.56 to 17.47 ms vs cuBLAS's 6.68 ms (34.65 ms vs rocBLAS's 4.62 ms at 1024 on gfx1036). Both wait on explicit batched diagonal-block inversion and fused single-launch dependency-tracked panel sweeps.
- **FP32 SIMT GEMM at 2048 and 4096:** SushiBLAS reaches 20.35 TFLOP/s on RTX 3080 Ti (83% of cuBLAS's 24.4 TFLOP/s) because register pressure near the 128-register Ampere boundary limits full register double-buffering to `Dense` and `Large TN`, while cuBLAS uses hand-scheduled SASS FFMA interleaving and rectangular 128x64 / 64x128 tile variants.
- **Small-M / small-N Tensor Core GEMM:** At 1024 `HALF` and skinny `deep HALF` shapes on RTX 3080 Ti, SushiBLAS's single 128x128x32 Ampere CTA leaves wave tails on 80 SMs; adding a 64x64x32 Ampere CTA variant closes that gap.
- **AMD RDNA2 iGPU (gfx1036) gaps:** `HALF` GEMM runs at 372.1 GFLOP/s vs rocBLAS's 825.7 GFLOP/s because RDNA2 doubles FP16 throughput only through packed dual-rate FP16 dot-product instructions rather than scalar `half` promotion. Column-major `syrk` / `syr2k` `FLOAT32` (26.3 / 26.8 GFLOP/s vs 294.4 / 325.4 GFLOP/s in `RowMajor`) and `RowMajor` deep `A^T * B` GEMM (20.5 GFLOP/s vs 223.1 GFLOP/s in `ColumnMajor`) stall on uncoalesced strided reads across the iGPU's 16 KiB L1 cache and 33 GB/s unified memory.
- **Axis-0 reductions and sparse transpose/triangular solves:** Strided `ax0` reductions (`sum ax0` at 5.6 GB/s on RTX 3080 Ti, 1.77 GB/s on gfx1036), `spmv_t`, `spmm_t` and `sptrsv` on large CSR graphs remain memory-scatter or level-synchronisation bound.
