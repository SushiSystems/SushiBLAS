# Benchmarks

Measured GPU performance of SushiBLAS on two accelerators in one Windows 10 IoT LTSC workstation: an NVIDIA GeForce RTX 3080 Ti compared against NVIDIA cuBLAS 12.6, and the integrated AMD Radeon Graphics of the Ryzen 5 7600X, alongside full-suite results for the non-BLAS operation families on both devices.

## Environment and methodology

The comparison with cuBLAS was measured on 2026-12-28, in one session. The other sections name the date of their own
numbers; the Radeon section is of 2026-12-15 unless it says otherwise.

| Parameter | Setting |
| --- | --- |
| Host | Windows 10 IoT Enterprise LTSC 2021, build 19044; AMD Ryzen 5 7600X |
| Device | NVIDIA GeForce RTX 3080 Ti (Ampere GA102, SM 8.6, 80 SMs, 6 MB L2), driver 621.47, power limit 350 W, WDDM |
| SushiBLAS | 0.7.0 on SushiRuntime 0.12.0, Release, the intel-llvm SYCL compiler targeting `nvidia_gpu_sm_86`, record mode `Auto` |
| Reference library | NVIDIA cuBLAS 12.6 (version 120600), called by [`applications/benchmarks/cublas`](../../applications/benchmarks/cublas/README.md) from the same build |
| Timing | Both sides use one harness: 2 warm-ups, then 3 to 10 timed iterations within 3 s, each ending with the device idle |

Each family ran in turn on SushiBLAS and on cuBLAS, three rounds. A cell is the median of the three runs' medians, and a
ratio is cuBLAS's time over SushiBLAS's, so above 1.00x SushiBLAS is faster. Between the three runs the median row moved
by 3.5% on SushiBLAS and 3.0% on cuBLAS, and one row in ten moved by 13% and 15% or more. The clocks were
not locked: the card runs at 1665 MHz under a short load, up to 1950 MHz under a long one, and lower where the power
limit holds it, as in `FLOAT64` products of order 4096. An editor and an idle browser were open.

The two sides differ in two ways. SushiBLAS records and plans the operation inside each iteration, and a cuBLAS call has
nothing to record. SushiBLAS's rank updates (`ger`, `syr`, `syr2`, `spr`, `spr2`, `her`, `her2`) scale by zero, which
keeps the matrix bounded and still runs the whole kernel; cuBLAS launches nothing for zero, so its rows scale by 1e-6.

Every run's output is in [`results/`](../../applications/benchmarks/cublas/results/), with the rows the tables leave out:
deep products in ColumnMajor, products with a stride, each YOLOv4 shape and the smaller complex orders. To measure again:

```bash
sb build --type release --benchmarks
sb bench gemm -- 1024 2048 4096      # SushiBLAS
sb bench cublas -- gemm 1024 2048 4096   # cuBLAS, the same rows
```

and in the same way `level1` at 16777216, `band_packed` at 8192, `triangular` at 4096 and `blas_complex` with no size.

## Summary against cuBLAS 12.6

| Family | Rows | SushiBLAS ahead | Within 3% | cuBLAS ahead | Median ratio | Least | Most |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GEMM, 1024 to 4096, deep, strided and YOLOv4 | 77 | 17 | 4 | 56 | 0.85x | 0.25x | 2.95x |
| Symmetric and triangular, order 4096 | 14 | 11 | 0 | 3 | 1.14x | 0.50x | 2.10x |
| Level 2, order 8192 | 34 | 21 | 6 | 7 | 1.10x | 0.60x | 5.16x |
| Level 1, 16,777,216 elements | 18 | 2 | 2 | 14 | 0.96x | 0.58x | 1.11x |
| Complex level 2 and 3 | 36 | 8 | 5 | 23 | 0.90x | 0.58x | 1.84x |

## Level 3 BLAS: GEMM

### Square GEMM

| Order and layout | Dtype | SushiBLAS median | SushiBLAS rate | cuBLAS median | cuBLAS rate | Ratio |
| --- | --- | --- | --- | --- | --- | --- |
| 1024 ColumnMajor | HALF | 0.060 ms | 35.73 TFLOP/s | 0.048 ms | 44.88 TFLOP/s | 0.80x |
| 1024 RowMajor | HALF | 0.065 ms | 33.14 TFLOP/s | 0.049 ms | 43.60 TFLOP/s | 0.75x |
| 2048 ColumnMajor | HALF | 0.316 ms | 54.29 TFLOP/s | 0.316 ms | 54.41 TFLOP/s | 1.00x |
| 2048 RowMajor | HALF | 0.330 ms | 52.04 TFLOP/s | 0.289 ms | 59.42 TFLOP/s | 0.88x |
| 4096 ColumnMajor | HALF | 2.113 ms | 65.04 TFLOP/s | 2.734 ms | 50.27 TFLOP/s | **1.29x** |
| 4096 RowMajor | HALF | 2.156 ms | 63.74 TFLOP/s | 2.037 ms | 67.48 TFLOP/s | 0.94x |
| 1024 ColumnMajor | FLOAT32 | 0.152 ms | 14.10 TFLOP/s | 0.124 ms | 17.36 TFLOP/s | 0.82x |
| 1024 RowMajor | FLOAT32 | 0.152 ms | 14.14 TFLOP/s | 0.150 ms | 14.35 TFLOP/s | 0.99x |
| 2048 ColumnMajor | FLOAT32 | 0.929 ms | 18.50 TFLOP/s | 0.748 ms | 22.98 TFLOP/s | 0.81x |
| 2048 RowMajor | FLOAT32 | 0.914 ms | 18.79 TFLOP/s | 0.919 ms | 18.70 TFLOP/s | **1.01x** |
| 4096 ColumnMajor | FLOAT32 | 7.110 ms | 19.33 TFLOP/s | 5.630 ms | 24.41 TFLOP/s | 0.79x |
| 4096 RowMajor | FLOAT32 | 7.074 ms | 19.43 TFLOP/s | 6.641 ms | 20.70 TFLOP/s | 0.94x |
| 1024 ColumnMajor | FLOAT64 | 5.271 ms | 407.4 GFLOP/s | 5.154 ms | 416.7 GFLOP/s | 0.98x |
| 1024 RowMajor | FLOAT64 | 5.479 ms | 392.0 GFLOP/s | 6.093 ms | 352.4 GFLOP/s | **1.11x** |
| 2048 ColumnMajor | FLOAT64 | 33.48 ms | 513.2 GFLOP/s | 37.37 ms | 459.7 GFLOP/s | **1.12x** |
| 2048 RowMajor | FLOAT64 | 35.01 ms | 490.7 GFLOP/s | 44.61 ms | 385.1 GFLOP/s | **1.27x** |
| 4096 ColumnMajor | FLOAT64 | 236.6 ms | 580.8 GFLOP/s | 267.9 ms | 513.0 GFLOP/s | **1.13x** |
| 4096 RowMajor | FLOAT64 | 236.6 ms | 580.9 GFLOP/s | 266.4 ms | 516.0 GFLOP/s | **1.13x** |

cuBLAS reads column-major operands, and a row-major product swaps them, so its two layouts of a square product are the
same work. Its times still differ: RowMajor took 4 to 26% longer in `FLOAT32`, 16 to 20% longer in `FLOAT64` below 4096,
and 19 to 26% less in `HALF` at 4096, the range over the three rounds. The cause was not measured. Read the two ratios of
an order as a range: at 4096 it is 0.94x to 1.29x in `HALF`, 0.79x to 0.94x in `FLOAT32` and 1.13x in `FLOAT64`.

### Deep-K and YOLOv4 GEMM (RowMajor)

| Shape (M x N x K) | Dtype | SushiBLAS median | SushiBLAS rate | cuBLAS median | cuBLAS rate | Ratio |
| --- | --- | --- | --- | --- | --- | --- |
| Deep 32 x 27 x 739328 | FLOAT32 | 0.304 ms | 4.21 TFLOP/s | 0.230 ms | 5.56 TFLOP/s | 0.76x |
| Deep 64 x 288 x 184832 | FLOAT32 | 0.527 ms | 12.94 TFLOP/s | 0.562 ms | 12.13 TFLOP/s | **1.07x** |
| Deep 128 x 576 x 46208 | FLOAT32 | 0.417 ms | 16.33 TFLOP/s | 0.741 ms | 9.19 TFLOP/s | **1.78x** |
| Deep 256 x 1152 x 11552 | FLOAT32 | 0.429 ms | 15.88 TFLOP/s | 0.385 ms | 17.71 TFLOP/s | 0.90x |
| Deep 512 x 2304 x 2888 | FLOAT32 | 0.426 ms | 15.98 TFLOP/s | 0.352 ms | 19.38 TFLOP/s | 0.83x |
| Deep 32 x 27 x 739328 | HALF | 0.323 ms | 3.96 TFLOP/s | 0.173 ms | 7.40 TFLOP/s | 0.54x |
| Deep 64 x 288 x 184832 | HALF | 0.206 ms | 33.09 TFLOP/s | 0.270 ms | 25.28 TFLOP/s | **1.31x** |
| Deep 128 x 576 x 46208 | HALF | 0.217 ms | 31.33 TFLOP/s | 0.174 ms | 39.15 TFLOP/s | 0.80x |
| Deep 256 x 1152 x 11552 | HALF | 0.232 ms | 29.40 TFLOP/s | 0.181 ms | 37.68 TFLOP/s | 0.78x |
| Deep 512 x 2304 x 2888 | HALF | 0.171 ms | 39.89 TFLOP/s | 0.152 ms | 44.92 TFLOP/s | 0.89x |
| YOLOv4, sum of 15 shapes | FLOAT32 | 5.898 ms | | 5.102 ms | | 0.87x |

## Level 3 BLAS: symmetric and triangular (`N = 4096`, ColumnMajor)

| Operation | Dtype | SushiBLAS median | SushiBLAS rate | cuBLAS median | cuBLAS rate | Ratio |
| --- | --- | --- | --- | --- | --- | --- |
| `symm` | FLOAT32 | 8.333 ms | 16.49 TFLOP/s | 12.03 ms | 11.42 TFLOP/s | **1.44x** |
| `syrk` | FLOAT32 | 3.010 ms | 22.83 TFLOP/s | 3.381 ms | 20.33 TFLOP/s | **1.12x** |
| `syr2k` | FLOAT32 | 6.407 ms | 21.45 TFLOP/s | 7.063 ms | 19.46 TFLOP/s | **1.10x** |
| `trmv` | FLOAT32 | 0.091 ms | 184.3 GFLOP/s | 0.151 ms | 110.8 GFLOP/s | **1.66x** |
| `trsv` | FLOAT32 | 0.429 ms | 39.1 GFLOP/s | 0.264 ms | 63.5 GFLOP/s | 0.62x |
| `trsm` r=8 | FLOAT32 | 0.507 ms | 264.7 GFLOP/s | 0.881 ms | 152.4 GFLOP/s | **1.74x** |
| `trsm` r=n | FLOAT32 | 8.118 ms | 8.46 TFLOP/s | 6.511 ms | 10.55 TFLOP/s | 0.80x |
| `symm` | FLOAT64 | 230.3 ms | 596.7 GFLOP/s | 267.5 ms | 513.8 GFLOP/s | **1.16x** |
| `syrk` | FLOAT64 | 118.6 ms | 579.4 GFLOP/s | 133.1 ms | 516.3 GFLOP/s | **1.12x** |
| `syr2k` | FLOAT64 | 237.0 ms | 580.0 GFLOP/s | 266.0 ms | 516.7 GFLOP/s | **1.12x** |
| `trmv` | FLOAT64 | 0.126 ms | 133.0 GFLOP/s | 0.264 ms | 63.6 GFLOP/s | **2.10x** |
| `trsv` | FLOAT64 | 1.116 ms | 15.0 GFLOP/s | 0.560 ms | 30.0 GFLOP/s | 0.50x |
| `trsm` r=8 | FLOAT64 | 1.197 ms | 112.2 GFLOP/s | 1.921 ms | 69.8 GFLOP/s | **1.60x** |
| `trsm` r=n | FLOAT64 | 133.9 ms | 513.3 GFLOP/s | 153.9 ms | 446.5 GFLOP/s | **1.15x** |

## Level 2 BLAS (`N = 8192`, ColumnMajor, 8 off-diagonals in a band)

| Operation | FLOAT32 SushiBLAS | FLOAT32 cuBLAS | FP32 ratio | FLOAT64 SushiBLAS | FLOAT64 cuBLAS | FP64 ratio |
| --- | --- | --- | --- | --- | --- | --- |
| `gemv` | 0.331 ms | 0.329 ms | 0.99x | 0.638 ms | 0.682 ms | **1.07x** |
| `gemv` T | 0.331 ms | 0.321 ms | 0.97x | 0.744 ms | 0.642 ms | 0.86x |
| `gbmv` | 0.015 ms | 0.023 ms | **1.53x** | 0.017 ms | 0.025 ms | **1.47x** |
| `symv` | 0.373 ms | 0.431 ms | **1.16x** | 0.544 ms | 0.724 ms | **1.33x** |
| `sbmv` | 0.016 ms | 0.017 ms | **1.06x** | 0.017 ms | 0.018 ms | **1.06x** |
| `spmv` | 0.725 ms | 0.562 ms | 0.78x | 0.928 ms | 0.800 ms | 0.86x |
| `trmv` | 0.260 ms | 0.791 ms | **3.04x** | 0.537 ms | 0.947 ms | **1.76x** |
| `tbmv` | 0.019 ms | 0.025 ms | **1.32x** | 0.020 ms | 0.027 ms | **1.35x** |
| `tpmv` | 0.348 ms | 0.334 ms | 0.96x | 0.608 ms | 0.608 ms | 1.00x |
| `trsv` | 0.835 ms | 0.505 ms | 0.60x | 1.521 ms | 0.926 ms | 0.61x |
| `tbsv` | 0.660 ms | 3.342 ms | **5.06x** | 0.955 ms | 3.686 ms | **3.86x** |
| `tpsv` | 0.969 ms | 5.001 ms | **5.16x** | 1.642 ms | 5.470 ms | **3.33x** |
| `ger` | 0.670 ms | 0.660 ms | 0.99x | 1.329 ms | 1.325 ms | 1.00x |
| `syr` | 0.342 ms | 0.376 ms | **1.10x** | 0.672 ms | 0.679 ms | **1.01x** |
| `syr2` | 0.343 ms | 0.378 ms | **1.10x** | 0.676 ms | 0.680 ms | **1.01x** |
| `spr` | 0.432 ms | 1.161 ms | **2.69x** | 0.687 ms | 2.076 ms | **3.02x** |
| `spr2` | 0.448 ms | 1.130 ms | **2.52x** | 0.695 ms | 2.310 ms | **3.32x** |

## Level 1 BLAS (`N = 16,777,216`)

| Operation | FLOAT32 SushiBLAS | FLOAT32 cuBLAS | FP32 ratio | FLOAT64 SushiBLAS | FLOAT64 cuBLAS | FP64 ratio |
| --- | --- | --- | --- | --- | --- | --- |
| `axpy` | 0.260 ms (774.6 GB/s) | 0.251 ms (800.7 GB/s) | 0.97x | 0.527 ms (764.4 GB/s) | 0.498 ms (809.0 GB/s) | 0.94x |
| `copy` | 0.178 ms (753.2 GB/s) | 0.171 ms (783.5 GB/s) | 0.96x | 0.344 ms (781.2 GB/s) | 0.336 ms (798.4 GB/s) | 0.98x |
| `scal` | 0.183 ms (731.6 GB/s) | 0.173 ms (777.2 GB/s) | 0.95x | 0.350 ms (767.0 GB/s) | 0.336 ms (798.3 GB/s) | 0.96x |
| `swap` | 0.348 ms (770.4 GB/s) | 0.378 ms (710.2 GB/s) | **1.09x** | 0.686 ms (783.1 GB/s) | 0.663 ms (810.1 GB/s) | 0.97x |
| `rot` | 0.360 ms (746.5 GB/s) | 0.337 ms (797.2 GB/s) | 0.94x | 0.723 ms (742.5 GB/s) | 0.665 ms (807.9 GB/s) | 0.92x |
| `dot` | 0.175 ms (766.5 GB/s) | 0.169 ms (796.5 GB/s) | 0.97x | 0.342 ms (784.8 GB/s) | 0.326 ms (822.7 GB/s) | 0.95x |
| `nrm2` | 0.101 ms (666.8 GB/s) | 0.102 ms (658.2 GB/s) | **1.01x** | 0.301 ms (445.6 GB/s) | 0.333 ms (402.6 GB/s) | **1.11x** |
| `asum` | 0.098 ms (684.8 GB/s) | 0.094 ms (711.3 GB/s) | 0.96x | 0.299 ms (448.4 GB/s) | 0.174 ms (771.1 GB/s) | 0.58x |
| `iamax` | 0.098 ms (681.6 GB/s) | 0.094 ms (717.7 GB/s) | 0.96x | 0.243 ms (551.5 GB/s) | 0.184 ms (731.2 GB/s) | 0.76x |

`dot`, `nrm2` and `asum` run a compensated fold whose order the launch geometry fixes, so a repeated run gives the same
bits on one device; the compensation adds register and instruction work to every term. `iamax` folds a running (value,
index) maximum and carries no compensation.

## Complex BLAS (ColumnMajor)

| Operation and order | Dtype | SushiBLAS median | SushiBLAS rate | cuBLAS median | cuBLAS rate | Ratio |
| --- | --- | --- | --- | --- | --- | --- |
| `hemm` 1024 | COMPLEX32 | 0.868 ms | 9.89 TFLOP/s | 0.611 ms | 14.05 TFLOP/s | 0.70x |
| `herk` 1024 | COMPLEX32 | 0.462 ms | 9.29 TFLOP/s | 0.342 ms | 12.57 TFLOP/s | 0.74x |
| `her2k` 1024 | COMPLEX32 | 0.954 ms | 9.01 TFLOP/s | 0.678 ms | 12.67 TFLOP/s | 0.71x |
| `hemm` 1024 | COMPLEX64 | 20.54 ms | 418.2 GFLOP/s | 19.72 ms | 435.6 GFLOP/s | 0.96x |
| `herk` 1024 | COMPLEX64 | 9.679 ms | 443.7 GFLOP/s | 9.782 ms | 439.1 GFLOP/s | **1.01x** |
| `her2k` 1024 | COMPLEX64 | 18.77 ms | 457.6 GFLOP/s | 18.49 ms | 464.6 GFLOP/s | 0.98x |
| `gemv` 4096 | COMPLEX32 | 0.174 ms | 96.6 Gelem/s | 0.166 ms | 101.2 Gelem/s | 0.95x |
| `gemv` T 4096 | COMPLEX32 | 0.193 ms | 86.9 Gelem/s | 0.173 ms | 96.8 Gelem/s | 0.90x |
| `gemv` C 4096 | COMPLEX32 | 0.193 ms | 86.9 Gelem/s | 0.174 ms | 96.5 Gelem/s | 0.90x |
| `hemv` 4096 | COMPLEX32 | 0.150 ms | 112.0 Gelem/s | 0.116 ms | 144.8 Gelem/s | 0.77x |
| `her` 4096 | COMPLEX32 | 0.179 ms | 46.8 Gelem/s | 0.181 ms | 46.3 Gelem/s | **1.01x** |
| `her2` 4096 | COMPLEX32 | 0.178 ms | 47.0 Gelem/s | 0.181 ms | 46.3 Gelem/s | **1.02x** |
| `gemv` 4096 | COMPLEX64 | 0.431 ms | 38.9 Gelem/s | 0.342 ms | 49.0 Gelem/s | 0.79x |
| `gemv` T 4096 | COMPLEX64 | 0.417 ms | 40.3 Gelem/s | 0.402 ms | 41.7 Gelem/s | 0.96x |
| `gemv` C 4096 | COMPLEX64 | 0.422 ms | 39.8 Gelem/s | 0.412 ms | 40.7 Gelem/s | 0.98x |
| `hemv` 4096 | COMPLEX64 | 0.442 ms | 38.0 Gelem/s | 0.485 ms | 34.6 Gelem/s | **1.10x** |
| `her` 4096 | COMPLEX64 | 0.361 ms | 23.2 Gelem/s | 0.348 ms | 24.1 Gelem/s | 0.96x |
| `her2` 4096 | COMPLEX64 | 0.485 ms | 17.3 Gelem/s | 0.618 ms | 13.6 Gelem/s | **1.27x** |

## Kernel optimisation progression

The table below tracks the main RTX 3080 Ti throughput gains across the three kernel engineering waves recorded in [the GEMM and TRSM design](../design/PUBLIC_SEAM/GEMM_AND_TC.md) and [the domain kernels design](../design/PUBLIC_SEAM/DOMAIN_KERNELS.md).

| Workload | Baseline | After wave 1 and 2 | 2026-12-14 | Total gain |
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
- **SIMT GEMM and symmetric tiles (`modules/kernels/blas_seam_kernels/include/SushiBLAS/blas_seam_kernels/sycl/level3/gemm_local_tiled.hpp`):** Multi-stage asynchronous global-to-shared copies, 4x8 warp tiling, 8-wide CTA L2 swizzling, register-budgeted fragment double-buffering (127 to 128 registers per thread, zero spills) and off-diagonal 128-bit vector loads for symmetric operands lift `syrk`, `syr2k`, `symm` and `FLOAT64` `gemm` above cuBLAS 12.6 at order 4096.
- **Depth slicing with FP32 partials (`modules/kernels/blas_seam_kernels/include/SushiBLAS/blas_seam_kernels/sycl/level3/gemm_depth_sliced.hpp`):** Scratch-budgeted slice selection fills all 80 SMs on skinny deep-K shapes and routes `HALF` through Tensor Cores into `float` partial buffers with a single final rounding pass.
- **Coalesced SMEM triangular solve (`modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/sycl/level3/substitution_lane_solve.hpp`):** Recursive divide-and-conquer `trsm` combines padded shared-memory caching of right-hand-side tiles (coalesced global load and store), adaptive 32-lane occupancy for `FLOAT32` and `FLOAT64`, strict-order 4-way unrolled inner substitution and `Dense` 64x64 leaf trailing updates.
- **Domain kernels:** Inverted-index deterministic gather for `add_rows`, local-memory radix-4 FFT stages and a two-pass transform for power-of-two lines longer than one group in `modules/kernels/signal_kernels`, channel-vectorised `im2col` and bilinear backward in `modules/kernels/spatial_kernels`, 128-bit Philox fills in `modules/kernels/random_kernels` and specialised 4-influence transforms in `modules/kernels/blend_kernels`.

## Full SushiBLAS domain benchmark suite

The largest rows of the 18 programs outside BLAS, one run each on 2026-12-28 in the session above (RowMajor). Every row
is in [`rtx_3080_ti_windows_domain_programs.txt`](../../applications/benchmarks/cublas/results/rtx_3080_ti_windows_domain_programs.txt).

| Benchmark program | Representative operations (largest tested size) | Median ms | Throughput |
| --- | --- | --- | --- |
| `elementwise` | `add` / `exp` / `relu` FP32 16M; `add` FP64 16M | 0.261 / 0.181 / 0.181; 0.508 | 772.9 / 740.3 / 739.5; 793.1 GB/s |
| `broadcast` | `mul trail` / `mul lead` / `affine` FP32 25M | 0.272 / 0.263 / 0.276 | 739.5 / 764.2 / 729.0 GB/s |
| `reductions` | `max` / `sum` FP32 16M; `sum` FP64 16M | 0.097 / 0.098; 0.191 | 690.8 / 684.4; 704.0 GB/s |
| `reductions_all` | `sum ax1` / `prod` FP32 16M; `nonfinite` FP64 16M | 0.093 / 0.097; 0.173 | 722.0 / 691.5; 775.4 GB/s |
| `nonlinear` | `elu` / `tanh` / `relu dx` FP32 16M; `leaky dx` FP64 16M | 0.179 / 0.179 / 0.261; 0.534 | 750.9 / 749.4 / 770.2; 754.5 GB/s |
| `logic` | `where` / `less` FP32 16M; `where` / `less` FP64 16M | 0.337 / 0.261; 0.651 / 0.506 | 797.6 / 770.2; 824.2 / 795.0 GB/s |
| `convert_sum` | `cvt f64>f16` / `f64>f32` / `f32>f64` 16M; `osum 2` FP64 | 0.217 / 0.265 / 0.267; 0.792 | 773.3 / 760.0 / 755.0; 508.7 GB/s |
| `spatial` | `to nhwc` / `im2col` / `ups dx` FP32 128; `ups dx` / `col2im` FP64 128 | 0.096 / 0.541 / 0.284; 0.434 / 0.944 | 700.9 / 620.1 / 590.3; 772.8 / 710.7 GB/s |
| `resample` | `ups nn dx x4` / `bilinear x4` FP32 64; `ups nn dx x4` FP64 64 | 0.221 / 0.232; 0.358 | 644.3 / 614.8; 797.8 GB/s |
| `convolution` | YOLOv4 FP32 `722x1024x4608` / `2888x256x2304` / `2888x512x2304` | 0.515 / 0.305 / 0.544 | 13.23 / 11.18 / 12.53 TFLOP/s |
| `blend` | `blend 4x4` / `blend 3x4` FP32 4M (64 transforms, 4 influences) | 0.363 / 0.470 | 739.8 / 499.8 GB/s |
| `random` | `bernoulli_at` / `uniform` / `normal` FP32 16M | 0.098 / 0.095 / 0.125 | 170.9 / 177.3 / 133.8 Gelem/s |
| `random_fills` | `constant` / `xavier_unif` / `he_normal` FP32 16M | 0.093 / 0.095 / 0.141 | 179.9 / 177.3 / 119.2 Gelem/s |
| `index_rows` | `take_rows` / `add_rows` / `put_along` FP32 8192x384; FP64 `put_along` | 0.049 / 0.105 / 0.509; 0.740 | 513.2 / 239.3 / 527.7; 725.9 GB/s |
| `signal` | `fft` 256 / 4096 / 65536 COMPLEX32 (64 rows); `conv1d` 65536 FP32 | 0.031 / 0.086 / 1.140; 0.092 | 21.1 / 183.1 / 294.4; 5754.6 GFLOP/s |
| `sparse` | `spmv_at` 1M FP32 / FP64; `spmm` 131K FP32; `spmv` 131K FP32 | 0.223 / 0.365; 0.090; 0.041 | 638.2 / 596.9; 280.6; 432.7 GB/s |
| `sparse_vector` | `gthr` / `roti` / `sctr` FP32 16M; `gthr` FP64 16M | 0.062 / 0.121 / 0.092; 0.069 | 202.9 / 174.0 / 136.6; 305.0 GB/s |
| `linalg` | `lu_factor` FP32 256 / 1024 (batch 8); `gmres` FP32 256 / 1024 | 0.754 / 26.451; 0.201 / 0.183 | 118.7 / 216.5 GFLOP/s; 325.7 / 5736.2 Melem/s |

## Integrated GPU: AMD Radeon Graphics (gfx1036)

Measured on 2026-12-15 on the AMD Ryzen 5 7600X integrated GPU (RDNA2 Raphael, gfx1036, 1 workgroup processor / 2 compute units, 128 stream processors at 2200 MHz, 4 MB L2, 64 KiB local memory per compute unit, 6.17 GiB unified system memory, wave32). SushiBLAS compiled the same Release build with AMD ROCm 10.1.0 device offload targeting gfx1036 and ran through the Unified Runtime HIP adapter (HIP 71626.38) with `Residency::Device` tensors. `device_ceilings` measures 262.76 GFLOP/s FP32 single-chain FMA (theoretical dual-issue peak 563.2 GFLOP/s), 264.97 GFLOP/s scalar FP16, 34.92 GFLOP/s FP64 (theoretical peak 35.2 GFLOP/s), 14.36 GB/s 256 MiB stream copy, and a 43.46 us launch floor. The page holds no vendor library's numbers for this GPU: the repository has no program that measures one.

### Level 3 GEMM on gfx1036

| Routine | Dtype | Size | SushiBLAS CM (ms / GFLOP/s) | SushiBLAS RM (ms / GFLOP/s) |
| --- | --- | --- | --- | --- |
| `gemm` | `FLOAT32` | 128 | 0.112 / 37.58 | 0.096 / 43.62 |
| `gemm` | `FLOAT32` | 512 | 0.748 / 358.66 | 0.758 / 354.14 |
| `gemm` | `FLOAT32` | 1024 | 5.261 / 408.21 | 5.260 / 408.26 |
| `gemm` | `FLOAT32` | 2048 | 54.232 / 316.78 | 73.537 / 233.62 |
| `gemm` | `FLOAT64` | 128 | 0.212 / 19.78 | 0.205 / 20.46 |
| `gemm` | `FLOAT64` | 512 | 7.973 / 33.67 | 8.278 / 32.43 |
| `gemm` | `FLOAT64` | 1024 | 64.275 / 33.41 | 68.425 / 31.38 |
| `gemm` | `FLOAT64` | 2048 | 790.230 / 21.74 | 737.918 / 23.28 |
| `gemm` | `HALF` | 128 | 0.140 / 29.91 | 0.115 / 36.55 |
| `gemm` | `HALF` | 512 | 0.460 / 583.87 | 0.499 / 538.32 |
| `gemm` | `HALF` | 1024 | 3.157 / 680.32 | 2.985 / 719.52 |
| `gemm` | `HALF` | 2048 | 23.499 / 731.10 | 27.701 / 620.20 |

The `HALF` rows from 512 up are from 2026-12-22.

SushiBLAS reaches 408.3 GFLOP/s FP32 (72.5% of the 563.2 GFLOP/s theoretical FMA peak) and 33.7 GFLOP/s FP64 (95.6% of the 35.2 GFLOP/s FP64 peak) on two RDNA2 compute units. `HALF` uses the packed FP16 dot product of RDNA2 and reaches 731.1 GFLOP/s.

### Symmetric, Hermitian and triangular Level 3 on gfx1036 (512 and 1024)

| Routine | Dtype | Size | SushiBLAS CM (ms / GFLOP/s) | SushiBLAS RM (ms / GFLOP/s) |
| --- | --- | --- | --- | --- |
| `symm` | `FLOAT32` | 512 | 0.941 / 285.40 | 0.872 / 307.70 |
| `symm` | `FLOAT32` | 1024 | 7.147 / 300.48 | 9.303 / 230.83 |
| `syrk` | `FLOAT32` | 512 | 5.599 / 23.97 | 0.504 / 266.49 |
| `syrk` | `FLOAT32` | 1024 | 2.978 / 360.59 | 2.951 / 363.84 |
| `syr2k` | `FLOAT32` | 512 | 11.859 / 22.63 | 0.960 / 279.72 |
| `syr2k` | `FLOAT32` | 1024 | 5.880 / 365.20 | 5.866 / 366.09 |
| `trsm` r=8 | `FLOAT32` | 1024 | 2.305 / 3.64 | 2.123 / 3.95 |
| `trsm` r=n | `FLOAT32` | 1024 | 37.120 / 28.93 | 34.652 / 30.99 |
| `symm` | `FLOAT64` | 1024 | 68.110 / 31.53 | 78.246 / 27.45 |
| `syrk` | `FLOAT64` | 1024 | 33.415 / 32.13 | 33.870 / 31.70 |
| `syr2k` | `FLOAT64` | 1024 | 82.951 / 25.89 | 68.555 / 31.32 |
| `trsm` r=n | `FLOAT64` | 1024 | 110.937 / 9.68 | 108.023 / 9.94 |
| `hemm` | `COMPLEX32` | 1024 | 26.600 / 322.93 | 29.827 / 287.99 |
| `herk` | `COMPLEX32` | 1024 | 11.800 / 363.99 | 12.695 / 338.32 |
| `her2k` | `COMPLEX32` | 1024 | 28.220 / 304.39 | 26.779 / 320.78 |
| `hemm` | `COMPLEX64` | 1024 | 255.935 / 33.56 | 265.405 / 32.37 |
| `herk` | `COMPLEX64` | 1024 | 133.295 / 32.22 | 132.786 / 32.34 |
| `her2k` | `COMPLEX64` | 1024 | 281.188 / 30.55 | 268.090 / 32.04 |

The `FLOAT32` `syrk` and `syr2k` rows at 1024 are from 2026-12-22.

### Level 1 (16,777,216 elements) and Level 2 (4096) on gfx1036

| Family | Routine | Dtype | SushiBLAS (ms / rate) |
| --- | --- | --- | --- |
| Level 1 | `axpy` | `FLOAT32` | 6.225 ms / 32.34 GB/s |
| Level 1 | `copy` | `FLOAT32` | 4.150 ms / 32.34 GB/s |
| Level 1 | `scal` | `FLOAT32` | 4.250 ms / 31.58 GB/s |
| Level 1 | `swap` | `FLOAT32` | 9.281 ms / 28.92 GB/s |
| Level 1 | `dot` | `FLOAT32` | 5.608 ms / 23.93 GB/s |
| Level 1 | `nrm2` | `FLOAT32` | 5.082 ms / 13.21 GB/s |
| Level 1 | `asum` | `FLOAT32` | 4.634 ms / 14.48 GB/s |
| Level 1 | `iamax` | `FLOAT32` | 6.053 ms / 11.09 GB/s |
| Level 1 | `axpy` | `FLOAT64` | 12.375 ms / 32.54 GB/s |
| Level 1 | `copy` | `FLOAT64` | 8.207 ms / 32.71 GB/s |
| Level 1 | `scal` | `FLOAT64` | 8.137 ms / 32.99 GB/s |
| Level 1 | `dot` | `FLOAT64` | 7.818 ms / 34.33 GB/s |
| Level 1 | `nrm2` | `FLOAT64` | 16.995 ms / 7.90 GB/s |
| Level 1 | `asum` | `FLOAT64` | 5.875 ms / 22.85 GB/s |
| Level 1 | `iamax` | `FLOAT64` | 6.211 ms / 21.61 GB/s |
| Level 2 | `gemv` (RM) | `FLOAT32` | 3.928 ms / 4270.9 Melem/s |
| Level 2 | `gemv T` (CM) | `FLOAT32` | 3.943 ms / 4254.9 Melem/s |
| Level 2 | `symv` (RM) | `FLOAT32` | 7.360 ms / 2279.6 Melem/s |
| Level 2 | `trmv` (RM) | `FLOAT32` | 4.887 ms / 1717.0 Melem/s |
| Level 2 | `trsv` (CM) | `FLOAT32` | 11.197 ms / 749.4 Melem/s |
| Level 2 | `syr` (CM) | `FLOAT32` | 10.664 ms / 786.8 Melem/s |
| Level 2 | `syr2` (CM) | `FLOAT32` | 11.334 ms / 740.3 Melem/s |
| Level 2 | `syr` (CM) | `FLOAT64` | 11.726 ms / 715.6 Melem/s |
| Level 2 | `syr2` (CM) | `FLOAT64` | 14.001 ms / 599.3 Melem/s |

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

Each row is a gap against the vendor library or against the bytes the call moves, with its cause, measured or read in
the source in December 2026, and the design phase that answers it. Times are of 2026-12-28 on the RTX 3080 Ti unless the
row says otherwise. `SB_BENCH_PROFILE` splits a call into host time, mostly SushiRuntime's submit, and device time.

| Gap | Measured | Reference | Where the time goes | Design |
| --- | --- | --- | --- | --- |
| Host time per call | On 2026-12-15, `copy` FP32 65536: 24.5 µs wall, 6.1 µs on the device; `dot`: 47.7 µs wall, 22.5 µs on the device | 9.17 µs empty-kernel floor | 15 to 18 µs of submit for a call with no scratch, 31 to 50 µs for one that leases scratch (reductions, depth-sliced GEMM). At 16M, `copy` runs at 780 to 797 GB/s on the device; its 0.96x against cuBLAS is the submit | [Layered execution](../design/LAYERED_EXECUTION/CALL_COST.md), phase 27 |
| `trsv` | FP32 ColumnMajor 4096: 0.429 ms; 8192: 0.835 ms | cuBLAS 0.264 and 0.505 ms | One chained sweep launch over blocks of 128 rows, about 14 µs a block at 1665 MHz, which the solve of the diagonal block and its hand-over fill | [Public seam](../design/PUBLIC_SEAM/SOLVE_SWEEPS.md), phases 50 and 53 |
| `sptrsv`, `sptrsv_t` | FP32 1M: 168.9 and 347.9 ms | none recorded | A window sweep, its transpose over a column view; `sptrsv_t` took 223.4 ms in its fastest iteration, cause of the spread not measured | Public seam, phase 51 |
| `trsm` | r=n FP32 4096: 8.118 ms ColumnMajor; gfx1036 r=n FP32 1024: 34.65 ms on 2026-12-15 | cuBLAS 6.511 ms | The products of the recursion on the FLOAT32 tile | Public seam, phases 38 and 49 |
| GEMM wave fill | YOLOv4 15-shape FP32 sum: 5.898 ms; FP32 1024 and 2048 ColumnMajor: 0.152 and 0.929 ms | cuBLAS 5.102, 0.124 and 0.748 ms | A call runs stream-K where `plan_product` picks it. dW 64x288x184832, two F shapes and dX 4608x722x1024 take 0.55 to 0.59 ms each and lead the sum | [Public seam](../design/PUBLIC_SEAM/GEMM_DECOMPOSITION.md), phases 39 and 41 |
| HALF GEMM | HALF 1024: 0.060 ms ColumnMajor, 0.065 ms RowMajor; deep HALF 32x27x739328 RowMajor: 0.323 ms; deep HALF 64x288x184832 ColumnMajor: 0.364 ms | cuBLAS 0.048, 0.049, 0.173 and 0.206 ms | A lead dimension that is not a multiple of 8 halves keeps the SIMT tile: a Tensor Core tile that read such operands in 4- and 2-byte loads lost on RowMajor 2047 square and 32x27x739328 | Public seam, phase 33 |
| ColumnMajor deep FP32 GEMM | 32x27x739328, 64x288x184832 and 512x2304x2888: 0.483, 0.773 and 0.568 ms; the same shapes in RowMajor: 0.304, 0.527 and 0.426 ms | cuBLAS 0.252, 0.608 and 0.448 ms ColumnMajor | Not measured. Over FP32 and HALF, 18 of the 22 deep and strided ColumnMajor rows of [`results/`](../../applications/benchmarks/cublas/results/) are behind cuBLAS, with a median ratio of 0.80x | None yet |
| Deep FP32 GEMM without scratch | On 2026-12-23, dW 128x1152x11552: 0.482 to 0.545 ms; dW 64x288x184832: 4.302 ms | `Dense` 0.486 ms; 0.622 ms in depth slices | A call without scratch cannot hold the partial sums of slices, so it keeps the depth split on the four products of K = 184832 and above; an engine call leases scratch and slices them | Public seam, phase 55 |
| Ragged FP32 and COMPLEX32 GEMM | YOLOv4 dX 4608x722x1024: 0.571 ms; `hemm` C32 1024: 0.868 ms | cuBLAS 0.448 and 0.611 ms | dX takes the fast tile with 8-byte staging | Public seam, phase 41 |
| FP32 GEMM main loop | 19.33 TFLOP/s at 4096 ColumnMajor | cuBLAS 24.41 TFLOP/s | Not measured: stall reasons and bank conflicts need Nsight Compute | [GPU validation](../design/GPU_VALIDATION/README.md), phase 3 |
| Level 1 FP64 reductions | `asum` / `iamax` FP64 16M: 0.299 / 0.243 ms | cuBLAS 0.174 / 0.184 ms | The compensated fold's FP64 instructions: FLOAT32 `asum` at 16M takes 0.098 ms on the same reader | [Kernel throughput](../design/KERNEL_THROUGHPUT/LEVEL1_REDUCTIONS.md), phases 10 and 11 |
| Level 2 complex and packed | `gemv` C64 4096: 0.431 ms; packed `spmv` FP32 8192: 0.725 ms | cuBLAS 0.342 / 0.562 ms | `gemv` C64 runs at 38.9 Gelem/s against cuBLAS's 49.0, cause not measured; packed `spmv` takes 0.35 ms over `symv` on the same tile kernel, cause not measured (B-218) | [Public seam](../design/PUBLIC_SEAM/LEVEL2_ARITHMETIC.md), phase 42 |
| Axis reductions | `max ax0` / `min ax0` / `argmax ax0` FP32 16M: 384.3 / 387.2 / 287.1 GB/s (`sum ax0`: 570.7 GB/s); gfx1036 `sum ax1`: 83.77 ms on 2026-12-15 | 722 GB/s for `sum ax1` on the RTX | Not measured: the split launch reads at `sum`'s rate, so the comparison per element is the suspect | [Kernel throughput](../design/KERNEL_THROUGHPUT/REDUCTION_TAIL_AND_AXIS.md), phase 9 |
| Sparse products | `spmv_t` / `spmm_t` FP32 1M: 20.62 / 19.64 ms; `spmv` 131K: 432.7 GB/s | `spmv_at` 638.2 GB/s at 1M | `spmv_t` and `spmm_t` gather each column of a CSC view; `spmv` gives a lane four entries | [Public seam](../design/PUBLIC_SEAM/DOMAIN_KERNELS.md), phase 34 |
| LU and GMRES | `lu_factor` FP32 256, batch 8: 0.754 ms; `gmres` FP32 1024: 0.183 ms | 35 µs of LU arithmetic on 8 units | Blocked LU on one work-group a matrix; GMRES on several work-groups that meet at a grid barrier | [Public seam](../design/PUBLIC_SEAM/SOLVERS_AND_SIGNAL.md), phase 43 |
| FFT, `conv1d`, `normal` | `fft` 65536 (64 rows): 1.140 ms, 0.465 ms with an `FftPlan`; `conv1d` 65536: 0.092 ms; `normal` 16M: 0.125 ms | 0.16 ms for two passes; 0.041 ms; `uniform` 0.095 ms | A call without a plan cooks its tables; `conv1d` and `normal`, cause of the rest not measured | Public seam, phase 44 |
| `ordered_sum` FP64 | `osum 2` 16M: 0.792 ms (508.7 GB/s) | 816 GB/s | A scalar `Launch::indexed` path; no topic owns `modules/operations/elementwise` | Backlog |
| gfx1036 GEMM | On 2026-12-23, HALF 1024: 442 to 722 GFLOP/s ColumnMajor, 87 to 596 GFLOP/s RowMajor; HALF 2048: 454 to 704 and 273 to 531 GFLOP/s; deep HALF 32x27x739328: 59 to 61 ms ColumnMajor, 516 to 523 ms RowMajor | 1.10 TFLOP/s of HALF multiply-adds | The GPU shares its memory with the desktop, which was in use, so the squares spread up to sevenfold. The deep RowMajor row runs the same tiled kernel as the ColumnMajor one; cause of the ninefold gap not measured | Public seam, phase 35 |
| gfx1036, cause not measured | `symv` RowMajor FP32: 7.360 ms; `trmv` RowMajor: 4.887 ms; FP64 GEMM 2048: 21.74 GFLOP/s against 33.41 at 1024; `im2col` FP32 128: 13.9 GB/s | ColumnMajor runs | Needs a counter profile on that GPU before a design | Backlog |
