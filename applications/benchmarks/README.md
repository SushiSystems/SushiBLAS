# Benchmarks

Scenario benchmarks: programs that measure one subsystem, print numbers and decide nothing. They are not tests and never gate a change. The micro benchmarks that sit beside the unit they time are under `tests/`, and `sb bench` runs them.

| Program | Measures |
| --- | --- |
| [`device_ceilings`](device_ceilings/README.md) | The compute rate per dtype, the memory bandwidth and the launch floor of one device, as a ceilings file; with `--survey`, the curves over the working set, the matrix units and the transfers, as part of a hardware report |

## Kernel family benchmarks

One program per kernel family the micro benchmarks under `tests/` leave out, so a kernel refactor is measured before and after. Each is named `benchmark_<folder>`, so `sb bench` with no name runs it with the micro benchmarks, and each prints the environment block and one row per routine, size and dtype in the table of `benchmark_harness`: `op`, `dtype`, `size`, `median ms`, `min ms` and a rate. The iteration counts (2 warm-up, 10 timed) are in the environment block. Size arguments are optional and replace the defaults.

| Program | Rows (`op`) |
| --- | --- |
| [`signal`](signal/main.cpp) | `fft`, `ifft`, `rfft`, `irfft`, `fft n-1` (Bluestein), `fft 2d`, `conv1d` |
| [`blend`](blend/main.cpp) | `blend 3x4`, `blend 4x4` |
| [`logic`](logic/main.cpp) | `equal`, `not_equal`, `greater`, `less`, `greater_eq`, `less_eq`, `where`, `and`, `or`, `xor`, `not`, `all`, `any` |
| [`nonlinear`](nonlinear/main.cpp) | each activation (`relu`, `leaky_relu`, `sigmoid`, `tanh`, `elu`, `silu`, `mish`, `gelu`, `gelu_erf`, `softplus`) and its `dx` |
| [`linalg`](linalg/main.cpp) | `lu_factor`, `lu_solve`, `gmres`, `orthonormal` (the Gram-Schmidt sweep behind `RandomOps::orthogonal`) |
| [`resample`](resample/main.cpp) | `ups nearest`, `ups nn dx`, `bilinear`, `bilin dx`, each at x2 and x4 |
| [`convert_sum`](convert_sum/main.cpp) | `cvt <from>><to>` for each pair of HALF, FLOAT32 and FLOAT64, `osum 2`, `osum 8`, `osum 32` |
| [`reductions_all`](reductions_all/main.cpp) | `mean`, `min`, `std`, `prod`, `logsumexp`, `asum`, `nrm2`, `argmax`, `argmin`, `nonfinite`, `sum`, `max`, `min` and `argmax` along axis 0 and 1, `sum ax0 few` (`sum` along axis 0 of 8 columns), `top_k`, `mean_spat` |
| [`sparse_vector`](sparse_vector/main.cpp) | `gthr`, `gthrz`, `sctr`, `roti` |
| [`random_fills`](random_fills/main.cpp) | `constant`, `xavier_unif`, `xavier_norm`, `he_uniform`, `he_normal` |
| [`blas_complex`](blas_complex/main.cpp) | `hemm`, `herk`, `her2k`, then `gemv`, `gemv T`, `gemv C`, `hemv`, `her`, `her2`, in COMPLEX32 and COMPLEX64 and both layouts |
| [`triangular_blocked`](triangular_blocked/main.cpp) | `tpmv`, `tpsv`, `tbmv k<K>`, `tbsv k<K>`, each also transposed (`T`), at orders and bandwidths above one diagonal block |
| [`convolution`](convolution/main.cpp) | `conv F <m>x<n>x<k>`: `im2col` and the GEMM that follows it, at the forward products of the YOLOv4 table in `tests/operations/blas/yolov4_gemm_shapes.hpp` |

`benchmark_gemm_tiles --variants` times each YOLOv4 product through every kernel variant the library can be pinned to; see `tests/README.md`.

Build with `sb build --type release --benchmarks`, then run one with `sb bench <name>` or `sb bench <name> -- <sizes>`.

## Reference programs

| Program | Measures |
| --- | --- |
| [`cublas`](cublas/README.md) | cuBLAS on the rows of `benchmark_gemm`, `benchmark_level1`, `benchmark_band_packed`, `benchmark_triangular` and `benchmark_blas_complex`; built where CMake finds the CUDA toolkit, run by `sb bench cublas` |
