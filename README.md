# SushiBLAS

[![CI](https://github.com/SushiSystems/SushiBLAS/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/SushiSystems/SushiBLAS/actions/workflows/ci.yml)

SushiBLAS is a C++17 tensor and BLAS library for programs that run on a CPU or a GPU through
SYCL: operations are recorded on [SushiRuntime](https://github.com/SushiSystems/SushiRuntime)'s
task graph and run by its kernels, with no vendor math library behind them.

```cpp
sr::Runtime runtime = sr::Runtime::create().value();
sb::Engine engine(runtime, sb::Core::Layout::ColumnMajor);
sr::Graph graph = runtime.graph();
sb::LateCountHold late_counts(runtime);
sb::TaskRecorder recorder(graph.recorder(), engine.scratch_pool(), late_counts,
                         engine.mode());

auto A = engine.create_tensor({K_SIZE, K_SIZE});
auto B = engine.create_tensor({K_SIZE, K_SIZE});
auto C = engine.create_tensor({K_SIZE, K_SIZE});

const size_t count = static_cast<size_t>(K_SIZE * K_SIZE);
SushiBLAS::IO().from_vector(A, std::vector<float>(count, K_A_VALUE));
SushiBLAS::IO().from_vector(B, std::vector<float>(count, K_B_VALUE));

SushiBLAS::BLASOps(recorder).gemm(A, B, C);
graph.run().value();

const std::vector<float> result = SushiBLAS::IO().to_vector<float>(C);
```

Source: `applications/examples/quickstart_demo.cpp`

`gemm` records a task and runs nothing; `graph.run()` runs it, and `to_vector` copies `C` to the
host. [A first program](docs/getting_started/FIRST_PROGRAM.md) goes through it line by line.

## Build

Standalone, with Git, Python 3.11 and CMake; `sb setup` fetches SushiRuntime:

```bash
git clone https://github.com/SushiSystems/SushiBLAS.git
cd SushiBLAS
pip install -e ./cli        # puts sb on the PATH, editable against this checkout
sb setup                    # provisions the toolchain and the libraries the build needs
sb build                    # Debug build, in build/default-debug
sb test                     # the small and medium tests
```

With SushiHub: `hub add sushiblas` and `hub install-cli sushiblas`, or `hub link sushiblas <path>`
for a checkout you already have. [Install](docs/getting_started/INSTALL.md) gives the
prerequisites for both; [Building](docs/getting_started/BUILDING.md) covers a CMake build without the CLI and an NVIDIA GPU target.

## Status

SushiBLAS is at 0.6.0, below 1.0.0, so a MINOR release may break its
public interface. Dense BLAS levels 1 to 3, sparse BLAS over CSR and the elementwise, non-linear,
logic, broadcast, reduction, random, spatial, row index, per-index, signal and blend operations
work, each with a reference path and a SYCL kernel. Performance is measured on an NVIDIA discrete
GPU and an AMD integrated GPU, below; other devices are not measured yet. The limits and what is
left are in [the backlog](docs/backlog/README.md).

## Benchmarks

Measured on Windows 10 IoT LTSC with an NVIDIA GeForce RTX 3080 Ti on 2026-12-14, release build,
against NVIDIA cuBLAS 12.6; each time is the median of 10 runs after 2 warm-ups.

| Operation | SushiBLAS | cuBLAS 12.6 | Speedup |
| --- | --- | --- | --- |
| `gemm` HALF 4096 ColumnMajor | 1.867 ms (73.62 TFLOP/s) | 2.266 ms (60.66 TFLOP/s) | 1.21x |
| `gemm` FLOAT64 4096 ColumnMajor | 234.50 ms (586.10 GFLOP/s) | 263.79 ms (521.02 GFLOP/s) | 1.12x |
| `gemm` deep FLOAT32 128x576x46208 RowMajor | 0.383 ms (17.78 TFLOP/s) | 0.616 ms (11.06 TFLOP/s) | 1.61x |
| `syr2k` FLOAT32 4096 ColumnMajor | 6.008 ms (22.88 TFLOP/s) | 6.886 ms (19.96 TFLOP/s) | 1.15x |
| `trmv` FLOAT32 8192 ColumnMajor | 0.261 ms (128.5 Gelem/s) | 0.799 ms (42.0 Gelem/s) | 3.06x |
| `spr` FLOAT64 8192 ColumnMajor | 0.685 ms | 2.080 ms | 3.04x |
| `symv` FLOAT32 8192 ColumnMajor | 0.384 ms (174.8 Gelem/s) | 0.434 ms (154.8 Gelem/s) | 1.13x |
| `swap` FLOAT32 16M | 0.353 ms (760.98 GB/s) | 0.378 ms (709.68 GB/s) | 1.07x |

cuBLAS stays ahead on square FLOAT32 GEMM (0.82x at 4096 ColumnMajor) and on small HALF GEMM
(0.49x at 1024 RowMajor).

Measured on the same Windows 10 IoT LTSC host with an AMD Ryzen 5 7600X integrated Radeon Graphics
GPU (gfx1036, 2 CUs) on 2026-12-15, release build, against AMD rocBLAS 10.1.0 under the same 2 warm-up / 10 timed median protocol.

| Operation | SushiBLAS | rocBLAS 10.1.0 | Speedup |
| --- | --- | --- | --- |
| `gemm` FLOAT32 2048 ColumnMajor | 54.232 ms (316.78 GFLOP/s) | 88.496 ms (194.13 GFLOP/s) | 1.63x |
| `gemm` FLOAT32 512 ColumnMajor | 0.748 ms (358.66 GFLOP/s) | 1.174 ms (228.65 GFLOP/s) | 1.57x |
| `gemm` FLOAT64 1024 ColumnMajor | 64.275 ms (33.41 GFLOP/s) | 68.077 ms (31.54 GFLOP/s) | 1.06x |
| `symm` FLOAT32 1024 ColumnMajor | 7.147 ms (300.48 GFLOP/s) | 26.383 ms (81.40 GFLOP/s) | 3.69x |
| `syr2k` FLOAT32 1024 RowMajor | 6.600 ms (325.39 GFLOP/s) | 25.968 ms (82.70 GFLOP/s) | 3.93x |
| `hemm` COMPLEX32 1024 ColumnMajor | 26.600 ms (322.93 GFLOP/s) | 77.091 ms (111.43 GFLOP/s) | 2.90x |
| `dot` FLOAT64 16M | 7.818 ms (34.33 GB/s) | 16.385 ms (16.38 GB/s) | 2.10x |
| `iamax` FLOAT32 16M | 6.053 ms (11.09 GB/s) | 31.075 ms (2.16 GB/s) | 5.13x |

rocBLAS stays ahead on packed HALF GEMM (0.45x at 1024 ColumnMajor), square FLOAT32 GEMM at 1024
(0.81x), and TRSM (0.13x at 1024 FLOAT32). [Benchmarks](docs/reference/BENCHMARKS.md) holds every
table and how to reproduce it.

## Documentation

The manual starts at [docs/README.md](docs/README.md). Contributors read
[docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) first.

## Licence

SushiBLAS is open source under the Apache License 2.0 ([LICENSE](LICENSE)). The GEMM and SYRK tiling is ported from portBLAS under
Apache-2.0; [NOTICE.md](NOTICE.md) lists it with the other third-party parts.
