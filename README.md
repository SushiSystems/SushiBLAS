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

SushiBLAS is at 0.7.2, below 1.0.0, so a MINOR release may break its
public interface. Dense BLAS levels 1 to 3, sparse BLAS over CSR and the elementwise, non-linear,
logic, broadcast, reduction, random, spatial, row index, per-index, signal and blend operations
work, each with a reference path and a SYCL kernel. Performance is measured on an NVIDIA discrete
GPU and an AMD integrated GPU, below; other devices are not measured yet. The limits and what is
left are in [the backlog](docs/backlog/README.md).

## Benchmarks

Measured on Windows 10 IoT LTSC with an NVIDIA GeForce RTX 3080 Ti on 2026-12-28, release build,
against NVIDIA cuBLAS 12.6 in the same session; each time is the median of three runs. The ratio is
cuBLAS's time over SushiBLAS's, so above 1 SushiBLAS is faster. Of the 179 rows measured, SushiBLAS
is ahead on 59, cuBLAS on 103, and 17 lie within 3%.

| Operation | SushiBLAS | cuBLAS 12.6 | Ratio |
| --- | --- | --- | --- |
| `gemm` HALF 4096, ColumnMajor / RowMajor | 2.113 / 2.156 ms | 2.734 / 2.037 ms | 1.29x / 0.94x |
| `gemm` FLOAT32 4096, ColumnMajor / RowMajor | 7.110 / 7.074 ms | 5.630 / 6.641 ms | 0.79x / 0.94x |
| `gemm` FLOAT64 4096, ColumnMajor / RowMajor | 236.6 / 236.6 ms | 267.9 / 266.4 ms | 1.13x / 1.13x |
| `gemm` deep FLOAT32 128x576x46208 RowMajor | 0.417 ms (16.33 TFLOP/s) | 0.741 ms (9.19 TFLOP/s) | 1.78x |
| `syr2k` FLOAT32 4096 ColumnMajor | 6.407 ms (21.45 TFLOP/s) | 7.063 ms (19.46 TFLOP/s) | 1.10x |
| `trsm` r=n FLOAT32 4096 ColumnMajor | 8.118 ms (8.46 TFLOP/s) | 6.511 ms (10.55 TFLOP/s) | 0.80x |
| `trsv` FLOAT32 8192 ColumnMajor | 0.835 ms (40.2 Gelem/s) | 0.505 ms (66.5 Gelem/s) | 0.60x |
| `tpsv` FLOAT32 8192 ColumnMajor | 0.969 ms (34.6 Gelem/s) | 5.001 ms (6.7 Gelem/s) | 5.16x |
| `symv` FLOAT32 8192 ColumnMajor | 0.373 ms (180.0 Gelem/s) | 0.431 ms (155.8 Gelem/s) | 1.16x |
| `dot` FLOAT32, 16,777,216 elements | 0.175 ms (766.5 GB/s) | 0.169 ms (796.5 GB/s) | 0.97x |

cuBLAS does the same work in both layouts of a square product, so the two ratios give a range.

Measured on the same Windows 10 IoT LTSC host with an AMD Ryzen 5 7600X integrated Radeon Graphics
GPU (gfx1036, 2 CUs) on 2026-12-15, release build, with the same warm-ups and runs; no vendor library
was measured beside it.

| Operation | SushiBLAS |
| --- | --- |
| `gemm` FLOAT32 2048 ColumnMajor | 54.232 ms (316.78 GFLOP/s) |
| `gemm` FLOAT32 512 ColumnMajor | 0.748 ms (358.66 GFLOP/s) |
| `gemm` FLOAT64 1024 ColumnMajor | 64.275 ms (33.41 GFLOP/s) |
| `symm` FLOAT32 1024 ColumnMajor | 7.147 ms (300.48 GFLOP/s) |
| `trsm` r=n FLOAT32 1024 RowMajor | 34.652 ms (30.99 GFLOP/s) |
| `hemm` COMPLEX32 1024 ColumnMajor | 26.600 ms (322.93 GFLOP/s) |
| `dot` FLOAT64 16M | 7.818 ms (34.33 GB/s) |
| `iamax` FLOAT32 16M | 6.053 ms (11.09 GB/s) |

[Benchmarks](docs/reference/BENCHMARKS.md) holds every table and how to reproduce it.

## Documentation

The manual starts at [docs/README.md](docs/README.md). Contributors read
[docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) first.

## Licence

SushiBLAS is open source under the Apache License 2.0 ([LICENSE](LICENSE)). The GEMM and SYRK tiling is ported from portBLAS under
Apache-2.0; [NOTICE.md](NOTICE.md) lists it with the other third-party parts.
