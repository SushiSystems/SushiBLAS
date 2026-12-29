# cublas_reference

**Describes:** `applications/benchmarks/cublas/`

Times NVIDIA's cuBLAS on the rows of SushiBLAS's own BLAS benchmarks, so both sides of the
comparison in [`docs/reference/BENCHMARKS.md`](../../../docs/reference/BENCHMARKS.md) can be
measured again from this repository, in one session.

The program is built by `sb build --type release --benchmarks` on a machine with a CUDA toolkit that
holds cuBLAS. Nothing else links cuBLAS: the library, its package and the kit of `sb report kit` do not
hold it.

Without a part of it the configure step leaves the program out and prints one line that names each
missing file. A toolkit that `sr setup` installs has no cuBLAS, and its headers and library then come
from a folder of their own:

```bash
sb build --type release --benchmarks -D CUDAToolkit_ROOT=<toolkit> -D SB_CUBLAS_ROOT=<cublas>
```

On Windows the folder of the cuBLAS DLL, `<cublas>/bin/x64`, has to be on `PATH` when the program runs.
`cmake/SushiBLASCuBLAS.cmake` holds the search.

## Running it

```bash
sb bench gemm -- 1024 2048 4096            # SushiBLAS
sb bench cublas -- gemm 1024 2048 4096     # cuBLAS, the same rows
sb bench cublas                            # every family at its own sizes
```

The raw output behind the published tables, all of one session:

- [`rtx_3080_ti_windows_round_1.txt`](results/rtx_3080_ti_windows_round_1.txt),
  [`rtx_3080_ti_windows_round_2.txt`](results/rtx_3080_ti_windows_round_2.txt) and
  [`rtx_3080_ti_windows_round_3.txt`](results/rtx_3080_ti_windows_round_3.txt): the five families on both sides.
- [`rtx_3080_ti_windows_domain_programs.txt`](results/rtx_3080_ti_windows_domain_programs.txt): one run of the
  18 programs outside BLAS.

| Family | SushiBLAS's program | Rows |
| --- | --- | --- |
| `gemm` | `benchmark_gemm` | Square, deep and strided products in both layouts, and those of YOLOv4 |
| `level1` | `benchmark_level1` | The nine vector routines |
| `band_packed` | `benchmark_band_packed` | The level 2 routines on dense, band and packed matrices, column-major |
| `triangular` | `benchmark_triangular` | `symm`, `syrk`, `syr2k`, `trmv`, `trsv` and `trsm`, column-major |
| `blas_complex` | `benchmark_blas_complex` | The Hermitian level 3 routines and the complex level 2 routines, column-major |

A row has the name, the dtype, the size and the unit of the row SushiBLAS's program prints.

## What the two sides share, and what they do not

The timing is the harness's: `time_iterations` with its warm-ups, its iterations and its
`DeviceWarmer`, here worked with cuBLAS products on a handle of their own. The operands hold the same
values. An iteration ends when `cudaDeviceSynchronize` returns.

- SushiBLAS records the operation, plans it and runs it inside an iteration; a cuBLAS call has
  nothing to record.
- `alpha` and `beta` are read from the host. `dot`, `nrm2`, `asum` and `iamax` write their result to
  the device, as SushiBLAS does.
- The rank updates scale by 1e-6. SushiBLAS's rows scale by zero, for which cuBLAS launches nothing.
- `HALF` products add in FLOAT32 on both sides (`cublasGemmEx` with `CUBLAS_COMPUTE_32F`).
- cuBLAS reads column-major matrices. A row-major product swaps its operands
  (`column_major_product.hpp`), which is the same work on the same memory.

## Files

| File | Holds |
| --- | --- |
| `main.cpp` | The arguments and the environment lines |
| `row_families.hpp` | `K_ROW_FAMILIES`, the table of the families, and `family_named()` |
| `reference_timer.hpp` | `ReferenceTimer`, which times a call and prints its row |
| `product_burst.hpp` | `ProductBurst`, the work that warms the GPU |
| `cublas_routines.hpp` | `CublasRoutines`, the routines of one element type under common names |
| `column_major_product.hpp` | `ColumnMajorProduct`, the form of a product cuBLAS takes |
| `gemm_rows.hpp`, `level1_rows.hpp`, `band_packed_rows.hpp`, `triangular_rows.hpp`, `complex_rows.hpp` | The rows of one family each |
| `cublas_handle.hpp`, `cuda_array.hpp`, `status_check.hpp` | The handle, device memory and the check of a call's status |
