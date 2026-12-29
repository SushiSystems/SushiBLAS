# Tests of cublas_reference

The tests of [`cublas_reference`](../../../../applications/benchmarks/cublas/README.md), built into
`sushiblas_cublas_reference_tests`. Nothing here runs on the GPU or checks a measured number.

| File | Tests |
| --- | --- |
| `test_column_major_product.cpp` | Tests, in whole numbers and by the definition of a product, that the column-major form gives the result of the product it was made from, in both layouts |
| `test_row_families.cpp` | Tests that every family but the complex one has sizes, before `main()` runs as well, and that a family is found by its name |
| `test_status_check.cpp` | Tests that a refused CUDA or cuBLAS call throws an exception that opens with the call's name |
| `compile_cuda_array.cpp`, `compile_cublas_handle.cpp`, `compile_product_burst.cpp`, `compile_reference_timer.cpp` | Check at compile time who owns device memory, the handle and the warmer |
| `compile_cublas_routines.cpp` | Checks at compile time which dtype each element type stands for |
| `compile_gemm_rows.cpp`, `compile_level1_rows.cpp`, `compile_band_packed_rows.cpp`, `compile_triangular_rows.cpp`, `compile_complex_rows.cpp` | Check at compile time that every family has the one signature `main.cpp` calls |

`test_column_major_product.cpp` needs no CUDA toolkit and is always built. The others are built with
`SB_BUILD_BENCHMARKS` where CMake finds the CUDA runtime and cuBLAS, as the program is.
