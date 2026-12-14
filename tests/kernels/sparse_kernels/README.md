# Tests of sparse_kernels

The tests of the `sparse_kernels` module, built into `sushiblas_sparse_kernels_test_objects` and linked
into `sushiblas_kernels_tests` by `sushiblas_add_test_program()` in `cmake/SushiBLASTests.cmake`. The source comments state
what a test checks; a section below holds why a test is written the way it is.
[`tests/README.md`](../../README.md) holds the reasoning the tests share, and
`modules/engine/engine_fixture/README.md` describes the fixture.

| File | Tests |
| --- | --- |
| `reference/test_level1.cpp` | Tests the reference sparse-dense level 1 kernels against hand-computed results |
| `reference/test_spmm.cpp` | Tests the reference spmm column by column against a dense product, in both layouts and both forms |
| `reference/test_spmv.cpp` | Tests the reference spmv against a dense product, plain and transposed, with beta zero over NaN and with a stride of two |
| `reference/test_spsymv.cpp` | Tests the reference spsymv against a dense product with the mirrored triangle |
| `reference/test_sptrsv.cpp` | Tests that the reference sptrsv recovers x from op(A) * x for either triangle |
| `reference/test_structure.cpp` | Tests find_defect on the arrays of a CSR matrix and on the positions of a sparse vector |
| `sycl/test_level1.cpp` | Tests the SYCL sparse-dense level 1 kernels against the reference ones on the host device |
| `sycl/test_row_blocks.cpp` | Tests how many row blocks a scattering product takes on a device profile, `scatter_block` on one block, and the fold; the count, the scatter and the fold of one output run small, the launched fold runs medium and equals the host fold |
| `sycl/test_spmm.cpp` | Tests the SYCL spmm against the reference spmm in both layouts and both forms, that `csr_spmm_rows` over a range writes the reference's rows of C there and no other in both layouts, the transposed spmm against the dense product with alpha other than one and beta other than zero at several row-block counts, and one float sum whose rounding shows whether alpha scales the sum or every term |
| `sycl/test_spmv.cpp` | Tests the SYCL spmv, plain and scattered transposed, against the reference spmv, and that `csr_spmv_rows` over a range writes the reference's entries of a strided y there and no other |
| `sycl/test_spsymv.cpp` | Tests the scattered SYCL spsymv against the reference spsymv on the host device |
| `sycl/test_sptrsv.cpp` | Tests the SYCL sptrsv against the reference sptrsv for every flag on the host device |
| `test_csr_pattern.cpp` | Tests that a CsrPattern reads its rows and columns under either index base |
| `test_csr_row_fold.cpp` | Tests that csr_row_fold sums the term of every stored entry of a row in stored order |
| `test_index_list.cpp` | Tests that an IndexList reads the dense positions of its entries under either base |
| `test_rhs_index.cpp` | Tests the split of a flat product index into a matrix row and a right-hand side against nested loops |
| `test_row_block_index.cpp` | Tests the row-block counts, targets and boundaries against a scan over the rows and hand values |
| `test_sparse_row_product_split.cpp` | Tests `sparse_row_product_split_of` on hand-worked SpMV and SpMM products: the axis, the row-offset window, the whole entry arrays and dense operand, the result's band or panel, and the mean-row cost |
| `test_sptrsv_levels.cpp` | Tests that a diagonal matrix has one level and that a lower diamond groups its independent rows in one level, without a device |
| `test_triangle_index.cpp` | Tests the stored-triangle test and the substitution row order |
| `test_index_list.cpp` | Compile check, never run: `sparse.hpp` stands alone |
| `compile_sparse.cpp` | Compile check, never run: the umbrella header `sparse.hpp` compiles on its own |
| `compile_sparse_kernels_log_category.cpp` | Compile check, never run: the log category names its module and the SushiBLAS project |
