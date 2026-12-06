# Tests of blas_kernels

The tests of the `blas_kernels` module, built into `sushiblas_blas_kernels_test_objects` and linked
into `sushiblas_kernels_tests` by `sushiblas_add_test_program()` in `cmake/SushiBLASTests.cmake`. The source comments state
what a test checks; a section below holds why a test is written the way it is.
[`tests/README.md`](../../README.md) holds the reasoning the tests share, and
`modules/engine/engine_fixture/README.md` describes the fixture.

| File | Tests |
| --- | --- |
| `reference/level1/test_level1.cpp` | Tests the reference Level 1 kernels, rot included, against hand-computed results and strides |
| `reference/level1/test_rotg.cpp` | Tests the reference rotg on the 3-4-5 triangle, a zero second component and a zero first |
| `reference/level1/test_rotm.cpp` | Tests the reference rotm under each of the four flags of its parameter |
| `reference/level1/test_rotmg.cpp` | Tests that the reference rotmg builds a transformation that zeroes the second component |
| `reference/level2/test_gbmv.cpp` | Tests the reference gbmv against a loop over the band, in both layouts and transposes |
| `reference/level2/test_gemv.cpp` | Tests the reference gemv against a dense loop, in both layouts and transposes |
| `reference/level2/test_ger.cpp` | Tests the reference ger, A += alpha * x * y^T, in both layouts and with a conjugated y |
| `reference/level2/test_sbmv.cpp` | Tests the reference sbmv against a dense loop over the mirrored band triangle |
| `reference/level2/test_spmv.cpp` | Tests the reference spmv against a dense loop over the mirrored packed triangle |
| `reference/level2/test_spr.cpp` | Tests the reference spr, which adds alpha * x * x^T to a packed triangle |
| `reference/level2/test_spr2.cpp` | Tests the reference spr2, which adds alpha * (x * y^T + y * x^T) to a packed triangle |
| `reference/level2/compile_symmetric_product.cpp` | Checks at compile time that the reference symmetric product keeps the signature of its access form |
| `reference/level2/test_symv.cpp` | Tests the reference symv against a dense loop over the mirrored triangle |
| `reference/level2/test_syr.cpp` | Tests the reference syr, which adds alpha * x * x^T to one triangle and nothing else |
| `reference/level2/test_syr2.cpp` | Tests the reference syr2, which adds alpha * (x * y^T + y * x^T) to one triangle |
| `reference/level2/test_tbmv.cpp` | Tests the reference tbmv against a dense product with the band triangle, for every flag |
| `reference/level2/test_tbsv.cpp` | Tests that the reference tbsv recovers x from op(A) * x for a band triangle |
| `reference/level2/test_tpmv.cpp` | Tests the reference tpmv against a dense product with the packed triangle, for every flag |
| `reference/level2/test_tpsv.cpp` | Tests that the reference tpsv recovers x from op(A) * x for a packed triangle |
| `reference/level2/test_trsv.cpp` | Tests that the reference trsv recovers x from op(A) * x for every flag, layout and stride |
| `reference/level2/compile_triangular_product.cpp` | Checks at compile time that the reference triangular product keeps the signature of its access form |
| `reference/level2/compile_triangular_solve.cpp` | Checks at compile time that the reference triangular solve keeps the signature of its access form |
| `reference/level2/test_trmv.cpp` | Tests the reference trmv against a dense product with the triangle, for every flag |
| `reference/level3/test_syr2k.cpp` | Tests the reference syr2k, single and batched, against a dense rank-2k update |
| `reference/level3/test_syrk.cpp` | Tests the reference syrk, single and batched, against a dense rank-k update |
| `reference/level3/test_trsm.cpp` | Tests that the reference trsm recovers X from op(A) * X or X * op(A), single and batched |
| `sycl/level1/test_level1.cpp` | Tests the SYCL Level 1 kernels, rot included, against the reference kernels on the host device, on strided vectors and with scalar operands |
| `sycl/level1/test_rotg.cpp` | Tests the SYCL rotg against the reference rotg on the host device |
| `sycl/level1/test_rotm.cpp` | Tests the SYCL rotm against the reference rotm under every flag on the host device, and its hand-worked pairs on contiguous and strided vectors |
| `sycl/level1/test_rotmg.cpp` | Tests the SYCL rotmg against the reference rotmg on the host device |
| `sycl/level2/test_gbmv.cpp` | Tests the SYCL gbmv against the reference gbmv on the host device |
| `sycl/level2/test_gemv.cpp` | Tests the SYCL gemv against the reference gemv on the host device |
| `sycl/level2/test_ger.cpp` | Tests the SYCL ger against the reference ger on the host device |
| `sycl/level2/test_row_reduction.cpp` | Tests that gemv and trmv fold short rows, long rows and triangle rows to their sums, in a fixed order, and that a row takes a work-group from the staged threshold of 16384 columns |
| `sycl/level2/test_sbmv.cpp` | Tests the SYCL sbmv against the reference sbmv on the host device |
| `sycl/level2/test_spmv.cpp` | Tests the SYCL spmv against the reference spmv on the host device |
| `sycl/level2/test_spr.cpp` | Tests the SYCL spr against the reference spr on the host device |
| `sycl/level2/test_spr2.cpp` | Tests the SYCL spr2 against the reference spr2 on the host device |
| `sycl/level2/test_symv.cpp` | Tests the SYCL symv against the reference symv on the host device |
| `sycl/level2/test_syr.cpp` | Tests the SYCL syr against the reference syr on the host device |
| `sycl/level2/test_syr2.cpp` | Tests the SYCL syr2 against the reference syr2 on the host device |
| `sycl/level2/test_tbmv.cpp` | Tests the SYCL tbmv against the reference tbmv for every flag on the host device, and on a strided x |
| `sycl/level2/test_tbsv.cpp` | Tests the SYCL tbsv against the reference tbsv for every flag on the host device |
| `sycl/level2/test_tpmv.cpp` | Tests the SYCL tpmv against the reference tpmv for every flag on the host device |
| `sycl/level2/test_tpsv.cpp` | Tests the SYCL tpsv against the reference tpsv for every flag on the host device |
| `sycl/level2/test_triangular_solve.cpp` | Tests the blocked SYCL tpsv with a plan against the reference tpsv for each block width, triangle and transpose, and on a strided x |
| `sycl/level2/test_trmv.cpp` | Tests the SYCL trmv against the reference trmv for every flag on the host device, one work-item and one work-group per row |
| `sycl/level2/compile_symmetric_product.cpp` | Checks at compile time that the SYCL symmetric product exists for a packed access |
| `sycl/level2/test_trsv.cpp` | Tests the SYCL TRSV kernel against integer systems with a known solution |
| `sycl/level2/compile_triangular_product.cpp` | Checks at compile time that the SYCL triangular product exists for a packed access |
| `sycl/level2/compile_vector_snapshot.cpp` | Checks at compile time that the SYCL VectorSnapshot functor can be copied to a device |
| `sycl/level3/test_blocked_substitution.cpp` | Tests the blocks, launches and order of the shared substitution pass driver, forward, backward and with a short reach |
| `sycl/level3/test_syr2k.cpp` | Tests the SYCL syr2k and her2k against the reference on the host device: batched, a NaN in C under a beta of zero, and a real her2k diagonal |
| `sycl/level3/test_syrk.cpp` | Tests the tiled and the packed SYCL syrk and the tiled herk against the reference on the host device: batched, a NaN in C under a beta of zero, a real herk diagonal, and a scratch below the packed plan |
| `sycl/level3/test_triangle_store.cpp` | Tests that the triangle store wants the blocks that touch its triangle, writes alpha * sum + beta * C only inside it, ignores a NaN under a zero beta and keeps a real Hermitian diagonal |
| `sycl/level3/test_triangular_plan.cpp` | Tests the block plan of a triangular solve on a CPU and a GPU profile, as rows, with no device |
| `sycl/level3/test_triangular_system.cpp` | Tests the decoding of a TRSM call into the steps and vectors of one substitution |
| `sycl/level3/test_trsm.cpp` | Tests the blocked SYCL trsm against the reference trsm on the host device, a non-unit diagonal against the solution it was built from, and a batch of two |
| `test_blas.cpp` | Tests that the level 3 kernels reached through blas.hpp, the reference one and the SYCL one, give the hand value of a small update |
| `compile_blas.cpp` | Checks at compile time that blas.hpp alone reaches a reference and a SYCL kernel of each BLAS level |
| `compile_blas_kernels_log_category.cpp` | Checks at compile time that the log category names its module and project |
| `test_blend_index.cpp` | Tests the beta blend of an updated value with its prior value, real and complex, against hand-derived values |
| `test_blend_store.cpp` | Tests that BlendStore writes alpha * sum + beta * c at the element its access names |
| `test_matrix_vector_index.cpp` | Tests the extent, row-shape and row-window math of the matrix-vector kernels against hand-derived values |
| `test_rank_k_factor.cpp` | Tests that second_factor swaps the steps of op(Y) and conjugates it once more under Conjugated |
| `test_rank_update_index.cpp` | Tests the layout offset, work-item split and triangle tests of the rank updates against hand-derived values and an element cover |
| `test_rotm_index.cpp` | Tests the ROTM flag test and pair transformation against hand-derived values |
| `test_triangular_solve_index.cpp` | Tests the block walk, trailing range and stream split of the blocked triangular solves against hand-derived values and a cover check |
| `test_access_brick.cpp` | Tests that AccessBrick gives each row the columns its addressing stores, clamps an empty window to count zero, and answers the triangle query only for a triangle addressing |
| `test_access_capabilities.cpp` | Tests that AccessCapabilities is specialised for the dense, band and packed addressings only, and names K_STRIDED for each |
| `test_band_brick.cpp` | Tests that BandBrick reads, windows and walks a hand-written band in both layouts, transposed and conjugated, and names the triangle of a triangular band |
| `test_dense_brick.cpp` | Tests that DenseBrick reads, windows and walks a hand-written dense matrix in both layouts, transposed and conjugated |
| `test_full_cells.cpp` | Tests the extents, work-item pair, holds answer and offset of FullCells against a hand listing in both layouts |
| `test_matrix_brick.cpp` | Tests that MatrixBrickCheck accepts every brick of the module and that each clause is true of a brick that keeps it and false of one that breaks it |
| `test_mirrored.cpp` | Tests that Mirrored reads a whole matrix from one triangle over dense, band and packed storage, conjugates the mirror and keeps a real diagonal for a Hermitian matrix, and never reads the triangle that is not stored |
| `test_mirrored_cursor.cpp` | Tests that MirroredCursor keeps one cursor each side of the diagonal and moves them apart |
| `test_overwrite_store.cpp` | Tests that OverwriteStore writes the sum at the named element, rounded once, and never reads the prior value |
| `test_packed_brick.cpp` | Tests that PackedBrick reads, windows and walks a hand-written packed triangle in both layouts and both triangles |
| `test_packed_cells.cpp` | Tests the extents, work-item pair, holds answer and packed offset of PackedCells against a hand listing |
| `test_rank_one_term.cpp` | Tests that RankOneTerm returns (alpha * x_i) * Conj::apply(y_j) on Gaussian integers under both policies, through strides |
| `test_rank_two_term.cpp` | Tests that RankTwoTerm returns the symmetric and the Hermitian two-vector term on Gaussian integers, through strides |
| `test_row_span.cpp` | Tests that RowSpan holds a first column, a count and a cursor, and gives one past its last column |
| `test_subtract_store.cpp` | Tests that SubtractStore writes the prior value less the sum at the named element, the prior widened and the result rounded once |
| `test_triangle_cells.cpp` | Tests that TriangleCells covers the whole square, holds one triangle with its diagonal, and gives the element and offset of a work-item pair |
| `test_triangle_window.cpp` | Tests that TriangleWindow clips a row window to the upper or lower triangle with the diagonal kept, and forwards every read to the wrapped brick |
| `test_unit_diagonal.cpp` | Tests that UnitDiagonal reads one on the diagonal without a load and every other element and window from the wrapped brick |
| `sycl/level2/test_group_rows.cpp` | Tests that GroupRows folds each row in one work-group over its window, in a fixed order, and stores each sum once at column zero |
| `sycl/level2/test_padded_group_rows.cpp` | Tests that PaddedGroupRows folds the first length terms of each row, a term past the window being zero, and stores each sum once |
| `sycl/level2/test_per_item_rows.cpp` | Tests that PerItemRows folds each row ascending from zero in one work-item and stores each sum once at column zero |
| `sycl/level2/test_rank_update.cpp` | Tests that rank_update adds the term of every cell its Cells hold, in dense triangles, full matrices and packed triangles, and strips the diagonal's imaginary part under Conjugated |
| `sycl/level2/test_row_product.cpp` | Tests that row_product gives the host-loop product of a dense matrix and the hand-worked product of a band in each of the three row shapes |
| `sycl/level2/test_row_terms.cpp` | Tests that RowTerms gives the window of a row and each term op(A)(row, k) * x(k) by coordinates and by cursor over a dense, a band and a packed brick |

## How the tests are written

A kernel that takes flags runs one row per flag combination. The row names come from the label
functions of `blas_test_oracle` (`layout_uplo_label`, `triangular_label`), and a file that keeps
plain tests beside its rows gives the rows a fixture of their own, such as `Small_ReferenceGemvDense`.
The batched forms run one row per matrix of the batch against a dense oracle, so a stride error shows
as the failing matrix. The reference tests are `Small_`, the SYCL ones `Medium_`, and the block plan and
the system decoding of the triangular solve are `Small_` rows because they need no device.

A header whose only public name is a `Detail` function has no test of its own. A `compile_` file
beside the tests checks the signature at compile time, and the promise the function serves is held by
the public kernel that calls it (`spmv` and `sbmv` for the symmetric product, `tpmv` for the triangular
product, `tpsv` for the triangular solve, `trmv` for the vector snapshot).

