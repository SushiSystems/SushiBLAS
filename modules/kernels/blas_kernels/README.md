# blas_kernels

The reference and SYCL kernels of the BLAS routines that no public seam instantiates. The module is
internal: its headers are not installed. `modules/kernels/README.md` holds the notes of each kernel.

It depends on `core`, `arithmetic`, `launch`, `reduction`, `reference`, `substitution` and
`blas_seam_kernels`. Its headers are included as `<SushiBLAS/blas_kernels/<name>.hpp>`.

| File | Declares |
| --- | --- |
| `access_brick.hpp` | `AccessBrick`, the matrix brick that reads op(X) through one stored addressing, and gives a band or packed triangle's `stores_upper()` |
| `access_capabilities.hpp` | `AccessCapabilities`, the trait each addressing specialises to tell `AccessBrick` its stride, contiguity and, for a stored triangle, its side |
| `band_brick.hpp` | `BandBrick`, the brick of a band op(X) through `BandAccess` |
| `blas.hpp` | Includes every BLAS kernel, reference and SYCL |
| `blas_kernels_log_category.hpp` | `K_BLAS_KERNELS_LOG_CATEGORY`, the category the module logs under |
| `blend_index.hpp` | `blend_with_prior`, the beta blend of an updated value with its prior value that the SYCL matrix-vector and rank-k kernels share, for the host and the device |
| `blend_store.hpp` | `BlendStore`, the store that writes `alpha * sum + beta * y` and never reads y when beta is zero |
| `dense_brick.hpp` | `DenseBrick`, the brick of a dense op(X) through `OperandAccess` |
| `full_cells.hpp` | `FullCells`, the cells of a rank update over every element of a dense matrix: `ger`'s |
| `matrix_vector_index.hpp` | The output and input lengths, the row contiguity, the underfill test, the band row length and the row windows of the matrix-vector kernels, for the host and the device |
| `matrix_brick.hpp` | `MatrixBrickCheck`, the compile-time check that a type keeps the matrix brick contract |
| `mirrored.hpp` | `Mirrored` and `mirrored<Conj>`, the brick that reads a symmetric or Hermitian matrix from one stored triangle |
| `mirrored_cursor.hpp` | `MirroredCursor`, the two cursors that walk a row of a `Mirrored` brick |
| `overwrite_store.hpp` | `OverwriteStore`, the store that writes the sum itself, rounded once to T |
| `packed_brick.hpp` | `PackedBrick`, the brick of a packed op(X) through `PackedAccess` |
| `packed_cells.hpp` | `PackedCells`, the cells of a rank update over the stored triangle of a packed matrix: `spr`'s and `spr2`'s |
| `rank_k_factor.hpp` | `second_factor`, the access of Conj(op(Y))^T a rank-k or rank-2k update reads as its second factor |
| `rank_one_term.hpp` | `RankOneTerm`, the term `alpha * x_i * Conj(y_j)` of GER, SYR and SPR and their Hermitian siblings |
| `rank_two_term.hpp` | `RankTwoTerm`, the term of SYR2, SPR2, HER2 and HPR2 |
| `rank_update_index.hpp` | The layout offset, the work-item split and the triangle tests of the rank updates and rank-k updates, for the host and the device |
| `rotm_index.hpp` | The ROTM identity flag and the pair transformation the reference and the SYCL ROTM share, for the host and the device |
| `row_span.hpp` | `RowSpan`, the columns of one row a brick folds and the cursor on its first column |
| `subtract_store.hpp` | `SubtractStore`, the store that writes `prior - sum`, rounded once to T |
| `triangle_cells.hpp` | `TriangleCells`, the cells of a rank update over one triangle of a dense square matrix: `syr`'s and `syr2`'s |
| `triangle_window.hpp` | `TriangleWindow`, the brick that clips each row window of another brick to one triangle |
| `triangular_solve_index.hpp` | The effective triangle, the block walk, the trailing range and the stream split of the blocked triangular solves, for the host and the device |
| `unit_diagonal.hpp` | `UnitDiagonal`, the brick whose diagonal reads as one and is never loaded |
| `reference/level1/level1.hpp` | The reference kernels of the BLAS level 1 routines |
| `reference/level1/rotg.hpp` | The reference kernel of ROTG |
| `reference/level1/rotm.hpp` | The reference kernel of ROTM |
| `reference/level1/rotmg.hpp` | The reference kernel of ROTMG |
| `reference/level2/gbmv.hpp` | The reference kernel of GBMV |
| `reference/level2/gemv.hpp` | The reference kernel of GEMV |
| `reference/level2/ger.hpp` | The reference kernel of GER, GERU and GERC |
| `reference/level2/sbmv.hpp` | The reference kernel of SBMV and HBMV |
| `reference/level2/spmv.hpp` | The reference kernel of SPMV and HPMV |
| `reference/level2/spr.hpp` | The reference kernel of SPR and HPR |
| `reference/level2/spr2.hpp` | The reference kernel of SPR2 and HPR2 |
| `reference/level2/symmetric_product.hpp` | The reference symmetric matrix-vector product SBMV and SPMV share |
| `reference/level2/symv.hpp` | The reference kernel of SYMV and HEMV |
| `reference/level2/syr.hpp` | The reference kernel of SYR and HER |
| `reference/level2/syr2.hpp` | The reference kernel of SYR2 and HER2 |
| `reference/level2/tbmv.hpp` | The reference kernel of TBMV |
| `reference/level2/tbsv.hpp` | The reference kernel of TBSV |
| `reference/level2/tpmv.hpp` | The reference kernel of TPMV |
| `reference/level2/tpsv.hpp` | The reference kernel of TPSV |
| `reference/level2/triangular_product.hpp` | The reference triangular matrix-vector product TBMV and TPMV share |
| `reference/level2/triangular_solve.hpp` | The reference triangular substitution TBSV and TPSV share |
| `reference/level2/trmv.hpp` | The reference kernel of TRMV |
| `reference/level2/trsv.hpp` | The reference kernel of TRSV |
| `reference/level3/syr2k.hpp` | The reference kernel of SYR2K and, under a conjugation policy, of HER2K |
| `reference/level3/syrk.hpp` | The reference kernels of SYRK, single and batched |
| `reference/level3/trsm.hpp` | The reference kernels of TRSM, single and batched |
| `sycl/level1/level1.hpp` | The SYCL kernels of the BLAS level 1 routines: the functors `AxpyOp`, `CopyOp`, `ScalOp`, `SwapOp`, `RotOp` and `RotFromScalarsOp` that the elementwise routines launch through `Launch::strided_map` and `Launch::strided_zip_inplace` over the launch module's `contiguous_view` and `strided_view<T, 1>` (the contiguous form when both increments are 1), and the reductions |
| `sycl/level1/rotg.hpp` | The SYCL kernel of ROTG |
| `sycl/level1/rotm.hpp` | The SYCL kernel of ROTM and its functor `RotmOp`, which runs through `Launch::strided_zip_inplace` over contiguous views when both increments are 1 and over `strided_view<T, 1>` otherwise |
| `sycl/level1/rotmg.hpp` | The SYCL kernel of ROTMG |
| `sycl/level2/gbmv.hpp` | The SYCL kernel of GBMV: `row_product` over a `BandBrick` into a `BlendStore` |
| `sycl/level2/gemv.hpp` | The SYCL kernel of GEMV: `row_product` over a `DenseBrick` into a `BlendStore` |
| `sycl/level2/ger.hpp` | The SYCL kernel of GER, GERU and GERC: `rank_update` over `FullCells` and `RankOneTerm`, the diagonal `Unconjugated` |
| `sycl/level2/group_rows.hpp` | `GroupRows`, the row-product shape that folds one row's window per work-group |
| `sycl/level2/padded_group_rows.hpp` | `PaddedGroupRows`, the row-product shape that folds a fixed count of terms per row per work-group, zero past the window |
| `sycl/level2/per_item_rows.hpp` | `PerItemRows`, the row-product shape that folds one row per work-item in ascending column order |
| `sycl/level2/rank_update.hpp` | `Detail::rank_update`, the one kernel of GER, SYR, SYR2, SPR and SPR2 and their Hermitian siblings, over a `Cells`, a `Term` and a `Diagonal` policy |
| `sycl/level2/row_product.hpp` | `row_product`, the one matrix-vector product kernel over a brick, a store and a shape |
| `sycl/level2/row_reduction.hpp` | The work-group-per-row reduction `GroupRows` and `PaddedGroupRows` launch |
| `sycl/level2/row_terms.hpp` | `RowTerms`, the row windows and the terms `op(A)(row, k) * x(k)` a row product folds |
| `sycl/level2/sbmv.hpp` | The SYCL kernel of SBMV and HBMV |
| `sycl/level2/spmv.hpp` | The SYCL kernel of SPMV and HPMV |
| `sycl/level2/spr.hpp` | The SYCL kernel of SPR and HPR: `rank_update` over `PackedCells` and `RankOneTerm`, the diagonal the conjugation policy |
| `sycl/level2/spr2.hpp` | The SYCL kernel of SPR2 and HPR2: `rank_update` over `PackedCells` and `RankTwoTerm`, the diagonal the conjugation policy |
| `sycl/level2/symmetric_product.hpp` | The SYCL symmetric matrix-vector product SBMV and SPMV share: `row_product` over a mirrored band or packed brick |
| `sycl/level2/symv.hpp` | The SYCL kernel of SYMV and HEMV: `row_product` over a mirrored `DenseBrick` |
| `sycl/level2/syr.hpp` | The SYCL kernel of SYR and HER: `rank_update` over `TriangleCells` and `RankOneTerm`, the diagonal the conjugation policy |
| `sycl/level2/syr2.hpp` | The SYCL kernel of SYR2 and HER2: `rank_update` over `TriangleCells` and `RankTwoTerm`, the diagonal the conjugation policy |
| `sycl/level2/tbmv.hpp` | The SYCL kernel of TBMV |
| `sycl/level2/tbsv.hpp` | The SYCL kernel of TBSV |
| `sycl/level2/tpmv.hpp` | The SYCL kernel of TPMV |
| `sycl/level2/tpsv.hpp` | The SYCL kernel of TPSV |
| `sycl/level2/triangular_product.hpp` | The SYCL triangular matrix-vector product TRMV, TBMV and TPMV share: a snapshot of x, then `row_product` over a `TriangleWindow` into an `OverwriteStore` |
| `sycl/level2/triangular_solve.hpp` | The SYCL triangular substitution TBSV and TPSV share: `substitute_triangle<PlannedSolve<SingleTaskSolve>>` over an `AccessBrick` with an `InPlaceOpening` |
| `sycl/level2/trmv.hpp` | The SYCL kernel of TRMV on the shared triangular product |
| `sycl/level2/trsv.hpp` | The SYCL kernel of TRSV: `substitute_triangle<PlannedSolve<IndexedSolve>>` over a `DenseBrick` with an `UnscaledOpening`, on a strided `x` |
| `sycl/level2/vector_snapshot.hpp` | The copy of a strided vector the in-place triangular products read |
| `sycl/level3/blocked_substitution.hpp` | `substitute_in_blocks`, the pass driver TRSM, TRSV, TBSV and TPSV share, with `TriangleOperand`, `RightHandSide`, the openings `ScaledOpening`, `UnscaledOpening` and `InPlaceOpening`, and the launch policies `IndexedSolve` and `SingleTaskSolve` |
| `sycl/level3/syr2k.hpp` | The SYCL kernel of SYR2K and, under a conjugation policy, of HER2K: two products, each `plan_product` and `run_product`, into a `TriangleStore` |
| `sycl/level3/syrk.hpp` | The SYCL kernels of SYRK and HERK: `plan_product` settled against the scratch, then `run_product` into a `TriangleStore`; a packed plan runs the `GemmPacked` variant |
| `sycl/level3/triangle_store.hpp` | `TriangleStore`, the store that writes one triangle of C for SYRK, HERK, SYR2K and HER2K |
| `sycl/level3/triangular_plan.hpp` | `TriangularSolvePlan`, `plan_triangular_solve` and `plan_vector_solve`, the diagonal block size of a triangular solve on a device |
| `sycl/level3/triangular_system.hpp` | `TriangularSystem`, the one substitution every side and flag of TRSM decodes to |
| `sycl/level3/trsm.hpp` | The SYCL kernel of TRSM: `substitute_triangle<PlannedSolve<IndexedSolve>>` over a `DenseBrick` with a `ScaledOpening` |
