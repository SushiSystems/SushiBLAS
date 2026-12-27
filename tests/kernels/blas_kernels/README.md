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
| `sycl/level2/test_gbmv.cpp` | Tests the SYCL gbmv against the reference gbmv on the host device, and that `gbmv_rows` over a range writes the reference's rows there and no other |
| `sycl/level2/test_gemv.cpp` | Tests the SYCL gemv against the reference gemv on the host device, in every layout and transpose and at orders that leave partial row blocks, and that `gemv_rows` over a range writes the reference's rows there and no other |
| `sycl/level2/test_ger.cpp` | Tests the SYCL ger against the reference ger on the host device, and that ger_rows over [5, 19) writes the reference's elements in those rows and leaves every other element as it was; on the card, that a matrix of 70,000 rows is updated whole |
| `sycl/level2/test_row_reduction.cpp` | Tests that gemv and trmv fold short rows, long rows and triangle rows to their sums, in a fixed order, and that a row takes a work-group from the staged threshold of 16384 columns |
| `sycl/level2/test_sbmv.cpp` | Tests the SYCL sbmv against the reference sbmv on the host device, and that `sbmv_rows` over a range writes exactly those rows |
| `sycl/level2/test_spmv.cpp` | Tests the SYCL spmv against the reference spmv on the host device, and that `spmv_rows` over a range writes exactly those rows |
| `sycl/level2/test_spr.cpp` | Tests the SYCL spr against the reference spr on the host device |
| `sycl/level2/test_spr2.cpp` | Tests the SYCL spr2 against the reference spr2 on the host device |
| `sycl/level2/test_symv.cpp` | Tests the SYCL symv against the reference symv on the host device, and that `symv_rows` over a range writes exactly those rows |
| `sycl/level2/test_syr.cpp` | Tests the SYCL syr against the reference syr on the host device, and that syr_rows over [5, 19) writes the reference's elements of the triangle in those rows and leaves every other element as it was |
| `sycl/level2/test_syr2.cpp` | Tests the SYCL syr2 against the reference syr2 on the host device |
| `sycl/level2/test_tbmv.cpp` | Tests the SYCL tbmv against the reference tbmv for every flag on the host device, on a strided x, and in place at orders that leave partial row blocks |
| `sycl/level2/test_tbsv.cpp` | Tests the SYCL tbsv against the reference tbsv for every flag on the host device |
| `sycl/level2/test_tpmv.cpp` | Tests the SYCL tpmv against the reference tpmv for every flag on the host device, and in place on a strided x at orders that leave partial row blocks |
| `sycl/level2/test_tpsv.cpp` | Tests the SYCL tpsv against the reference tpsv for every flag on the host device |
| `sycl/level2/test_triangular_solve.cpp` | Tests the blocked SYCL tpsv with a plan against the reference tpsv for each block width, triangle and transpose, and on a strided x |
| `sycl/level2/test_trmv.cpp` | Tests the SYCL trmv against the reference trmv for every flag on the host device, one work-item and one work-group per row, and in place on a strided x at orders that leave partial row blocks |
| `sycl/level2/compile_symmetric_product.cpp` | Checks at compile time that the SYCL symmetric product exists for a packed access |
| `sycl/level2/test_trsv.cpp` | Tests the SYCL TRSV kernel against integer systems with a known solution |
| `sycl/level2/compile_triangular_product.cpp` | Checks at compile time that the SYCL triangular product exists for a packed access |
| `sycl/level2/compile_vector_snapshot.cpp` | Checks at compile time that the SYCL VectorSnapshot functor can be copied to a device |
| `sycl/level3/test_blocked_substitution.cpp` | Tests the blocks, launches and order of the shared substitution pass driver, forward, backward and with a short reach; that the group solve gives the bits of the serial solve; and that the product update gives the solution of the per-unknown update on exact integer batches, forward, backward, right side, transposed and unit diagonal; and that a half band solve after its opening launch gives the bits of the unblocked solve, fused and unfused |
| `sycl/level3/test_sweep_triangle.cpp` | Tests that the one-launch block sweep recovers the integer solution of a dense triangle, forward and backward, unit and non-unit, in both layouts, with a partial last block, for twenty vectors of two batch entries, and on cells a first solve left behind |
| `sycl/level3/test_chained_sweep.cpp` | Tests on the device that the block sweep gives a dense, a packed, a narrow and a wide banded FLOAT32 solve the bits of a solve by one work-item, also for dividends below the reciprocal's range, and that it runs for eight vectors where it runs for one, in both layouts and triangles |
| `sycl/level3/test_sweep_lines.cpp` | Tests that SweepLines loads every term of each square of a dense, banded, packed and unit-diagonal triangle and zero elsewhere, in both layouts and triangles, transposed or not |
| `sycl/level3/test_staged_row.cpp` | Tests `chunk_steps`, the mask that names the steps a StagedRow holds |
| `sycl/level3/test_chunk_solve.cpp` | Tests on the device that ChunkSolve gives the bits of the serial solve, also with dividends below the reciprocal's range and with a unit divisor |
| `sycl/level3/test_chunk_subtraction.cpp` | Tests on the device that `subtract_chunk` subtracts the terms a row holds and reads no other |
| `sycl/level3/test_running_subtraction.cpp` | Tests that RunningSubtraction rounds a real term once and subtracts a complex product |
| `sycl/level3/test_window_solve.cpp` | Tests on the device that `solve_window` gives a full and a partial window the bits of the serial solve |
| `sycl/level3/substitution_system.hpp` | `SubstitutionSystem`, the triangle and right-hand side the chunk and window tests solve, and its solve by one work-item |
| `sycl/level3/test_product_update.cpp` | Tests that the product update's store writes `alpha * b - sum` on the first pass and `x - sum` later, and which blocks take the product update: dense and unit-diagonal dense ones, not HALF or band |
| `sycl/level3/test_syr2k.cpp` | Tests the SYCL syr2k and her2k against the reference on the host device: batched, a NaN in C under a beta of zero, and a real her2k diagonal |
| `sycl/level3/test_syrk.cpp` | Tests the tiled and the packed SYCL syrk and the tiled herk against the reference on the host device: batched, a NaN in C under a beta of zero, a real herk diagonal, a scratch below the packed plan, and an order or a batch of zero, which leaves C as it was |
| `sycl/level3/test_triangle_store.cpp` | Tests that the triangle store wants the blocks that touch its triangle, writes alpha * sum + beta * C only inside it, ignores a NaN under a zero beta and keeps a real Hermitian diagonal |
| `sycl/level3/compile_chained_sweep.cpp` | Checks at compile time that ChainedSweepKernel can be copied into a launch |
| `sycl/level3/compile_band_sweep.cpp` | Checks at compile time that BandSweepKernel can be copied into a launch; no test runner lists it |
| `sycl/level3/compile_strip_solve.cpp` | Checks at compile time that StripSolve is a launch policy that holds no state; no test runner lists it |
| `sycl/level3/compile_substitution_strip_solve.cpp` | Checks at compile time that SubstitutionStripSolve can be copied into a launch; no test runner lists it |
| `sycl/level3/test_band_sweep_plan.cpp` | Tests how `plan_band_sweep` cuts a banded solve into windows and where it declines |
| `sycl/level3/test_sweep_band.cpp` | Tests that the band sweep recovers integer solutions and gives the serial solve's bits |
| `sycl/level3/test_strip_solve.cpp` | Tests that the strip solve gives the lane solve's bits and recovers integer solutions |
| `sycl/level3/test_strip_solve_plan.cpp` | Tests which diagonal blocks `solves_block_by_strips` takes and the group it launches |
| `sycl/level3/compile_fused_vector_update.cpp` | Checks at compile time that FusedVectorUpdate holds no state and gates through PlannedFusion by default |
| `sycl/level3/compile_fuses_update.cpp` | Checks at compile time that FusesUpdate tells a fusing update policy from one that does not fuse |
| `sycl/level3/compile_group_solve.cpp` | Checks at compile time that SK::GroupSolve is a launch policy that holds no state |
| `sycl/level3/compile_group_solve_body.cpp` | Checks at compile time that GroupSolveBody<Block> can be copied into a launch |
| `sycl/level3/compile_in_place_opening.cpp` | Checks at compile time that InPlaceOpening launches its opening exactly when the solution is carried wider than T |
| `sycl/level3/compile_indexed_solve.cpp` | Checks at compile time that SK::IndexedSolve is a launch policy that holds no state |
| `sycl/level3/compile_indexed_update.cpp` | Checks at compile time that SK::IndexedUpdate is a launch policy that holds no state |
| `sycl/level3/compile_is_unit_diagonal.cpp` | Checks at compile time that IsUnitDiagonal tells a UnitDiagonal brick from any other |
| `sycl/level3/compile_off_diagonal_brick.cpp` | Checks at compile time that OffDiagonalBrick unwraps a UnitDiagonal brick and keeps any other |
| `sycl/level3/compile_lane_solve.cpp` | Checks at compile time that SK::LaneSolve is a launch policy that holds no state |
| `sycl/level3/compile_planned_fusion.cpp` | Checks at compile time that SK::PlannedFusion is a launch policy that holds no state |
| `sycl/level3/compile_planned_solve.cpp` | Checks at compile time that PlannedSolve holds no state |
| `sycl/level3/compile_right_hand_side.cpp` | Checks at compile time that RightHandSide addresses unknown (s, v) by its strides at compile time |
| `sycl/level3/compile_running_subtraction.cpp` | Checks at compile time that RunningSubtraction holds no state |
| `sycl/level3/compile_scaled_opening.cpp` | Checks at compile time that ScaledOpening opens inside the first pass and can be copied to a device |
| `sycl/level3/compile_single_task_solve.cpp` | Checks at compile time that SK::SingleTaskSolve is a launch policy that holds no state |
| `sycl/level3/compile_substitute_fused_blocks.cpp` | Checks at compile time that substitute_fused_blocks returns the events of its launches |
| `sycl/level3/compile_substitute_in_blocks.cpp` | Checks at compile time that substitute_in_blocks returns the events of its launches |
| `sycl/level3/compile_substitute_passes.cpp` | Checks at compile time that substitute_passes appends its events to the caller's |
| `sycl/level3/compile_substitute_triangle.cpp` | Checks at compile time that substitute_triangle returns the events of its launches |
| `sycl/level3/compile_substitution_block.cpp` | Checks at compile time that SubstitutionBlock carries the accumulator of its element and can be copied to a device |
| `sycl/level3/compile_substitution_fused_solve.cpp` | Checks at compile time that SubstitutionFusedSolve<Block> can be copied into a launch |
| `sycl/level3/compile_substitution_group_solve.cpp` | Checks at compile time that SubstitutionGroupSolve<Block> can be copied into a launch |
| `sycl/level3/compile_substitution_lane_solve.cpp` | Checks at compile time that SubstitutionLaneSolve<Block> can be copied into a launch |
| `sycl/level3/compile_substitution_open.cpp` | Checks at compile time that SubstitutionOpen<double> can be copied into a launch |
| `sycl/level3/compile_substitution_solve.cpp` | Checks at compile time that SubstitutionSolve<Block> can be copied into a launch |
| `sycl/level3/compile_substitution_update.cpp` | Checks at compile time that SubstitutionUpdate<Block> can be copied into a launch |
| `sycl/level3/compile_triangle_operand.cpp` | Checks at compile time that TriangleOperand<double, Kernels::DenseBrick> can be copied into a launch |
| `sycl/level3/compile_triangular_plan.cpp` | Checks at compile time that triangular_plan.hpp gathers the plan, local memory, launch and product headers |
| `sycl/level3/compile_unscaled_opening.cpp` | Checks at compile time that UnscaledOpening opens inside the first pass and can be copied to a device |
| `sycl/level3/test_chained_sweep_plan.cpp` | Tests the blocks, vector groups, tickets, flags and local bytes of a block sweep, also for a larger local memory, a size that leaves compute units idle, a card with fast FLOAT64 units and a kernel the device gives a smaller group, the devices that run none, the flags a caller leases for one and the steps a flag covers |
| `sycl/level3/test_block_walk.cpp` | Tests the blocks, spans and reached steps a BlockWalk names |
| `sycl/level3/test_product_update_threshold.cpp` | Tests when a block's trailing update runs as a matrix product |
| `sycl/level3/solve_profiles.hpp` | Gives the hand-built device profiles the solve plan tests share |
| `sycl/level3/test_solve_launch.cpp` | Tests the choice of how a block's solve is launched, and whether a one-vector update fuses |
| `sycl/level3/test_solve_local_memory.cpp` | Tests the local bytes a group solve and a lane solve request, and the panels planned against them |
| `sycl/level3/test_triangular_solve_plan.cpp` | Tests the block plan of a triangular solve on a CPU and a GPU profile |
| `sycl/level3/test_triangular_system.cpp` | Tests the decoding of a TRSM call into the steps and vectors of one substitution |
| `sycl/level3/test_trsm.cpp` | Tests the blocked SYCL trsm against the reference trsm on the host device, a non-unit diagonal against the solution it was built from, and a batch of two |
| `test_blas.cpp` | Tests that the level 3 kernels reached through blas.hpp, the reference one and the SYCL one, give the hand value of a small update |
| `compile_blas.cpp` | Checks at compile time that blas.hpp alone reaches a reference and a SYCL kernel of each BLAS level |
| `compile_blas_kernels_log_category.cpp` | Checks at compile time that the log category names its module and project |
| `test_blend_index.cpp` | Tests the beta blend of an updated value with its prior value, real and complex, against hand-derived values |
| `test_blend_store.cpp` | Tests that BlendStore writes alpha * sum + beta * c at the element its access names |
| `test_matrix_vector_index.cpp` | Tests the extent, band-length and row-window math of the matrix-vector kernels against hand-derived values |
| `test_rank_k_factor.cpp` | Tests that second_factor swaps the steps of op(Y) and conjugates it once more under Conjugated |
| `test_rank_update_index.cpp` | Tests the layout offset, work-item split and triangle tests of the rank updates against hand-derived values and an element cover |
| `test_rotm_index.cpp` | Tests the ROTM flag test and pair transformation against hand-derived values |
| `test_triangular_solve_index.cpp` | Tests the block walk, trailing range and stream split of the blocked triangular solves against hand-derived values and a cover check, and the split of the reached steps at the block a fused launch solves |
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
| `test_rank_one_term.cpp` | Tests that `row(i).update(a, j)` of RankOneTerm adds (alpha * x_i) * Conj::apply(y_j) to a, on Gaussian integers under both policies, through strides |
| `test_rank_two_term.cpp` | Tests that `row(i).update(a, j)` of RankTwoTerm adds the symmetric and the Hermitian two-vector term to a, on Gaussian integers, through strides |
| `test_rank_update_split.cpp` | Tests `rank_update_split_of` on hand-worked GER and lower triangle updates: the axis and join, the maps of A by lines or by a panel, of x as a band or whole and of y whole, the cost of a dense row, and the trapezoid cost of a triangle whose balanced cut of two parts is row 3 of 4, not the middle row |
| `test_row_product_split.cpp` | Tests `row_product_split_of` on hand-worked dense, band and mirrored products: the axis, the maps of A by lines or whole, of x whole and of y by entries, the cost of a row, and a mirrored dense, packed or band A read whole |
| `test_row_span.cpp` | Tests that RowSpan holds a first column, a count and a cursor, and gives one past its last column |
| `test_subtract_store.cpp` | Tests that SubtractStore writes the prior value less the sum at the named element, the prior widened and the result rounded once |
| `test_triangle_cells.cpp` | Tests that TriangleCells covers the whole square, holds one triangle with its diagonal, and gives the element and offset of a work-item pair |
| `test_triangle_window.cpp` | Tests that TriangleWindow clips a row window to the upper or lower triangle with the diagonal kept, and forwards every read to the wrapped brick |
| `test_unit_diagonal.cpp` | Tests that UnitDiagonal reads one on the diagonal without a load and every other element and window from the wrapped brick, and so does its transpose |
| `sycl/level2/test_group_rows.cpp` | Tests that GroupRows folds each row in one work-group over its window, in a fixed order, and stores each sum once at column zero |
| `sycl/level2/test_padded_group_rows.cpp` | Tests that PaddedGroupRows folds the first length terms of each row, a term past the window being zero, and stores each sum once |
| `sycl/level2/test_per_item_rows.cpp` | Tests that PerItemRows folds each row ascending from zero in one work-item and stores each sum once at column zero |
| `sycl/level2/test_mirrored_tiles.cpp` | Tests that the tile-once symv, hemv, spmv and sbmv match the reference for every layout and triangle at orders that leave partial tiles, repeat their bits, that mirrored_product_workspace holds one column per tile, and that mirrored_takes_row_product and mirrored_product_lease choose the row product for a stored triangle of at most 1 MiB |
| `sycl/level2/test_rank_update.cpp` | Tests that rank_update adds the term of every cell its Cells hold, in dense triangles, full matrices and packed triangles, and strips the diagonal's imaginary part under Conjugated |
| `sycl/level2/test_row_product.cpp` | Tests that row_product gives the host-loop product of a dense matrix and the hand-worked product of a band in each of the three row shapes |
| `sycl/level2/test_row_shape.cpp` | Tests that choose_row_shape picks the row-product shape from the storage axis, the rows and the row length, and that tiled_rows_for sizes TiledRows, its lanes on a GPU filling the last wave |
| `sycl/level2/test_row_terms.cpp` | Tests that RowTerms gives the window of a row and adds each term op(A)(row, k) * x(k) to a sum, by coordinates and by cursor over a dense, a band and a packed brick |
| `sycl/level2/test_tiled_rows.cpp` | Tests that TiledRows folds every row of a dense, band, packed or unit triangular brick to the host's sum at orders that leave partial blocks and slices, repeats its bits, and stores each live row once |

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

