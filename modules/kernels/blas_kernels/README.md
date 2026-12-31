# blas_kernels

The reference and SYCL kernels of the BLAS routines that no public seam instantiates. The module is
internal: its headers are not installed. `modules/kernels/README.md` holds the notes of each kernel;
the row-product shapes and the tile-once mirrored product are described below.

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
| `matrix_vector_index.hpp` | The output and input lengths, the band row length and the row windows of the matrix-vector kernels, for the host and the device |
| `matrix_brick.hpp` | `MatrixBrickCheck`, the compile-time check that a type keeps the matrix brick contract |
| `mirrored.hpp` | `Mirrored` and `mirrored<Conj>`, the brick that reads a symmetric or Hermitian matrix from one stored triangle |
| `mirrored_cursor.hpp` | `MirroredCursor`, the two cursors that walk a row of a `Mirrored` brick |
| `overwrite_store.hpp` | `OverwriteStore`, the store that writes the sum itself, rounded once to T |
| `packed_brick.hpp` | `PackedBrick`, the brick of a packed op(X) through `PackedAccess` |
| `packed_cells.hpp` | `PackedCells`, the cells of a rank update over the stored triangle of a packed matrix: `spr`'s and `spr2`'s |
| `rank_k_factor.hpp` | `second_factor`, the access of Conj(op(Y))^T a rank-k or rank-2k update reads as its second factor |
| `rank_one_term.hpp` | `RankOneTerm`, the term `alpha * x_i * Conj(y_j)` of GER, SYR and SPR and their Hermitian siblings; `row(i)` forms `alpha * x_i` once and its `update` adds the term of a cell |
| `rank_two_term.hpp` | `RankTwoTerm`, the term of SYR2, SPR2, HER2 and HPR2, which the reference and the SYCL kernels share; `row(i)` forms `p_i = alpha * x_i` and `q_i = Conj(alpha) * y_i` once and its `update` takes `a + p_i * Conj(y_j) + q_i * Conj(x_j)` in two fused multiply-adds |
| `rank_update_index.hpp` | The layout offset, the work-item split and the triangle tests of the rank updates and rank-k updates, for the host and the device |
| `rank_update_split.hpp` | `rank_update_split_of`, the split of the rank update: rows of A, one per unit, the maps of A and the vectors and the cost of a part's trapezoid; `general_rank_update_shape` says how GER's A and vectors are read and `lower_rank_update_shape` those of SYR and SYR2 on the lower triangle |
| `rotm_index.hpp` | The ROTM identity flag and the pair transformation the reference and the SYCL ROTM share, for the host and the device |
| `row_product_split.hpp` | `row_product_split_of`, the split of the row product: rows of y, one per unit, the maps of A, x and y and the cost of a row; `dense_row_product_shape` and `band_row_product_shape` say how GEMV's and GBMV's A is stored, and `mirrored_row_product_shape` the A of SYMV, SPMV and SBMV, which a part reads whole |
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
| `sycl/level1/level1.hpp` | The SYCL kernels of the BLAS level 1 routines: the functors `AxpyOp`, `CopyOp`, `ScalOp`, `SwapOp`, `RotOp` and `RotFromScalarsOp` that the elementwise routines launch through `Launch::strided_map` and `Launch::strided_zip_inplace` over the launch module's `contiguous_view` and `strided_view<T, 1>` (the contiguous form when both increments are 1), and the reductions with their terms `DotTerm`, `MagnitudeTerm`, `SquaresTerm` and `IndexedMagnitudeTerm`, which the whole run and the shared fold of `modules/operations/blas/README.md` both read through |
| `sycl/level1/rotg.hpp` | The SYCL kernel of ROTG |
| `sycl/level1/rotm.hpp` | The SYCL kernel of ROTM and its functor `RotmOp`, which runs through `Launch::strided_zip_inplace` over contiguous views when both increments are 1 and over `strided_view<T, 1>` otherwise |
| `sycl/level1/rotmg.hpp` | The SYCL kernel of ROTMG |
| `sycl/level2/gbmv.hpp` | The SYCL kernel of GBMV: `gbmv_rows`, `row_product` over a `BandBrick` into a `BlendStore` for a `RowRange` of rows, and `gbmv`, which runs it over every row |
| `sycl/level2/gemv.hpp` | The SYCL kernel of GEMV: `gemv_rows`, `row_product` over a `DenseBrick` into a `BlendStore` for a `RowRange` of rows, and `gemv`, which runs it over every row |
| `sycl/level2/ger.hpp` | The SYCL kernel of GER, GERU and GERC: `ger_rows`, `rank_update` over `FullCells` and `RankOneTerm`, the diagonal `Unconjugated`, for a `RowRange` of rows, and `ger`, which runs it over every row |
| `sycl/level2/mirrored_tiles.hpp` | `mirrored_product`, the symmetric product that reads each stored tile of `K_MIRRORED_TILE` once for the product and its mirror through a brick that states its stored triangle, its partials in a workspace of `mirrored_product_workspace<T>(n, longest_row)` elements, `mirrored_row_product`, the form with no workspace over a `RowRange`, `mirrored_takes_row_product`, which says which form runs, and `mirrored_product_lease`, the elements an operation leases |
| `sycl/level2/group_rows.hpp` | `GroupRows`, the row-product shape that folds one row's window per work-group |
| `sycl/level2/padded_group_rows.hpp` | `PaddedGroupRows`, the row-product shape that folds a fixed count of terms per row per work-group, zero past the window |
| `sycl/level2/per_item_rows.hpp` | `PerItemRows`, the row-product shape that folds one row per work-item in ascending column order |
| `sycl/level2/rank_update.hpp` | `Detail::rank_update`, the one kernel of GER, SYR, SYR2, SPR and SPR2 and their Hermitian siblings, over a `Cells`, a `Term` and a `Diagonal` policy, for a `RowRange` of rows; on full and triangle storage a work-item forms its row's factors once and updates `K_RANK_UPDATE_CELLS_PER_ITEM` cells of that row, a column stride apart so neighbouring items touch neighbouring cells (`rank_update_by_cells`); on packed storage it updates one cell (`rank_update_by_cell`) |
| `sycl/level2/row_product.hpp` | `row_product`, the one matrix-vector product kernel over a brick, a store and a shape, for every row or for a `RowRange` of them |
| `sycl/level2/row_reduction.hpp` | The work-group-per-row reduction `GroupRows` and `PaddedGroupRows` launch, and `RowLanes`, which adds the terms of a lane to four running sums |
| `sycl/level2/row_shape.hpp` | `RowShape`, the variant of the row-product shapes, `choose_row_shape`, the one rule that picks one from the storage axis, the rows, the columns and the longest window, and `visit_row_shape` |
| `sycl/level2/row_terms.hpp` | `RowTerms`, the row windows a row product folds and `accumulate`, which fuses the term `op(A)(row, k) * x(k)` into a running sum |
| `sycl/level2/sbmv.hpp` | The SYCL kernel of SBMV and HBMV, with and without a workspace, and `sbmv_rows` over a `RowRange` |
| `sycl/level2/spmv.hpp` | The SYCL kernel of SPMV and HPMV, with and without a workspace, and `spmv_rows` over a `RowRange` |
| `sycl/level2/spr.hpp` | The SYCL kernel of SPR and HPR: `rank_update` over `PackedCells` and `RankOneTerm`, the diagonal the conjugation policy |
| `sycl/level2/spr2.hpp` | The SYCL kernel of SPR2 and HPR2: `rank_update` over `PackedCells` and `RankTwoTerm`, the diagonal the conjugation policy |
| `sycl/level2/symmetric_product.hpp` | The SYCL symmetric matrix-vector product SBMV and SPMV share: `row_product` over a mirrored band or packed brick, for every row or for a `RowRange` (`symmetric_product_rows`), or `mirrored_product` when handed a workspace |
| `sycl/level2/symv.hpp` | The SYCL kernel of SYMV and HEMV: `row_product` over a mirrored `DenseBrick`, for every row or for a `RowRange` (`symv_rows`), or `mirrored_product` when handed a workspace |
| `sycl/level2/syr.hpp` | The SYCL kernel of SYR and HER: `syr_rows`, `rank_update` over `TriangleCells` and `RankOneTerm`, the diagonal the conjugation policy, for a `RowRange` of rows, and `syr`, which runs it over every row |
| `sycl/level2/syr2.hpp` | The SYCL kernel of SYR2 and HER2: `syr2_rows`, `rank_update` over `TriangleCells` and `RankTwoTerm`, the diagonal the conjugation policy, for a `RowRange` of rows, and `syr2`, which runs it over every row |
| `sycl/level2/tbmv.hpp` | The SYCL kernel of TBMV |
| `sycl/level2/tbsv.hpp` | The SYCL kernel of TBSV: one band sweep where `plan_band_sweep` runs it and the band is no wider than its window, else the chained sweep or the planned blocks |
| `sycl/level2/tiled_rows.hpp` | `TiledRows`, the row-product shape in which a work-group owns a block of rows, a lane a row and a slice a run of columns, the slices added in a fixed tree, `occupying_lanes`, which halves the lanes of a block while the blocks give a unit fewer than two groups and half the lanes still read a 128-byte column run, and `tiled_rows_for` |
| `sycl/level2/tpmv.hpp` | The SYCL kernel of TPMV |
| `sycl/level2/tpsv.hpp` | The SYCL kernel of TPSV |
| `sycl/level2/triangular_product.hpp` | The SYCL triangular matrix-vector product TRMV, TBMV and TPMV share: a snapshot of x, then `row_product` over a `TriangleWindow` into an `OverwriteStore` |
| `sycl/level2/triangular_solve.hpp` | The SYCL triangular substitution TBSV and TPSV share: `substitute_triangle<PlannedSolve<SingleTaskSolve>, FusedVectorUpdate<IndexedUpdate>>` over an `AccessBrick` with an `InPlaceOpening`; the overload of a whole triangle takes ticket cells and sweeps on them, and `Detail::band_solve` runs a band as one `sweep_band` |
| `sycl/level2/trmv.hpp` | The SYCL kernel of TRMV on the shared triangular product |
| `sycl/level2/trsv.hpp` | The SYCL kernel of TRSV: `substitute_triangle<PlannedSolve<IndexedSolve>, FusedVectorUpdate<IndexedUpdate>>` over a `DenseBrick` with an `UnscaledOpening`, on a strided `x`, swept on ticket cells where the device can |
| `sycl/level2/vector_snapshot.hpp` | The copy of a strided vector the in-place triangular products read |
| `sycl/level3/band_sweep.hpp` | `BandSweepKernel`, the kernel that solves a banded triangle one window of rows after another, one work-group a vector |
| `sycl/level3/band_sweep_plan.hpp` | `BandSweepPlan` and `plan_band_sweep`: whether a banded solve runs as one band sweep, the rows of its window and the local bytes of a group |
| `sycl/level3/block_walk.hpp` | `BlockWalk`, the diagonal blocks of a substitution in solve order |
| `sycl/level3/blocked_substitution.hpp` | Gathers the substitution core: includes each header of this group, so a caller includes one file |
| `sycl/level3/chained_sweep.hpp` | `ChainedSweepKernel`, the kernel that solves a triangle a block of rows a ticket, each group waiting on the flags of the chunks before it |
| `sycl/level3/chained_sweep_plan.hpp` | `ChainedSweepPlan`, `plan_chained_sweep` and `chained_sweep_flag_bound`: the blocks, vector groups, tickets, flags and local bytes of a sweep on a device, and the flags a caller leases |
| `sycl/level3/chunk_solve.hpp` | `ChunkSolve`, which solves one chunk of steps on a sub-group, a lane a row |
| `sycl/level3/chunk_subtraction.hpp` | `subtract_chunk`, which takes a solved chunk off a row below it |
| `sycl/level3/fused_vector_update.hpp` | `FusedVectorUpdate`, the update launch policy that fuses a one-vector update into the next block's solve |
| `sycl/level3/fuses_update.hpp` | `FusesUpdate`, the trait that names an update launch policy able to fuse |
| `sycl/level3/group_solve.hpp` | `GroupSolve`, the launch policy of a block as a work-group per stream |
| `sycl/level3/group_solve_body.hpp` | `GroupSolveBody`, the work-group solve of one block, and `group_solve_body`, which builds it with its local memory |
| `sycl/level3/in_place_opening.hpp` | `InPlaceOpening`, the opening that copies b into the workspace before the first pass |
| `sycl/level3/indexed_solve.hpp` | `IndexedSolve`, the launch policy of a block as a work-item per stream |
| `sycl/level3/indexed_update.hpp` | `IndexedUpdate`, the update launch policy of a work-item per unknown |
| `sycl/level3/is_unit_diagonal.hpp` | `IsUnitDiagonal`, the trait that names a brick wrapped in `UnitDiagonal` |
| `sycl/level3/off_diagonal_brick.hpp` | `OffDiagonalBrick`, the brick a loader of terms off the diagonal reads through: the one `UnitDiagonal` wraps, or the brick itself |
| `sycl/level3/lane_solve.hpp` | `LaneSolve`, the launch policy of a block as a work-item per vector |
| `sycl/level3/planned_fusion.hpp` | `PlannedFusion`, the gate that asks `fuses_vector_update` whether a solve fuses |
| `sycl/level3/planned_solve.hpp` | `PlannedSolve`, the launch policy that follows the solve launch the device plan names, and takes `StripSolve` for the lane block of a whole triangle that `solves_block_by_strips` accepts |
| `sycl/level3/product_update.hpp` | `ProductUpdate`, the trailing update of a dense substitution run as one product on `run_unscratched_product` into an `OpenedSubtractStore`, and `PlannedUpdate`, which takes it where `TakesProductUpdate` and `updates_by_product` hold |
| `sycl/level3/right_hand_side.hpp` | `RightHandSide`, the steps by vectors with their strides and the wide workspace |
| `sycl/level3/running_subtraction.hpp` | `RunningSubtraction`, the update that subtracts each term from a running value through [`multiply_add`](../../foundation/arithmetic/README.md#multiply_addhpp), whose order in a loop the OpenCL CPU compiler keeps |
| `sycl/level3/scaled_opening.hpp` | `ScaledOpening`, the opening that reads an untouched unknown as alpha * b |
| `sycl/level3/single_task_solve.hpp` | `SingleTaskSolve`, the launch policy of a one-stream block as a single task |
| `sycl/level3/staged_row.hpp` | `StagedRow`, one row's terms of a chunk of steps in local memory, and `chunk_steps`, the mask that names them |
| `sycl/level3/strip_solve.hpp` | `StripSolve`, the launch policy of a diagonal block as one work-group per 32 vectors, each item holding 4 rows of 2 vectors |
| `sycl/level3/strip_solve_plan.hpp` | `solves_block_by_strips` and the strip constants: the rows, vectors, group size and local bytes of a strip solve, and whether a device takes it |
| `sycl/level3/substitute_fused_blocks.hpp` | `substitute_fused_blocks`, the driver of one fused launch per block |
| `sycl/level3/substitute_in_blocks.hpp` | `substitute_in_blocks`, the recursive driver of a triangle in blocks, and its overload over a plan |
| `sycl/level3/substitute_passes.hpp` | `substitute_passes`, the solve of a run of block passes by halves |
| `sycl/level3/substitute_triangle.hpp` | `substitute_triangle`, the driver that wraps the brick in `UnitDiagonal` when the diagonal is one, and its overload over ticket cells, which tries `sweep_triangle` first |
| `sycl/level3/substitution_block.hpp` | `SubstitutionBlock`, what every launch of one diagonal block reads |
| `sycl/level3/substitution_fused_solve.hpp` | `SubstitutionFusedSolve`, the kernel of a block solved fused with the update before it |
| `sycl/level3/substitution_group_solve.hpp` | `SubstitutionGroupSolve`, the kernel of one stream per work-group |
| `sycl/level3/substitution_lane_solve.hpp` | `SubstitutionLaneSolve`, the kernel of a work-item per vector over staged rows |
| `sycl/level3/substitution_open.hpp` | `SubstitutionOpen`, the kernel that copies the right-hand side into the running solution, and `submit_open`, its launch |
| `sycl/level3/sweep_band.hpp` | `sweep_band`, the launch of a banded solve as one `BandSweepKernel` |
| `sycl/level3/sweep_triangle.hpp` | `sweep_triangle`, the launch of a whole solve as one `ChainedSweepKernel`, which returns nothing where the device cannot run it |
| `sycl/level3/sweep_lines.hpp` | `SweepLines` and `SweepSquare`, the loads of a square of a triangle's terms along its stored axis |
| `sycl/level3/substitution_solve.hpp` | `SubstitutionSolve`, the serial solve of one diagonal block per stream |
| `sycl/level3/substitution_strip_solve.hpp` | `SubstitutionStripSolve`, the kernel that solves a diagonal block in strips of rows held in registers |
| `sycl/level3/substitution_update.hpp` | `SubstitutionUpdate`, the kernel that applies a solved block to one unknown |
| `sycl/level3/syr2k.hpp` | The SYCL kernel of SYR2K and, under a conjugation policy, of HER2K: two products, each `plan_product` and `run_unscratched_product`, into a `TriangleStore` |
| `sycl/level3/syrk.hpp` | The SYCL kernels of SYRK and HERK: `plan_product` settled against the scratch, then `run_product` into a `TriangleStore`; a packed plan runs the `GemmPacked` variant |
| `sycl/level3/triangle_operand.hpp` | `TriangleOperand`, the triangle a substitution solves against |
| `sycl/level3/triangle_store.hpp` | `TriangleStore`, the store that writes one triangle of C for SYRK, HERK, SYR2K and HER2K |
| `sycl/level3/triangular_plan.hpp` | Includes the four headers below |
| `sycl/level3/triangular_solve_plan.hpp` | `TriangularSolvePlan`, `TrailingUpdate`, `plan_triangular_solve` and `plan_vector_solve`, the diagonal block size of a triangular solve on a device, and `resident_work_items` |
| `sycl/level3/solve_local_memory.hpp` | `group_solve_local_bytes` and `lane_solve_local_bytes`, the local bytes a solve launch requests, `solve_local_budget`, and the panel sizes `group_panel_columns` and `lane_panel_rows` |
| `sycl/level3/solve_launch.hpp` | `solves_block_by_group`, `solves_block_by_lanes`, `choose_solve_launch` with `SolveLaunch`, and `fuses_vector_update` |
| `sycl/level3/product_update_threshold.hpp` | `updates_by_product` with `K_PRODUCT_UPDATE_VECTORS` |
| `sycl/level3/triangular_system.hpp` | `TriangularSystem`, the one substitution every side and flag of TRSM decodes to |
| `sycl/level3/trsm.hpp` | The SYCL kernel of TRSM: `substitute_triangle<PlannedSolve<IndexedSolve>, PlannedUpdate>` over a `DenseBrick` with a `ScaledOpening`, swept on ticket cells below `K_PRODUCT_UPDATE_VECTORS` vectors where the device can |
| `sycl/level3/unscaled_opening.hpp` | `UnscaledOpening`, the opening that reads an untouched unknown as b |
| `sycl/level3/window_solve.hpp` | `solve_window`, which solves a window of rows on one work-group with `ChunkSolve` and `subtract_chunk` |

## Row-product shapes

The tiled shape, `Detail::TiledRows` in `tiled_rows.hpp`, gives a work-group a block of rows.
Local item l takes row `block * lanes + l % lanes` and column slice `l / lanes`, so the lanes of
one sub-group are consecutive rows and a read down a column of op(A) coalesces. The block's
columns are the union of its rows' windows, cut into `slices` runs of equal length; each item folds
its row's part of its run in ascending column order, and the slices are added in a halving tree
through local memory. The order of a row's sum depends on `lanes`, `slices` and the windows of the
block's rows, never on timing. On a CPU `tiled_rows_for` takes a lane per item of the device's
sub-group. On a GPU `occupying_lanes` keeps the sub-group's width unless the blocks would give a
compute unit fewer than `K_TILED_GROUPS_PER_UNIT`, two, groups; it then halves the lanes while half
of them still read `K_TILED_COLUMN_RUN_BYTES`, one 128-byte line, of a column. 4096 rows of 16-byte
elements take 16 lanes, 256 blocks for 80 units; FLOAT32 keeps 32 lanes at every row count. A slice takes as many runs as the work-group width allows, no more than
the row holds `lanes`-wide runs. Each item of every row shape adds its terms through
`RowTerms::accumulate`, the product fused into the sum, four FMAs for a complex term.

`choose_row_shape` returns a `RowShape`, a `std::variant` of `PerItemRows`, `GroupRows`,
`PaddedGroupRows` and `TiledRows`, each holding only its own geometry; `visit_row_shape` calls a
visitor with the one it holds. The rule reads the brick's `contiguous_rows()` and
`contiguous_columns()`, the rows, the columns, the longest window and the element's bytes:

| Storage | Shape |
| --- | --- |
| A column is contiguous and a row is not | `TiledRows`; on a GPU whose blocks would be fewer than its compute units, a work-group shape when the row is long enough |
| Any other | A work-group shape when the row is long enough, else `PerItemRows` |

The work-group shape is `GroupRows` when the longest window spans every column, and
`PaddedGroupRows` when it is narrower, as for a band. A row of `op(A)` is contiguous for row-major
storage without a transpose and for column-major storage with one; a column is contiguous in the
other two cases, and for a band or a packed matrix stored by columns. A mirrored brick reads half
of each row along each axis and answers neither. gemv, gbmv, symv, trmv, tbmv, tpmv, sbmv and spmv
all call it.

## The split of the row product

`row_product` takes a `RowRange`: a whole run passes every row, a part of a split passes its own,
and `RowTerms` and the store add the range's first row to each local row, so a part computes each
of its rows as the whole run does. `row_product_split_of` states the split: the rows of y, cut on 1,
join none. A part reads its stored lines of A when a row of `op(A)` is a stored line (row-major
without a transpose, column-major with one) and all of A otherwise, all of x, and reads and writes
its entries of y. A row costs two operations per term and the bytes of its terms and its entry of
y; x is read once per part. An increment of x or y must be above zero.

GEMV and GBMV state this split through `dense_row_product_shape` and `band_row_product_shape`.
SYMV, SPMV, SBMV and the Hermitian kin state it through `mirrored_row_product_shape` when they
run `mirrored_row_product`, which takes a `RowRange` as `row_product` does; `symv_rows`,
`spmv_rows`, `sbmv_rows` and `Detail::symmetric_product_rows` are its forms over a range. A
mirrored part reads A whole, `stored_lines` lines of `line_elements` (n lines of n for SYMV, one
run of n(n + 1)/2 for SPMV, n lines of k + 1 for SBMV), because row i reads the stored column i
of the other triangle. A row costs `longest_row` terms. `mirrored_takes_row_product<T>` is the one
test of which form runs: the operation leases `mirrored_product_lease<T>` elements, none when the
test holds, and states a split only when it holds, and the kernel's `mirrored_product` runs the
row product when it is given no workspace. The test holds when the stored triangle, `n` rows of
`(longest_row + 1) / 2` elements, takes at most `K_MIRRORED_ROW_PRODUCT_BYTES`, 1 MiB: the row
product reads it twice, the second time from cache, in one kernel with no workspace, where the
tile product spends a second launch on it. An SBMV of order 8192 and band 8 in FLOAT32 stores
295 KB and runs as the row product.

These row products run whole:

| Kernel | Why |
| --- | --- |
| `trmv`, `tbmv`, `tpmv` | They overwrite x from a snapshot of x; a part would write entries another part still reads |
| `symv`, `spmv`, `sbmv` and the Hermitian kin with a workspace | `mirrored_product` writes a tile's mirrored column into rows outside the part's |

## The split of the rank update

`Detail::rank_update` takes a `RowRange`: a whole run passes every row, a part of a split its own,
and the launch covers the range's rows on the axis `rows_are_slow()` of the `Cells` names, so a part
updates each of its cells as the whole run does. `rank_update_split_of` states the split: the rows of
A, cut on 1, join none. A part reads and writes its stored rows of A, a window of each line when
rows are lines and a panel of each column when they are not; for a triangle the rows hold cells
outside it, which the part leaves as they were. GER reads x as the part's band, because cell (i, j)
reads x(i) only, and y whole, because every row reads all of y. SYR and SYR2 read x, and y, whole:
cell (i, j) reads entry j as well as entry i. A dense row costs `cell_operations` per cell and 2
element sizes per cell read and written; row u of the lower triangle holds u + 1 cells, stated
through the cost's `slope` term, so the partitioner balances parts by their trapezoid area. Each
whole vector is read once per part.

These rank updates run whole:

| Kernel | Why |
| --- | --- |
| `syr`, `syr2` and the Hermitian kin on the upper triangle | Row u holds n - u cells, a cost that falls down the axis, and the runtime's cost term has no negative slope |
| `spr`, `spr2` and the Hermitian kin | Row u of a packed triangle is either spread over the stored columns or one run that starts at an offset quadratic in u, in every layout and triangle; no `BandMap`, `WindowedBandMap`, `PanelMap` or `BoundedBandMap` steps quadratically, and a `WholeMap` write would overlap between parts |

## The one-launch block sweep

`trsv`, `tpsv`, `tbsv` of a band wider than the band sweep's window and `trsm` below
`K_PRODUCT_UPDATE_VECTORS` vectors take a `Launch::TicketCells` after their events.
`substitute_triangle` hands them to `sweep_triangle`, which plans the sweep with
`plan_chained_sweep`, counts the groups through `Launch::plan_ticketed_launch` and submits one
`ChainedSweepKernel` through `Launch::submit_ticketed`. Each group draws a ticket from
`Launch::GroupTickets` and solves one block of rows for some of the vectors. The plan takes both
sizes from the device: the most rows, up to 256, and up to 4 vectors, or 2 where a FLOAT64 or
complex value runs on units without fast doubles (`Device::has_fast_doubles`). Either shrinks until
the kernel's registers allow the group (`Launch::most_group_items`) and the device holds one on
every compute unit at once (`Launch::co_resident_groups`): blocks whose groups do not run together
are solved one after another. A group solves a sub-group chunk of rows at a time through
`ChunkSolve`, and the sub-group of each vector sets that vector's flag after it. A later block waits
on the flag of every chunk its rows read and subtracts its terms in ascending order, as the passes
do. The loads of a chunk's terms leave one round early, while the chunk before it is subtracted.
Where it returns nothing, the passes run. The protocol and the block sizes are in [solve
sweeps](../../../docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md).

TBSV takes `sweep_band` for a narrower band that `plan_band_sweep` accepts. One work-group a vector
walks the triangle in windows of at least `K_BAND_SWEEP_BASE_ROWS` (32) rows and subtracts the terms
of a row in ascending order, as the passes do. It loads a row's first terms one window ahead and
solves each window through `solve_window`. A recursive `trsm` block of a whole triangle that
`LaneSolve` would take runs `StripSolve` instead where `solves_block_by_strips` holds: each item
keeps 4 rows of 2 vectors in registers.

## The solve of one chunk

The steps of a chunk are one dependent chain: divide, hand the value to the other lanes, subtract.
Each step waits for the one before it, so its latency is the cost of the solve and a branch in it
is paid 32 times on a 32-lane sub-group. `ChunkSolve` therefore divides with
`PreparedDivisor::refined`, which has no branch, keeps each lane's dividend, and asks once at the
end whether the reciprocal covers every dividend. Where it does not, the sub-group solves the chunk
again with full divisions. A pass writes only its own registers, so running it twice has no other
effect, and both passes give the bits of the serial solve.

A dense row has a term at every step from its first one on, a band row starts later and a sparse
row has holes. `StagedRow` names the steps a row holds with one bit each, so one solve serves the
block sweep, the band sweep and the sparse sweep. A step without a term is skipped and never
subtracted as a zero, which could turn a negative zero positive.

A lane reads `K_CHUNK_TERMS` terms from local memory before it uses any of them, so their latency
overlaps. The batches are expanded at compile time from an integer sequence: a loop the compiler
leaves rolled puts the array on the stack. Every member a sweep kernel reaches is
`SUSHIBLAS_ALWAYS_INLINE`, since a member left as a call takes the kernel's address, and the entry
point then copies the kernel to the stack and reads every field back from there.

## The tile-once mirrored product

The overload of `symv` that takes a workspace, and those of `spmv` and `sbmv`, run
`Detail::mirrored_product` in `mirrored_tiles.hpp`, which reads each stored element once. It
reads any brick that states its stored triangle (`StatesStoredTriangle`): `stores_upper()`,
`stored_by_rows()`, `stored_row`, `stored_column`, `read_stored`, and the static
`mirror_element` and `diagonal_element`. `Mirrored` states it.

The first launch gives each stored tile of `K_MIRRORED_TILE` rows and columns one work-group of
`K_MIRRORED_TILE` items. The group stages the tile in local memory, each item reading along the
stored axis, then item t writes the sum of row t of the tile times `x`, and off the diagonal the
sum of the mirrored column t times `x`, each into the workspace column of that tile counted from
the first tile of the row's window. A group whose tile stores nothing returns. The second launch
gives each row one work-item that adds its columns in ascending tile order and stores the sum
through the `BlendStore`.

A row's window reaches at most `mirrored_tile_columns(n, longest_row)` tiles,
`min(ceil(n / 32), ceil(longest_row / 32) + 1)`, and the workspace holds that many columns of `n`
elements of `Accumulator<T>`: `mirrored_product_workspace<T>(n, longest_row)`. For a band of `k`
off-diagonals that is `n * (ceil((2k + 1) / 32) + 1)` at most, linear in `n`; for a dense or
packed matrix it is `n * ceil(n / 32)`. Past `K_MIRRORED_WORKSPACE_BYTES`, 256 MiB, the function
returns 0 and the product runs as the row product `choose_row_shape` picks, with no workspace: a
dense FLOAT64 matrix takes the tile path up to order 32768, a complex FLOAT64 one up to 23170.