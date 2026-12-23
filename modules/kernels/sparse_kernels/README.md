# sparse_kernels

The reference and SYCL kernels of the sparse routines, the CSR pattern and index list views, the
structure checks, and the `*_index.hpp` headers that hold the index math the kernels share. Those
headers include no SYCL header and run on the host and in a kernel; the SYCL kernel and the reference
kernel of a family call the same function. The module is internal: its headers are not installed. `modules/kernels/README.md`
holds the notes of each kernel.

It depends on `core`, `support`, `blas_seam_kernels` and `blas_kernels`. Its headers are included as
`<SushiBLAS/sparse_kernels/<name>.hpp>`.

| File | Declares |
| --- | --- |
| `csr_pattern.hpp` | CsrPattern, how a kernel reads the rows and columns of a CSR matrix |
| `csr_row_lanes.hpp` | `csr_row_lanes`, `K_CSR_FEWEST_ROW_LANES` and `K_CSR_ENTRIES_PER_LANE`: the power-of-two lanes of a sub-group that sum one row of the untransposed product, four entries of the mean row length a lane |
| `csr_row_fold.hpp` | `csr_row_fold<Term>`, the fold of the stored entries of one CSR row that `spmv` and `spmm` without a transpose share |
| `index_list.hpp` | IndexList, how a kernel reads the stored positions of a sparse vector |
| `rhs_index.hpp` | The split of a flat product index into a matrix row and a right-hand side, shared by the host and the device |
| `row_block_index.hpp` | The row-block count, the block targets and boundaries, and the partial-sum index of the scattering products |
| `triangle_index.hpp` | The stored-triangle test and the substitution row order of the triangular kernels |
| `reference/level1.hpp` | The reference kernels of the sparse-dense level 1 routines |
| `reference/spmm.hpp` | The reference kernel of the product of a sparse matrix and a dense matrix |
| `reference/spmv.hpp` | The reference kernel of the sparse matrix-vector product |
| `reference/spsymv.hpp` | The reference kernel of the symmetric and Hermitian sparse matrix-vector product |
| `reference/sptrsv.hpp` | The reference kernel of the sparse triangular solve |
| `reference/structure.hpp` | The host checks of the structure a sparse kernel takes on trust |
| `sparse.hpp` | Includes every sparse kernel, reference and SYCL |
| `sparse_row_product_split.hpp` | `sparse_row_product_split_of`, the split of the sparse row product brick, with `sparse_vector_product_shape`, `sparse_matrix_product_shape`, `row_offsets_map`, `whole_array_map` and `mean_row_entries` |
| `sycl/csc_gather.hpp` | `CscGatherOperands` and `gather_columns`, the transposed product over a `CscView`: one work-item an output element, its column's entries in ascending row |
| `sycl/csc_solve_rows.hpp` | `CscSolveRows`, the rows of a transposed matrix as a solve reads them: the columns of a `CscView`, each in solve order |
| `sycl/csc_view.hpp` | `CscEntry`, `CscViewLayout`, `CscView`, `csc_view_layout` and `build_csc_view`: the column view of a CSR matrix built in scratch, entries counted and placed with atomics, then each column sorted by row (insertion up to `K_CSC_INSERTION_LENGTH`, 32, entries, a heap above); no layout past 32-bit counts |
| `sycl/csr_solve_rows.hpp` | `CsrSolveRows`, the rows of an untransposed matrix as a solve reads them from its CSR arrays |
| `sycl/level1.hpp` | The SYCL kernels of the sparse-dense level 1 routines |
| `sycl/row_blocks.hpp` | The row-block scatter that `spmv` and `spmm` with a transpose and `spsymv` share: the profile lookup, `scatter_block`, its launch and the fold launch |
| `sycl/solve_row.hpp` | `SolveRow` and `SolveTerm`, where the entries of a row lie and one of them |
| `sycl/spmm.hpp` | The SYCL kernel of the product of a sparse matrix and a dense matrix, `csr_spmm_rows`, its untransposed rows over a `RowRange`, and `spmm_by_columns`, the transposed product over a column view |
| `sycl/spmv.hpp` | The SYCL kernel of the sparse matrix-vector product, `csr_spmv_rows`, its untransposed rows over a `RowRange`: off a CPU, rows of a mean length above 8 take `csr_row_lanes` lanes each and sum in a fixed tree, and other rows take one work-item each; and `spmv_by_columns`, the transposed product over a column view |
| `sycl/spsymv.hpp` | The SYCL kernel of the symmetric and Hermitian sparse matrix-vector product |
| `sycl/sptrsv.hpp` | The SYCL kernel of the sparse triangular solve: the window sweep for an untransposed solve of more than one row off a CPU, else one `single_task` |
| `sycl/sptrsv_by_columns.hpp` | `sptrsv_by_columns`, the transposed solve: a column view built in scratch, then the window sweep over it |
| `sycl/sptrsv_levels.hpp` | `SptrsvLevelSchedule`, the level schedule a caller builds once from a host-readable pattern and holds across solves, and `sptrsv_by_levels`, its solve with no host wait |
| `sycl/sptrsv_sweep.hpp` | `SptrsvSweepPlan`, `plan_sptrsv_sweep` and `sweep_sptrsv`: the solve one window of 32 rows, or of the sub-group width, after another in one work-group, each row taking its terms in the order its `CsrSolveRows` or `CscSolveRows` gives them |

`spmv`, `spmm` and `spsymv` end in `BlendStore`, the store of `blas_kernels/blend_store.hpp` that writes `alpha * sum + beta * c` and never reads `c` when beta is zero.

Kernels with nothing to move: `sycl/level1.hpp` keeps only a load and a store per stored entry, and the
position it reads is `IndexList::at`, tested in `test_index_list.cpp`.

## The split of the sparse row product

`sparse_row_product_split_of` states the split of SpMV and SpMM without a transpose as data: the
rows of the result, grain 1, join none. `csr_spmv_rows` and `csr_spmm_rows` take a `RowRange`
(from `blas_kernels/sycl/level2/row_product.hpp`), and `spmv` and `spmm` call them over every row,
so a whole run and a part run the same code.

Which stored entries a row holds is in the row offsets, and no range map can name bytes that
depend on the data. A part of rows [a, b) therefore reads:

- the row offsets [a, b], one window of two offsets per row (`row_offsets_map`);
- the column indices and the values whole (`WholeMap`, `whole_array_map`);
- the dense operand, x or B, whole;
- its rows of the result, read too when beta is not zero.

Two things follow. Every device that takes a part holds the whole matrix: both entry arrays and
the dense operand travel to it whatever its share of rows. And the cost model sees rows, not
stored entries: a row is charged `mean_row_entries`, nnz / rows rounded up, times 2 * rhs
operations, plus the bytes of that many values, indices and dense elements, one offset and its
result row. A part of r rows that holds e entries is charged r * ceil(nnz / rows) entries, wrong by
e - r * ceil(nnz / rows); on a matrix whose rows differ in length, such as one dense row among
short ones, the part that holds the long row is underpriced by up to its length, and the parts
come out unevenly loaded.

The overlapping windows of `row_offsets_map` count each inner offset twice in the bytes a part is
charged for moving: one index per row too many.

| Storage or form | Split |
| --- | --- |
| CSR, `spmv` and `spmm` without a transpose | Rows of the result, as above |
| CSR, `spmv` and `spmm` with a transpose | Runs whole: a row of the result is a column of A, which the column view gathers from every stored row, or the scatter partials past 32-bit counts |
| CSR one-triangle, `spsymv` and `sphemv` | Runs whole: a row of the result also reads the column of the stored triangle, so a part writes rows outside its own |
| CSR triangular, `sptrsv` | Runs whole: each row of the solution reads rows solved before it |

CSR is the only sparse matrix storage `sparse_storage` holds; no other format exists to cut.

