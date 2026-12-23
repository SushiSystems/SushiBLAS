# linalg_kernels

The reference and SYCL kernels of the dense solvers. The module is internal: its headers are not
installed.

It depends on `arithmetic`, `launch` and `reduction`. Its headers are included as `<SushiBLAS/linalg_kernels/<name>.hpp>`.

| File | Declares |
| --- | --- |
| `chunked_dot.hpp` | `chunked_dot` and `K_DOT_CHUNK`, the summation order of the reference GMRES dot products |
| `gmres_workspace.hpp` | `GmresSettings`, the stopping rule; `gmres_group_bound`, the work-groups a solve runs: one below 1 MiB of matrix (`K_GMRES_GRID_MATRIX_BYTES`), else one about every `K_GMRES_GROUP_ROWS` (32) rows of whole diagonal blocks, at most `K_GMRES_MOST_GROUPS` (1024); and `GmresLayout`, where each array of the workspace starts for that many groups |
| `linalg.hpp` | Includes every linear algebra kernel, reference and SYCL |
| `lu_index.hpp` | The LU pivot search, its singular bound and the cell coordinates of the trailing update and the solve, on the host |
| `lu_panel_plan.hpp` | `lu_panel_width` and `lu_panel_local_bytes`: the widest panel, up to `K_LU_PANEL_WIDTH` (32) columns, whose copy fits a unit's local memory, on the host |
| `reference/gmres.hpp` | The reference restarted, block-Jacobi preconditioned GMRES solve |
| `reference/lu.hpp` | The reference batched LU factorisation and its solve |
| `sycl/gmres.hpp` | The SYCL GMRES solve on `gmres_groups` co-resident work-groups, one without a counter cell: each owns a run of whole diagonal blocks, a sub-group sums each row of the product, each Arnoldi step runs classical Gram-Schmidt twice, and the groups meet at a `Launch::GridBarrier` wherever a sum crosses them, every sum in a fixed tree |
| `sycl/lu_blocked.hpp` | `lu_factor_blocked`, the batched LU that factors panels of columns in local memory and updates the trailing matrix in 4 x 4 tiles, `K_DEPTH_BATCH` (4) steps' factors loaded at once, one work-group per matrix; each step offers the next column's pivot candidates from the rows it updated |
| `sycl/lu_substitute.hpp` | `lu_substitute`, the pivoted forward and backward sweep of one column the SYCL solves share, and its diagonal steps `LuDiagonal::Divide` and `LuDiagonal::MultiplyByReciprocal` |
| `sycl/lu.hpp` | The SYCL batched LU, one work-group per matrix: `lu_factor` runs `lu_factor_blocked` when a panel fits local memory and `lu_factor_rank_one` otherwise; and its solve, one work-item per right-hand side |

Every element of a factored matrix takes its updates in ascending step order on both sides, in the
blocked factor as in the rank-one factor, so the factor depends on neither the work-group width nor
the panel width.

## Bitwise agreement

The FFT kernels of `signal_kernels` and the LU kernels here give the same bits on every
device, and the engine's native lane is held to the same bits, so a result depends on nothing but
its inputs. Three rules hold that, and the native kernels follow them too:

- None of them lets the compiler fuse a product into a sum. Each product is its own statement,
  rounded before it is added, and a block that computes opens with `SB_FP_CONTRACT_OFF`
  (`arithmetic/no_contraction.hpp`), so no build flag changes the result. A fused step a kernel
  wants is written as `sycl::fma` or `std::fma`, at the same point in both lanes; these kernels
  have none.
- Every sum has one order, fixed by the extents, whatever the work-group width.
- The FFT tables are cooked on the host, once per plan, and the device reads them rather than
  computing a sine or a cosine.

`lu_factor` flags a matrix singular on both lanes by one rule: a pivot not above
`n * eps * max|a|`, with `max|a|` taken over the input matrix before the first step and the
product formed left to right. An exact-zero test would pass a matrix singular only to rounding.
A NaN takes no part in `max|a|` on either lane: the reference folds `std::max` from zero, and the
SYCL kernel folds `Reduce::NaNIgnoringMax` through `Reduce::group_fold`, then takes `fmax` with zero.
A maximum is exact, so neither the fold order nor the group width changes it.

The SYCL GMRES has no order shared across devices. A row of its product sums in a tree over a
sub-group and each dot product in a tree over the work-group, so its bits follow the widths of the
device it runs on. Repeated runs on one device agree, and the tests compare it with the reference
within a tolerance.

The two SYCL solves run `lu_substitute`: `lu_solve` ends a backward row with
`LuDiagonal::MultiplyByReciprocal` (`x *= 1 / d`), the GMRES block-Jacobi preconditioner with
`LuDiagonal::Divide` (`x /= d`). The two steps round differently, so each caller keeps its own.
The reference kernels keep their own sweeps, written out, so a defect in `lu_substitute` cannot
pass both sides of the comparison.

The rules assume IEEE division and square root, correctly rounded, on the device. A build that
lowers either to an approximation breaks the agreement.
