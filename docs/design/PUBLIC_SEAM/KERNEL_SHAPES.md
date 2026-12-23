# Kernel shapes

A page of [public seam](README.md). It says which launch shapes the level 2 and level 3 bricks
gain, so that the routines on them fill the device. The reductions are the subject of
[kernel throughput](../KERNEL_THROUGHPUT/README.md).

## The problem

Measured against the vendor library at order 4096, with the cause read from the code:

| Routine | Behind by | Cause |
| --- | --- | --- |
| tpmv | 5 times | `PerItemRows` always: 4096 work-items, under two warps on each unit, each walking a row alone |
| gemv and trmv, rows not contiguous | 3 times | The same fall back to `PerItemRows` |
| symv, spmv | 2 times | The mirrored brick reads every element twice, half of them across the stored axis |
| trsv | 3.4 to 5.5 times | 63 dependent launches for 32 blocks; one work-group solves while the rest of the device is idle |
| trsm, as many right-hand sides as rows | 12 times in FLOAT32 | The block solve runs one work-item per vector at under two warps on each unit, reading across the stored axis |
| trsm, 8 right-hand sides, RowMajor FLOAT64 | 2 times its ColumnMajor twin | A warp of the group solve reads 32 rows one row apart |
| gemm, five convolution shapes | 1.2 to 1.9 times | Fewer tiles than the device has units |

The products of the fifteen convolution shapes together take 7.30 ms here and 7.02 ms in the vendor
library; this library leads on seven of them.

## The ruling

Each cause is removed in the brick or the core that holds it. The substitution core serves TRSM,
TRSV, TBSV and TPSV; the row product serves every level 2 product; the product executor serves
GEMM, SYMM, SYRK, SYR2K and the trailing update of TRSM.

A solve keeps the order of its subtractions wherever this page does not say otherwise, so its
results stay as they are.

Inverting the diagonal blocks and multiplying by the inverses is set aside. It is not backward
stable, and on the exact integer data the tests use, the inverse of a block overflows.

Work-groups of one launch may wait on each other, ruled on 2026-12-15, under two conditions. A
group waits only on groups that drew a smaller ticket, so only on groups that have begun. And the
launch is one whose groups are guaranteed to progress: the device reports `parallel` or
`concurrent` work-group progress at root-group scope, or the launch holds no more groups than
`max_num_work_groups` allows and runs with root-group synchronisation, which places every group
on the device at once. Any other launch keeps the paths below. [Solve sweeps](SOLVE_SWEEPS.md) and
[GEMM decomposition](GEMM_DECOMPOSITION.md) use it.

## The design

### Rows in tiles

`TiledRows` is a third shape of the row product, beside `GroupRows` and `PerItemRows`. A work-group
owns a block of rows; a lane is a row, so a read down the stored axis coalesces; the warps of the
group split the columns, and their slices are added in a fixed tree. One selector chooses among the
three shapes from the layout and the order, and the four routines that choose today call it.

### A mirrored product that reads the triangle once

The symmetric brick reads each stored tile once and uses it for both the product and its mirror.
The partials of a tile go to a workspace of one column per tile row, and a second pass adds them in
tile order.

### A block solve for many vectors

A third launch policy of the substitution core, beside the group solve and the indexed solve: one
work-group solves the block for a group of vectors, a lane is a vector, and the block's triangle is
staged in local memory by panels of rows, so a lane keeps its running sum in a register from one
panel to the next. Each vector's subtractions keep their order. The plan takes it on a device that
is not a CPU, for 32 vectors or more, when the vectors times the block width exceed the work-items
the device holds.

### Staged panels in the group solve

The group solve stages the block's triangle in local memory by panels, loaded along the stored
axis, and its lanes read the panel. The order of subtractions is unchanged.

### A solve and its update in one launch

For one right-hand side there is one launch for each block. In the launch of block `k` the solving
group first applies block `k - 1` to its own rows and then solves block `k`, while the other groups
apply block `k - 1` to the rows beyond. No group waits on another: what a launch reads was written
by an earlier launch or by the same work-item, and its writes are disjoint. A row takes the terms
of block `k - 1` and then its own block's, as the unfused solve does, so the bits are the same. A
solve of 32 blocks takes 32 launches where it took 63. Handing a block to the next through a flag
inside one launch needs a guarantee of forward progress between work-groups; where the device gives
one, [solve sweeps](SOLVE_SWEEPS.md) does it, and this form stays for every other device.

### A recursive solve over the product executor

`substitute_in_blocks` halves the triangle down to the block width; each level's update is one
product whose depth is half the level, so the products run at the rate of a square one. Under the
indexed update the recursion keeps each row's order and the bits. Under the product update the sum
order follows the recursion, so results on data that is not exact move within the bound of
substitution.

### A product split in depth by tile

When a product has fewer tiles than the device has units and enough depth, each tile's depth is
cut into 2 to `K_MAX_DEPTH_SLICES` (512) slices of at least 256 steps that run as separate groups,
and the slices are added in slice order (`gemm_depth_slice_plan.hpp`). A product whose tiles reach
the unit count keeps its plan. HALF partials are stored in `float`, so HALF is sliced as the other
types are (phase 10).

The five convolution shapes that lag took the depth slice plan before this page, with up to 313
slices, so too few tiles was not their cause. The cap is a change of plan whose effect is not
known until it is measured.

## What is not decided here

- The vector count at which the trailing update goes to the product executor,
  `K_PRODUCT_UPDATE_VECTORS`, is not measured.
- What one dependent launch costs on this backend. The estimate of 8 to 15 microseconds is an
  inference; a timeline of `trsv` at order 4096 gives it.
