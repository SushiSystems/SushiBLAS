# Level 2 arithmetic

A page of [public seam](README.md). It holds phases 42 and 52: the Level 2 kernels whose time goes
to arithmetic, index work or launches instead of the bytes they move. The row shapes and the mirrored
product that reads a triangle once stay on [kernel shapes](KERNEL_SHAPES.md), phases 2 and 3.

## Measured before these phases (RTX 3080 Ti)

From [the benchmarks](../../reference/BENCHMARKS.md), ColumnMajor, against cuBLAS 12.6. The floor
is the bytes the call must move at 816 GB/s; the FP64 column is the instructions a cell takes, as
the source writes them, at 447 GFLOP/s, about 223 G instructions a second on the FP64 pipe.

| Call | SushiBLAS | cuBLAS | Byte floor | FP64 pipe at the source's count |
| --- | --- | --- | --- | --- |
| `her2` 4096 COMPLEX64 | 1.082 ms | 0.560 ms | 0.33 ms (triangle read and written) | 1.05 ms (about 28 a cell) |
| `gemv` 4096 COMPLEX64 | 0.865 ms | 0.334 ms | 0.33 ms | 0.30 ms at 4 FMAs a term, 0.60 ms at 8 |
| `hemv` 4096 COMPLEX64 | 0.721 ms | 0.443 ms | 0.17 ms (triangle) | not counted |
| `spmv` (packed) 8192 FLOAT32 | 0.731 ms | 0.569 ms | 0.165 ms | not FP64 |
| `sbmv` 8192, band 8, FLOAT32 | 0.030 ms | 0.019 ms | 1 µs | not FP64 |

`her2` at COMPLEX64 matches its FP64 count to within 3 %, so it is bound by arithmetic.
`RankTwoTerm` (`rank_two_term.hpp`) loads `x_i`, `y_j`, `y_i` and `x_j` and multiplies both
products by alpha in every cell, though `alpha·x_i` and `conj(alpha)·y_i` are fixed along a row.

For `gemv` COMPLEX64 the source does not say whether its complex term compiles to the four FMAs of
`multiply_add_parts` (`arithmetic/multiply_add.hpp`) or to eight separate instructions; a SASS
count of the kernel settles it. Its grid of 128 groups also fills 80 units in two waves at 0.8.

Packed `spmv` computes the packed offset of every element from its row and column, a 64-bit
multiply and a halving (`packed_brick.hpp`). `sbmv` runs the two kernels of the mirrored product
over a band of 17 elements a row: 1 µs of bytes and two launches.

## Design

- **Row-fixed factors.** `RankTwoTerm::row(i)` forms `p_i = alpha·x_i` and
  `q_i = conj(alpha)·y_i` once, and its `update` applies `a_ij + p_i·conj(y_j) + q_i·conj(x_j)`
  in two fused multiply-adds, about 8 FP64 instructions a cell. This is the order of the reference
  BLAS `zher2`, which forms the factors per column. The reference `syr2` and `spr2` call the same
  term, so the reference and the SYCL kernels round alike. `RankOneTerm::row(i)` forms
  `alpha·x_i` once in the same way and keeps its rounding. A work-item of `rank_update` updates
  `K_RANK_UPDATE_CELLS_PER_ITEM` cells of one row, a column stride apart, so neighbouring items
  still touch neighbouring cells and the row's factors are formed once for all of them. It reads
  every cell before it writes one, since the compiler cannot prove two writes miss the next
  read. Dense storage takes four cells an item and packed storage one: four took `spr` FLOAT32
  8192 from 0.418 to 0.440 ms while `syr` gained.
- **Complex products in FMA.** `RowTerms::accumulate` adds a term into the running sum through
  `multiply_add`, four FMAs for a complex term, in `TiledRows` and `PerItemRows`; the tile
  product of `symv`, `hemv`, `spmv` and `sbmv` sums its rows and mirrors the same way. The brick
  fixes the contraction, so the compiler's floating-point model cannot move it. The `gemv` and
  `hemv` references keep their own wider accumulator as the oracle. `GroupRows` and
  `PaddedGroupRows` follow in phase 52.
- **Enough groups, whole lines.** On a GPU `occupying_lanes` picks the rows of a `TiledRows`
  block: the sub-group's width, halved only while the blocks give a unit fewer than two groups and
  half the lanes still read a 128-byte line of a column. A unit holds five or six of these
  256-item groups, so splitting rows to fill a last wave of one group a unit made a second wave:
  that rule took `trmv` FLOAT32 8192 from 0.261 to 0.325 ms with 16 lanes, and `trmv` FLOAT32
  4096, where it kept 32 lanes, kept its 0.092 ms. `gemv` COMPLEX64 4096 takes 16 lanes, 256
  blocks; FLOAT32 keeps 32.
- **`sbmv` in one kernel.** `mirrored_takes_row_product` sends a mirrored product whose stored
  triangle takes at most 1 MiB to the row product: one kernel, no workspace, the stored triangle
  read twice, the second time from cache. `sbmv` 8192 with band 8 in FLOAT32 stores 295 KB. The
  kernel's `mirrored_product` runs the row product when it is given no workspace, so the tile
  product stays testable at any order.
- **Packed `spmv`, cause not measured.** The packed `RowCursor` already steps a row's offset, and
  the tile loader's per-element offset costs under 0.1 ms by instruction count, short of the
  0.35 ms packed `spmv` FLOAT32 8192 takes over `symv` on the same tile kernel. No change is made
  until a counter profile names the cost: backlog B-218.

## Fused products in the group rows (phase 52)

`gemv` COMPLEX64 at 4096 takes 0.45 ms where a row is spread over the stored columns and 0.75 ms
where it is contiguous (`benchmark_blas_complex`, ColumnMajor, `NoTrans` against `Trans` and
`ConjTrans`, 2026-12-22). The contiguous row runs `GroupRows`, whose lane forms a product and then
adds it: eight FP64 instructions a term. 16.8 million terms at eight instructions take 0.60 ms on
the 223 G instructions a second of the FP64 pipe, and 0.30 ms at four. The rest of the 0.75 ms is
not measured.

`RowLanes` (`row_reduction.hpp`) folds a lane through `RowTerms::accumulate`, the fused step the
other row shapes use, into the same four running sums in the same order. It takes the hook
`Reduce::group_fold` offers a term that folds its own lane, so the reduction module does not change.
A term rounds once in place of twice, so the last bits of a contiguous-row product differ from those
of the earlier kernel, for real types too. They stay the same from run to run, since each row still
folds in one fixed order.

## Targets

`her2` COMPLEX64 4096 ≤ 0.45 ms, `gemv` COMPLEX64 4096 ≤ 0.40 ms and `sbmv` FLOAT32 8192
≤ 0.022 ms on the RTX 3080 Ti, every Level 2 test passing. Packed `spmv` FLOAT32 8192 ≤ 0.40 ms
waits on B-218. For phase 52, `gemv` `Trans` COMPLEX64 4096 ColumnMajor ≤ 0.50 ms.
