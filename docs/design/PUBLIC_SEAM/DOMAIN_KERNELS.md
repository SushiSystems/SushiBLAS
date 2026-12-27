# Level 2 and domain kernel throughput

A page of [public seam](README.md). It holds phases 14 to 19, 22, 23, 27, 28, and 34 for the private
kernel modules under `modules/kernels/` (`blas_kernels`, `spatial_kernels`, `blend_kernels`,
`random_kernels`, `signal_kernels`, `index_kernels`, and `sparse_kernels`).

## Bottlenecks measured before these phases (RTX 3080 Ti)

| Module and operation | Measured GPU time or rate | Roofline share | Cause in source |
| --- | --- | --- | --- |
| `blas_kernels`: `symv` / `sbmv` 8192 FP32 | 444 GB/s / 0.184 ms | 54% BW | `mirrored_tiles.hpp` uses unpadded 32x32 local tiles (32-way bank conflicts), 32 threads/group (33% occupancy), and full `tiles * tiles` grid for `sbmv` (`gemv` reaches 764 GB/s; `gbmv` takes 0.040 ms) |
| `spatial_kernels`: `upsample_bilinear_backward` FP32 / FP64 | 86 GB/s / 19.9 GB/s | 10.5% / 2.4% BW | `upsample_bilinear.hpp` recomputes `Bilinear::tap` (64-bit integer division and FP division) inside the `(h_o, w_o)` inner loop |
| `spatial_kernels`: `im2col` | 418 GB/s | 51% BW | `im2col_index.hpp` runs five 64-bit divisions per element |
| `blend_kernels`: `blend_transforms` 4x4 vs 3x4 | 238 GB/s vs 516 GB/s | 29% vs 63% BW | `blend_transforms.hpp` loops over runtime `components` and `transform_rows`, blocking unrolling and 128-bit vector loads |
| `random_kernels`: `uniform` FP32 | ~411 GB/s | 50% BW | `fill.hpp` writes 4 scalar stores per Philox block with stride-4 thread access |
| `signal_kernels`: `fft` 256 | 224.3 us | 0.1% | `fft.hpp` submits `1 + log2(N)` separate global-memory kernels |
| `index_kernels`: `add_rows` | 3.47 ms (7.26 GB/s) | 0.9% BW | `rows.hpp` launches only `table_span.cols` work-items |
| `sparse_kernels`: `sptrsv` | Stalled > 74 s (`B-180`) | n/a | `sptrsv.hpp` runs a single work-item serial sweep; `benchmark_sparse` baseline remains unmeasured until `sptrsv` level-scheduling lands |

## Mirrored symmetric Level 2 (phase 14, `blas_kernels`)

In `blas_kernels/sycl/level2/mirrored_tiles.hpp`, pad the 32x32 local tile stride to `K_EDGE + 1`
(`33` elements) to remove 32-way bank conflicts on transposed column reads `tile[t * 33 + s]`. Raise
the work-group size from 32 threads to 128 threads (`4x32` cooperative load and partial reduction;
4 warps on NVIDIA wave32, 2 wavefronts on AMD wave64). Add a `BandTileRange` policy for `sbmv` so
the launch grid covers only tiles satisfying `|tile_row - tile_col| <= ceil_div(k_band, K_EDGE)`
when `k_band < N`, dropping ~99% early-exit empty work-groups on narrow bands.

## Spatial `upsample_bilinear` and `im2col` (phase 15, `spatial_kernels`)

In `bilinear_taps.hpp` and `upsample_bilinear.hpp`, precompute `inv_scale_h` and `inv_scale_w` on
the host in a plain `BilinearScale` value struct passed to the kernel, removing floating-point
division from `Bilinear::tap`. In `upsample_bilinear_backward`, hoist column tap bounds and weights
out of the `h_o` loop (or stage `h_o` taps in registers before looping over `w_o`) and replace
64-bit index divisions with `FastDivisor32` (`GPU_VALIDATION` phase 11).

In `im2col_index.hpp`, replace the five per-element 64-bit divisions in `im2col_coord` with
`FastDivisor32` precomputed once in `im2col.hpp`, and vectorize contiguous channel or pixel writes
when `C` is aligned.

## Blend transforms specialization (phase 16, `blend_kernels`)

Add a compile-time `TransformShape<Rows, Cols>` template in `blend_transforms.hpp`, instantiated in
`blend_transforms.cpp` for `(3, 4)` and `(4, 4)` beside a generic fallback. Each specialization
unrolls the matrix-vector multiply in registers, loads aligned FP32 4x4 transform rows and
4-component points via 128-bit `sycl::vec<float, 4>`, accumulates `weights[p][j] * (M_j * point)` in
registers, and issues one 128-bit store per point.

## Random Philox coalesced 128-bit stores (phase 17, `random_kernels`)

In `random_kernels/sycl/fill.hpp`, for interior blocks where `base_ptr` is 16-byte aligned and
`block_end <= count`, pack the 4 generated values into `sycl::vec<T, 4>` (`float4` / `uint4`) and
write one 128-bit coalesced store per work-item (two `sycl::vec<double, 2>` stores for FP64). Keep
the scalar path for the final tail block (`< 4` elements). Output bits per index remain identical to
the existing Philox counter mapping.

## Work-group local-memory FFT (phase 18, `signal_kernels`)

Add a `LocalMemoryRadixFft` brick behind `FftPlan` in `signal_kernels/sycl/fft.hpp`:

- For `N <= K_LOCAL_FFT_MAX` (sized from `profile.local_mem_bytes`: `2048` FP32 complex = 16 KiB or
  `4096` = 32 KiB; `1024`/`2048` for FP64), launch one kernel per batch. Each work-group loads one
  signal (or multiple short signals when `N <= 256`) into padded local memory, performs bit-reversal
  in local memory, runs all `log2(N)` butterfly stages (fusing radix-4 pairs where `log2(N) >= 2`),
  and writes global memory once.
- For `N > K_LOCAL_FFT_MAX`, fuse the inner `log2(K_LOCAL_FFT_MAX)` stages inside the local-memory
  kernel and run only the remaining outer global stages.

## Row-blocked `add_rows` and sparse kernels (phase 19, `index_kernels` and `sparse_kernels`)

In `index_kernels/sycl/rows.hpp`, add a two-stage deterministic scatter-reduce for `add_rows` when
`index_count >= K_ADD_ROWS_SPLIT_THRESHOLD`. Stage 1 splits `index_count` into `B` contiguous chunks
(sized from `profile.compute_units` and scratch budget) and accumulates per-chunk partial tables in
scratch with no float atomics. Stage 2 folds the `B` partial tables in ascending chunk order with
vectorized `cols`. When `table_rows * cols * B` exceeds scratch, partition cooperatively across
`(row_tile, col_tile)` so every SM owns disjoint destination rows in deterministic index order.

In `modules/kernels/sparse_kernels/include/SushiBLAS/sparse_kernels/sycl/`:

1. `spmv.hpp`: add a `SubGroupPerRow` CSR path when mean nonzeros per row exceed
   `profile.sub_group_size / 2`, reducing each row across one sub-group in fixed lane order (wave32
   on NVIDIA, wave64 on AMD).
2. `spmm.hpp`: vectorize `csr_spmm_rows` across `nrhs` using `sycl::vec<T, W>` (4 floats or 2
   doubles), broadcasting each CSR nonzero across the `W` columns.
3. `row_blocks.hpp`: replace hardcoded `K_MAX_SCATTER_BLOCKS = 256` (`B-58`) with a scratch-budgeted
   block count sharing the `compute_units * waves` formula of `gemm_depth_slice_plan.hpp`.
4. `sptrsv.hpp`: partition rows into independent Kahn DAG level-sets (`B-55`, `B-180`) stored as
   `(level_offsets, level_rows)`, executing every row in each level in parallel on the device (one
   sub-group per long row, one work-item per short row).

## Vectorized spatial indexing and coalesced `window_dot_weights` (phase 22, Tier 1)

Release benchmarks after phases 15 and `KERNEL_THROUGHPUT` phase 7 revealed three spatial deficits:
`im2col` FP32 dropped from 418 to 195.4 GB/s (same 1.72 ms wall time as FP64), `bilin dx` FP32
dropped from 86 to 77–79 GB/s, and `wdot dw` FP64 dropped from 49.7 to 33.0 GB/s (FP32: 20.6 GB/s).

Phase 22 fixes all three in `modules/kernels/spatial_kernels`:

- `im2col_index.hpp` and `im2col.hpp`: select `FastDivisor32` when total output elements fit
  `uint32_t`, and vectorize 128-bit (`sycl::vec<T, W>`) loads and stores along contiguous NHWC
  `channels` when aligned (`channels % W == 0`, 16-byte aligned pointers), amortizing coordinate
  decoding by `W`.
- `bilinear_taps.hpp` and `upsample_bilinear.hpp`: store `FastDivisor32` in `BilinearScale` for
  32-bit numerator division, tighten `[first_output, end_output)` to the exact `2 * scale` non-zero
  support window, hoist column weights outside the `h_o` loop, and vectorize 128-bit along
  contiguous `channels`.
- `window_dot_weights.hpp`: replace the uncoalesced single-channel warp loop with a coalesced 2D
  channel-contiguous split-extent reduction (warps walk adjacent channels `c` for coalesced NHWC
  reads while blocks split `N * out_h * out_w` deterministically, with zero inner-loop `div64` and
  clamped valid spatial bounds, followed by a deterministic ascending-split fold).

## Vectorized `take_rows`, `blend_transforms`, and zero-copy `fft` (phase 23, Tier 1)

Three domain wins leave straightforward bandwidth on the table:

- `index_kernels/sycl/rows.hpp` (`take_rows`, 460 GB/s FP32 vs 616 GB/s FP64): `IndexedView`
  bypasses `strided_map`'s `WideInnerLoop`, falling back to scalar elements and rereading
  `index[r]` per column. Add a dedicated 128-bit vectorized row-gather kernel for contiguous rows
  (`row_stride` aligned to `W`, `col_stride == 1`) that reads `index[r]` once per vector step.
- `blend_kernels/sycl/blend_transforms.hpp` (`blend 4x4`, 596 GB/s): specialize `influences == 4`
  to load all four `indices` and four `weights` once per point via 128-bit loads before the unrolled
  transform loop.
- `signal_kernels/sycl/fft.hpp` (`fft 256`, 59 us): fuse out-of-place `input` reading directly into
  the local-memory bit-reversed load of `run_power_of_two` for 1-D `ComplexToComplex` transforms,
  removing the separate `h.memcpy(output, input)` submission and DRAM pass.

## Tier 2 planned phases (pending Tier 1 profiling and owner approval)

- **Phase 27 (Deterministic inverted-index `add_rows`):** Replace the `O(row_tiles * N_rows)` index
  scan and global RMW in `rows.hpp` (26.3 GB/s) with a stable counting/radix invert of `(index[r],
  r)` followed by a coalesced 128-bit register-accumulated gather in ascending `r` order (~450–600
  GB/s target).
- **Phase 28 (Radix-4/8 Stockham and Bailey 4-step FFT):** Add SMEM bank padding, radix-4/8
  register butterflies, warp-shuffle FFT for `N <= 256`, and 2D Bailey 4-step factorization
  (`256x256`) for `N > 4096` in `fft.hpp` (3x to 8x target).

## Known gaps and next target (phase 34, `sparse_kernels`)

Full-suite RTX 3080 Ti benchmarks on 2026-12-14 ([benchmarks](../../reference/BENCHMARKS.md)) show
that `spmv` over the explicitly transposed CSR (`spmv_at`) reaches 375.5 GB/s (FP32) and 428.0 GB/s
(FP64) at 1M rows, while the transposed and triangular routines run thousands of times slower.
`benchmark_sparse` builds an n x n matrix of 16 entries a row for the products and a lower band of
16 entries a row for `sptrsv` (`tests/operations/sparse/benchmark_sparse.cpp`):

| Operation (1M rows) | Measured median | Effective bandwidth | Cause in the source |
| --- | --- | --- | --- |
| `spmv_t` FP32 / FP64 | 298.4 / 338.9 ms | 0.48 / 0.64 GB/s | `scatter_block_count` allows 2 partials an entry, so 2 x 16M / 1M = 32 blocks: 32 work-items in all, each walking 524 288 entries one after another (`row_block_index.hpp`, `sycl/row_blocks.hpp`) |
| `spmm_t` FP32 | 1262.9 ms | 0.16 GB/s | The same 32 blocks times 8 columns, each reading its rows of A once per column |
| `sptrsv` FP32 | 4147.7 ms | 0.03 GB/s | The band makes row i depend on row i - 1, so the levels number the rows and the solve runs as one `single_task` (`sycl/sptrsv.hpp`), 3.96 us a row; the levels are also built on the host on every call |

Phase 34 replaces both in `modules/kernels/sparse_kernels`:

- For `spmv_t` and `spmm_t`, a column-major CSC view is built in scratch on every call
  (`build_csc_view`, `sycl/csc_view.hpp`): each row counts its entries into their columns with
  atomics, a scan turns the counts into starts, a second atomic pass places the entries, and each
  column is then sorted by row, by insertion up to `K_CSC_INSERTION_LENGTH`, 32, entries and by a
  heap above. The sort puts back the ascending row order the atomics lose, so each destination adds
  its source rows in ascending order. The counting sort of `modules/foundation/graph_primitives`
  is a launch of its own and no kernel header calls it. `spmv_by_columns` and `spmm_by_columns`
  then gather, one work-item an output element (`sycl/csc_gather.hpp`). A matrix whose counts pass
  32 bits keeps the scatter partials. A view a caller holds across calls is not built.
- For `sptrsv`, every untransposed solve of more than one row off a CPU runs the window sweep
  (`plan_sptrsv_sweep`, `sycl/sptrsv_sweep.hpp`): windows of 32 rows, or of the sub-group width
  when it is wider, one group for the solve. The transposed solve stays one `single_task`.
  `SptrsvLevelSchedule` (`sycl/sptrsv_levels.hpp`) holds a level schedule a caller builds once
  from a host-readable pattern, its device copy freed when it goes, after its last solve ends, and
  `sptrsv_by_levels` runs it without a host wait; the `sptrsv` entry builds no schedule of its own.

`spmv` itself has two faults the same table shows at 131K rows (286.4 GB/s): the sub-group path
needs `nnz > (sg / 2) x rows` (`sycl/spmv.hpp`), and 16 entries a row on a 32-lane sub-group
equal that bound, so the matrix takes the item-per-row path, whose neighbouring items read rows 64
bytes apart. A row takes `csr_row_lanes` lanes, the power of two at or above a quarter of the
mean row length (`K_CSR_ENTRIES_PER_LANE`, 4) and at most the sub-group, with the sum in a fixed
tree over them, so a sub-group holds `sg / lanes` rows; a mean of 8 or less keeps one item a row
(`K_CSR_FEWEST_ROW_LANES`, 4). Four lanes of FLOAT64 read a whole 32-byte sector of a row's
values each step, and the rows of a sub-group read 8 neighbouring elements of x where 16 lanes
read 2. Sixteen lanes, one entry each, took `spmv` FLOAT64 1M from 0.510 to 0.666 ms. There x is
8 MB, over the 6 MB L2, and the benchmark's matrix reads each line of x from rows 7919 apart;
sixteen lanes a row keep about 7.7K rows in flight, too few to span that distance, so a line of x
is likely fetched from DRAM more than once. Four lanes keep four times the rows in flight; their
measurement tests this account. The 16-entry matrices take 4 lanes, eight rows a sub-group. A
row that changes path changes its bits within the bound of its sum, and repeated runs still agree.
`spmm` reads every entry of A once per right-hand side; one item takes all 8 columns of its entry.
