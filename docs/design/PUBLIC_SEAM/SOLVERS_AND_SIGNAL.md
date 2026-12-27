# Dense solvers, transforms and fills

A page of [public seam](README.md). It holds phases 43 and 44: the LU factorisation and GMRES of
`linalg_kernels`, and the FFT, the 1-D convolution and the normal fill of `signal_kernels` and
`random_kernels`. Each runs on a few units or rereads its input, so the device sits idle or waits on
memory it has read before.

## Measured before these phases (RTX 3080 Ti)

From [the benchmarks](../../reference/BENCHMARKS.md), FLOAT32 or COMPLEX32, 2026-12-14:

| Call | Median | Floor | Cause in the source |
| --- | --- | --- | --- |
| `lu_factor` 256, batch 8 | 13.055 ms (6.85 GFLOP/s) | 35 µs of arithmetic on 8 units | One group of 128 a matrix, so 8 of 80 units (`sycl/lu.hpp`). Item 0 scans the pivot column alone while the group waits, 4 barriers a step, a 64-bit `/` and `%` a trailing cell (`lu_index.hpp`): 51 µs a step |
| `gmres` 1024 | 2.357 ms | not set | One work-group of 256 on one unit (`sycl/gmres.hpp`); the product gives a row to an item, so neighbouring items read 4 KiB apart; `chunked_dot` keeps 1 to 4 items busy; item 0 applies the Givens rotations |
| `fft` 65536, 64 rows | 1.338 ms | 0.41 ms for the passes it makes, 0.16 ms for two | Bailey four-step in 5 kernels, 3 of them transposes: about 10 passes over 33.5 MB. Every record builds an `FftPlan` on the host and copies its two tables to the device (`upload_fft_tables`) |
| `conv1d` 65536, 63 taps, 64 rows | 0.284 ms | 0.041 ms (33.5 MB) | Each output reads its 63 inputs and 63 taps from global memory (`sycl/convolve_1d.hpp`), 126 loads an output |
| `normal` 16M | 0.136 ms | 0.082 ms (64 MiB written) | Box-Muller with `sycl::log`, `sycl::sqrt`, `sycl::cos` and `sycl::sin` on each pair (`sycl/philox.hpp`); `uniform` of the same size takes 0.100 ms |

## LU in one group per matrix, blocked (phase 43)

The factorisation keeps the order of every element's updates: `a_ij` takes `-l_ik·u_kj` for `k`
in ascending order, and the pivot is the first row of largest magnitude, as now. Within that order:

- The pivot search runs on the whole group: each item scans a strided share, a sub-group reduction
  takes the largest magnitude with the lowest row on ties, and one barrier joins the sub-groups.
  The row it picks is the row the serial scan picks.
- The panel of 32 columns is factored in local memory; the trailing matrix takes the panel's 32
  updates as a register-blocked product, each cell applying `k` in ascending order, so a cell
  takes the same sequence of roundings as in the rank-1 form.
- Indices come from two nested loops, with no division.
- `lu_panel_width` (`lu_panel_plan.hpp`) takes the widest panel, up to 32 columns, whose copy
  (row stride `width + 1`), one magnitude and row a group item and one step a column fit the
  unit's local memory: FLOAT32 256 takes 32 columns in 35 968 bytes. A matrix whose panel fits no
  column keeps the rank-one kernel, `lu_factor_rank_one`. The trailing update gives an item 4 x 4
  cells, 16 items across a row of tiles, and loads the factors of `K_DEPTH_BATCH`, 4, steps before
  it applies any; a step past the panel's end holds zero factors, which leave every bit.
- `eliminate` offers the pivot candidates of the next column from the rows it has just updated
  (`offer_candidates`, `sycl/lu_blocked.hpp`), so the barrier that ends a step also publishes the
  next step's candidates.

A 256 x 256 FLOAT32 matrix is 256 KiB, more than one unit's local memory, so the trailing update
reads it from L2: 8 panels move about 4 MB a matrix. The 256 pivot steps, each a reduction and
two barriers, then set the time more than the arithmetic does. Target: `lu_factor` 256, batch 8,
≤ 0.5 ms, bits unchanged. A batch far below the unit count would also spread a matrix over
several groups; that is not designed here.

## GMRES on the whole device (phase 43)

- The product gives a row to a sub-group, its lanes along the row, a fixed tree for the row's sum.
- Each dot product runs over all items of the group in a fixed stride-and-tree order.
- The Arnoldi step runs modified Gram-Schmidt twice, `j` dependent dot products each time.
  Classical Gram-Schmidt run twice (CGS2) takes the `j` projections of a pass as one product, two
  a step, and keeps orthogonality to the same order (Giraud, Langou and Rozložník, 2005). It moves
  the iterates once; the topic chose it on 2026-12-15.
- A system whose matrix holds at least 1 MiB runs on a grid (`gmres_group_bound`,
  `gmres_workspace.hpp`): a group about every 32 rows, whole diagonal blocks a group, at most 1024
  groups and no more than the device holds at once (`gmres_groups`, `sycl/gmres.hpp`). The groups
  meet at a `Launch::GridBarrier` (`launch/grid_barrier.hpp`) wherever a sum crosses them, and each
  sum runs a fixed tree over items, sub-groups and groups, so repeated runs on one group count
  agree. A smaller system, or a call without a counter cell, runs in one work-group.

The new orders move the bits of the solution once; the GMRES tests compare against the reference
within a tolerance (`tests/kernels/linalg_kernels/`), and repeated runs agree. Target: `gmres` 1024
≤ 0.5 ms, within one iteration of the count it takes now on the benchmark's system.

## The FFT in two passes, its plan kept (phase 44)

- A power-of-two length above what one group's local memory holds splits as `N = N1 x N2`,
  `N1 = 2^⌈log2 N / 2⌉` rows and `N2 = N / N1` columns, both within one group
  (`two_pass_factors`, `sycl/fft.hpp`). The first pass transforms the columns of length `N1`,
  applies the twiddles and writes them transposed; the second transforms the columns of length
  `N2` in place, in the order the output asks (`run_two_pass_1d`). A group of a pass takes up to
  `K_FFT_PASS_LINES`, 16, columns, as many as its local memory holds. 65536 x 64 rows moves about
  134 MB: 0.16 ms.
- `FftPlan` (`experimental/signal/transforms.hpp`) cooks the bit-reversal and twiddle tables, and
  Bluestein's chirp and kernel for a length that is not a power of two, once for a shape and
  scalar; the caller passes it to every transform of that shape, as a cuFFT plan is passed. The
  tables stay on the host, and a recorded transform copies them into its scratch on its first
  run (B-231 holds the defect of a later run handed another block). A transform called without a
  plan cooks one for that call.

The butterflies keep their order and twiddles, so the bits move only where the pass structure moves
them; the FFT tests compare within a tolerance. Target: `fft` 65536, 64 rows, ≤ 0.35 ms.

## Taps in local memory (phase 44)

`conv1d` stages its taps once a group and a tile of input with its 62-element halo in local memory;
an item computes `K_CONVOLVE_TILE_OUTPUTS`, 8, outputs from registers with 32-bit offsets, the taps
applied in ascending order as now, so the bits stay. Input `i` sits at slot `i + i/8`
(`convolve_tile_slot`): neighbouring items start 8 inputs apart, and the skew keeps their reads
off one bank. The tile runs off a CPU when its local bytes fit; `convolve_1d_samples` keeps one
work-item an output. Target: `conv1d` 65536, 64 rows, ≤ 0.06 ms.

## The normal fill (phase 44)

The angle's sine and cosine come from one `sycl::sincos`, which shares one range reduction. Whether
it returns the bits of the separate calls is checked by the fill tests on the card before it is
kept. Writing the angle as `2v` with `sycl::sinpi` and `sycl::cospi` would remove the multiply by
`2π` and its reduction, but it moves the values of every normal stream, so it is set aside. Target:
`normal` 16M ≤ 0.105 ms.
