# Kernel gaps: plan

**Status:** Open — batches 1 to 8 written, built and measured; phases whose Done line is not met stay `building` or `built`
**Implements:** GPU_VALIDATION phase 14, KERNEL_THROUGHPUT phase 3, KERNEL_THROUGHPUT phase 9, KERNEL_THROUGHPUT phase 10, KERNEL_THROUGHPUT phase 11, LAYERED_EXECUTION phase 27, PUBLIC_SEAM phase 34, PUBLIC_SEAM phase 36, PUBLIC_SEAM phase 37, PUBLIC_SEAM phase 38, PUBLIC_SEAM phase 39, PUBLIC_SEAM phase 40, PUBLIC_SEAM phase 41, PUBLIC_SEAM phase 42, PUBLIC_SEAM phase 43, PUBLIC_SEAM phase 44

The owner approved the gap designs of 2026-12-15 and handed the open choices to the work; the
decisions are in the topics' Solution sections. The owner allowed builds and benchmark runs for
this work, and tests filtered to what a batch touches, never the whole suite.

## How it runs

Inline, in one session. The numeric kernels are the `opus high` row of the dispatch matrix, which
needs the owner's approval per dispatch; inline work needs none, and one build tree serves one
writer.

Work goes in batches of independent phases, written whole in order. The owner set two builds on
2026-12-15: one after batch 3, over batches 1 to 3, and one after batch 5, over batches 4 and 5.
Each is a Release build with the benchmarks, followed by tests filtered to the suites its batches
touch and by the benchmarks of those batches against
[the benchmarks](../../reference/BENCHMARKS.md), measured on the same machine and build type. A
phase moves to `built` when its build passes and its tests pass, and to `verified` when its
benchmark meets the phase's Done line.

## Batches

| Batch | Phases | Modules |
| --- | --- | --- |
| 1 | GPU_VALIDATION 14; KERNEL_THROUGHPUT 3, 10; PUBLIC_SEAM 40 (the HALF slice plan) | foundation/launch, foundation/reduction, kernels/blas_kernels level 1, kernels/blas_seam_kernels |
| 2 | PUBLIC_SEAM 41, 42; KERNEL_THROUGHPUT 9, 11; LAYERED_EXECUTION 27 | kernels/blas_seam_kernels, kernels/blas_kernels level 2, foundation/reduction, operations/reductions, engine/engine |
| 3 | PUBLIC_SEAM 36, 39 and the ticket brick they share | foundation/launch, kernels/blas_kernels level 3, kernels/blas_seam_kernels |
| 4 | PUBLIC_SEAM 37, 38, 34; LAYERED_EXECUTION 27 (queue-order reuse, device ms) | kernels/blas_kernels level 3, kernels/sparse_kernels, engine/engine, operations/benchmark_harness |
| 5 | PUBLIC_SEAM 40 (edge tiles), 43, 44 | kernels/blas_seam_kernels, kernels/linalg_kernels, kernels/signal_kernels, kernels/random_kernels |

## Steps

| Step | Batch | State |
| --- | --- | --- |
| Profile field for work-group progress, logged with the profile | 1 | written |
| Contiguous reader for the Level 1 reductions | 1 | written |
| Integer magnitude keys for iamax | 1 | written |
| Layout-led axis plan, its split extent leasing scratch in the span and arg-axis tasks | 2 | written |
| nrm2 by Blue's three sums | 2 | written |
| HALF slice plan sized from the tile that runs | 1 | written |
| Rank updates on row-fixed factors, four cells a work-item | 2, 6 | written: four cells on full and triangle storage, one on packed storage (B-230) |
| Fused complex terms in the row shapes and the tile product; wave-filling gemv blocks | 2 | written |
| Mirrored products of at most 1 MiB stored on the row product | 2 | written |
| Packed spmv | 2 | moved to B-218: cause not measured |
| Fast FLOAT32 staging width from the lead dimension, the base and the extent | 2 | written |
| COMPLEX32 staging of two elements a load; the 4 x 8 candidate timed by `--complex` | 2 | written |
| Zones around the scratch return, the reclaim and the task body | 2 | written |
| Ticket cells drawn in start order, persistent root-synchronised where progress is not promised | 3 | written |
| One-launch block sweep for trsv, tpsv and trsm below 32 vectors, its cells leased behind the running solution | 3 | written |
| Stream-K schedule for the fast FLOAT32 tile, partial tiles added by the holder of K tile 0 in worker order | 3, 6 | built: `plan_product` picks it on the fast `Large` tile at full width; it beat depth slices on three YOLOv4 shapes (B-223) |
| Scratch reuse in queue order and the device ms column, checked against the zone record of the first build | 4, 8 | written: queue-order reuse in `scratch_shelf.hpp`; the `device ms` column in `device_span_recorder.hpp` and `benchmark_harness.hpp` |
| Band sweep for tbsv in windows of one sub-group, taken by the plan-less tbsv off a CPU | 4, 6 | written: `band_sweep*.hpp`, `sweep_band.hpp`, the tbsv hook; the window gathered in registers took 1.380 against 0.903 ms and was reverted |
| Band sweep for sptrsv whose level count nears its row count | 8 | written: the sptrsv sweep and levels schedules |
| Strip solve of a whole triangle's diagonal block for 32 vectors or more | 4 | written: `strip_solve*.hpp`, `substitution_strip_solve.hpp`, the PlannedSolve hook |
| spmv row gate by mean row length | 4 | written: `csr_row_lanes.hpp` |
| CSC gather for spmv_t and spmm_t, sptrsv schedule type | 8 | written: `csc_view.hpp`, the gathered `spmv_t` and `spmm_t` |
| Edge tiles for the HALF matrix path | 5, 8 | written: zero-filled 16-byte copies; the 4- and 2-byte reads of an operand that breaks a chunk lost to the SIMT tile on RowMajor shapes and were removed (B-234) |
| Blocked LU with a group-wide pivot search; GMRES with sub-group rows and CGS2 | 5, 7 | written: LU in depth batches; GMRES on `gmres_groups` groups that meet at a `Launch::GridBarrier`, its sub-group sums an xor tree (B-233) |
| conv1d taps in local memory; normal through sincos | 5 | written |
| Two-pass FFT with a held plan | 7 | written: the two-pass FFT and the public `FftPlan`, its tables uploaded on every run (B-231) |

## Batches of 2026-12-16

On 2026-12-16 the owner set the rest of the gaps, the steps not done and the causes of the
regressions as the task, with one build after each batch, and approved the public FFT plan type and
a diagnosis of stream-K before its fate is set. A scan of the build-2 binaries against the
2026-12-14 benchmarks found these regressions and their causes:

| Regression | Cause, measured | Entry |
| --- | --- | --- |
| FLOAT32 GEMM 2048 and 4096, YOLOv4, `conv` F, `syrk`, `syr2k` | The run-time staging width raised `FastFloatTiledKernel` from 128 to 129-131 registers (symmetric: 126-127 to 137-149), so a unit holds one 256-item group, not two; register counts read from the device images of the 2026-12-15 debug library and the build-2 library | B-227 |
| `gemv`, `trmv`, `tpmv` at 8192; `gemv` COMPLEX32 4096 | `wave_filling_lanes` narrows a block below a 128-byte column run to fill a wave of one group a unit, while five or six groups of 256 sit on a unit: 512 blocks then need a second wave; `trmv` FLOAT32 4096, where the rule keeps 32 lanes, kept its time | B-228 |
| `spr`, `spr2` FLOAT32 at 8192 | Four cells a work-item on packed storage | B-230 |
| `spmv_at` FLOAT64 1M | Lanes per row from the mean length: 16 lanes gather `x` from 16 lines where one item a row read 32 neighbouring rows' `x` from one | B-229 |

| Batch | Steps |
| --- | --- |
| 6 | The regression fixes above; stream-K diagnosed and fixed or deleted; the chained sweep with one poller a group and a sub-group diagonal solve; the band sweep's window in registers |
| 7 | Blocked LU with fewer barriers a step; the whole-device GMRES launch; the conv1d tile and the normal fill measured and fixed; the two-pass FFT and the public plan type |
| 8 | CSC gather for `spmv_t` and `spmm_t`; the sptrsv schedule type and its band sweep; the HALF 4- and 2-byte edge copies; queue-order scratch reuse |

