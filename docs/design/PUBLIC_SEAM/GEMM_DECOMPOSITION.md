# GEMM decomposition

A page of [public seam](README.md). It holds phases 39 to 41 and 55 to 57: a stream-K schedule that gives
every resident work-group the same share of a product, Tensor Core tiles for shapes that are not
multiples of 16, the fast FLOAT32 and complex tiles at every extent, the choice between a tile and
the depth split, a convolution over its image and the weighing of tiles by what they cover. It extends [GEMM, depth-slicing, Tensor Cores, and TRSM](GEMM_AND_TC.md) and
carries the work of `docs/agent/2026_11_25_GEMM/` (B-168) forward without changing its decisions.

## Measured before these phases (RTX 3080 Ti)

Device spans from a SushiProfiler record of `benchmark_gemm` on 2026-12-15, with the plan each
shape takes. A slot is one resident work-group: 2 per unit for the 256-item FLOAT32 `Large` tile
(at most 128 registers), 2 for the 36 864-byte Ampere Tensor Core tile, so 160 on 80 units. Wave
efficiency is tiles / (waves x slots).

| Product (M x N x K), RowMajor | Device | cuBLAS wall | Plan | Groups | Efficiency |
| --- | --- | --- | --- | --- | --- |
| YOLOv4 F 2888 x 512 x 2304 FLOAT32 | 673 µs | in the sum | Tiled `Large` | 92 | 0.575 |
| YOLOv4 dX 4608 x 722 x 1024 FLOAT32 | 696 µs | in the sum | Tiled `Large`, generic kernel (722 % 4 = 2) | 216 | 0.675 |
| YOLOv4 F 722 x 1024 x 4608 FLOAT32 | 534 µs | in the sum | 7 slices, `Large`, plus a fold of 20.7 MB | 336 | 0.70 |
| 2048 square FLOAT32 | 1.07 ms wall | 0.781 ms | Tiled `Large` | 256 | 0.80 |
| 1024 square FLOAT32 | 196 µs | 0.127 ms | 4 slices, `Large`, plus a fold of 16 MiB | 256 | 0.80 |
| 1024 square HALF | 107 µs | 0.054 ms | 4 slices on the Tensor Core tile | 512 | 0.80 |
| Deep 512 x 2304 x 2888 HALF | 778 µs | not timed | SIMT tile: 2888 % 16 = 8 refuses the Tensor Core tile | 360 | 0.75 |
| Deep 32 x 27 x 739328 HALF | 299 µs wall | 0.147 ms | `Compact` SIMT: 27 % 16 refuses the Tensor Core tile | 319 | 1.0 |
| `hemm` 1024 COMPLEX32, ColumnMajor | 0.944 ms wall | 0.638 ms | Tiled `Large`, one complex element a load, 4 FMAs a term | 256 | 0.80 |

cuBLAS was timed on the 15 YOLOv4 shapes as one sum: 4.322 ms against SushiBLAS's 5.791 ms. No
per-shape cuBLAS time is recorded. The deep FLOAT32 product of the same 512 x 2304 x 2888
shape takes 372 µs, so the HALF row runs at half the speed of its FLOAT32 twin.

The plan's faults, read from the source:

- A tile count just past a multiple of the slots leaves most of the last wave idle. The F 2888 x 512
  product runs 92 groups on 160 slots, so 68 slots sit idle the whole time.
- Depth slicing fills the device but writes slices x M x N partials and launches a fold to read them
  back: 16 MiB for the 1024 square, 20.7 MB for F 722 x 1024.
- For HALF, the slice plan is sized from the `Large` tile's 64 tiles while the Tensor Core tile
  (128 x 64) gives 128, so the 1024 square takes 4 slices it does not need
  (`gemm_depth_slice_plan.hpp`, `gemm_tile_choice.hpp`).
- The Tensor Core tile requires M, N and K to be multiples of 16 (`gemm_joint_matrix_tile.hpp:133-139`),
  and the fast FLOAT32 kernel requires the extent along its vector axis to be a multiple of 4
  (`gemm_local_tiled.hpp:808-822`). A shape that misses by one element loses the path for the
  whole product.

## Stream-K (phase 39)

Stream-K (Osama, Merrill, Cecka, Garland and Owens, PPoPP 2023, and the scheduler of CUTLASS 3)
gives each resident work-group the same number of K iterations of the product, whatever the tile
count, so the last wave is never partly idle. This page takes its hybrid form: with two or more
full waves, all but the last full wave run whole, and that wave and the remainder are shared out
by K tile (`level3/stream_k_schedule.hpp`).

- **The schedule.** `S` K tiles of the shared tiles go to `g` workers; worker `w` takes
  `[⌊w·S/g⌋, ⌊(w+1)·S/g⌋)`, then the whole tiles `shared + w + j·g`. `g` is the smaller of the
  kernel's co-resident groups and the units, the units term from the profile, so nothing names a
  vendor, as plan decision 4 requires. A device that promises work-group progress takes one
  worker a unit.
- **The fixup.** The worker that holds K tile 0 of a tile finishes it, as CUTLASS does. A worker
  whose range enters a tile midway writes that segment, its first, to its partial tile and sets its
  flag, so a worker writes at most one partial. The finisher sums its own segment, waits on the
  later workers whose ranges start inside the tile in worker order, adds their partials in that
  order, and stores once through the store, alpha, beta and the epilogue included.
- **Progress.** Workers draw tickets through `Launch::GroupTickets` from the lease's fold counter,
  as the [solve sweeps](SOLVE_SWEEPS.md) do, and ticket t runs worker `g − 1 − t`. A finisher
  waits only on larger workers, which hold smaller tickets and have started, and a partner
  publishes before it waits on anything, so no wait closes a cycle. The last group to finish
  zeroes the flags and the counter for the next launch.
- **When.** `plan_product` plans stream-K for FLOAT32 with scratch when an operand loads by
  vector, `choose_gemm_tile` gives the `Large` tile and `stream_k_pays` holds on one worker a
  unit: whole tiles would leave more than a sixth of the units idle, and each worker sums 8 K
  tiles or more. A recorder that expects a command graph plans depth slices instead: its workers
  wait on each other, which a graph refuses, and the refusal ran the whole step as a chain. The
  `Large` stream-K kernels hold 172 to 222 registers, so the card keeps one
  256-item group a unit. A first build lost on every shape, at 0.47 to 0.64 TFLOP/s on `Large`:
  the CUDA driver, asked through `cuFuncGetAttribute`, put 624 to 632 bytes of local memory an
  item on those kernels, because the worker functions took the accumulator array by reference.
  The workers and the launch wrapper `RootSynchronised` are therefore force-inlined. Behind a call,
  the wrapper alone puts 344 to 360 bytes of stack an item on four of the twelve kernels, and
  dW 256 x 2304 x 2888 takes 0.247 ms. With no local memory, stream-K run only where both operands
  stage 4 floats a load, and a finisher waiting through the one-poller `wait`,
  `benchmark_gemm_tiles --stream-k` measured on the RTX 3080 Ti on 2026-12-16, and the dW 256 row on
  2026-12-22:

  | Product | Stream-K `Large` | Best other | Large tiles |
  | --- | --- | --- | --- |
  | Square 1024 | 0.148 ms | 0.170 ms tiled | 64 |
  | Square 2048 | 0.959 ms | 1.063 ms tiled | 256 |
  | dW 256 x 2304 x 2888 | 0.178 ms | 0.220 ms sliced | 36 |
  | F 722 x 1024 x 4608 | 0.423 ms | 0.475 ms sliced | 48 |
  | F 2888 x 512 x 2304 | 0.457 ms | 0.570 ms tiled | 92 |
  | F 2888 x 256 x 2304 | 0.231 ms | 0.266 ms sliced | 46 |
  | dW 512 x 2304 x 2888 | 0.355 ms | 0.337 ms tiled | 72 |
  | dW 1024 x 4608 x 722 | 0.393 ms | 0.341 ms tiled | 288 |
  | dX 2888 x 2304 x 512 | 0.396 ms | 0.393 ms tiled | 414 |
  | dX 11552 x 1152 x 128 | 0.286 ms | 0.240 ms tiled | 819 |
  | Square 4096 | 7.303 ms | 6.683 ms tiled | 1024 |

  The rule takes the first six rows and none of the last five. With the `Dense` tile stream-K
  trailed the depth slices on every shape, so the plan offers `Large` only, and the launch is
  compiled for the `Large` shape alone.
- **Workspace.** `g` partial FLOAT32 tiles, then the done count and `g` flags: 5 MiB and 324 bytes
  for 80 `Large` tiles. The plan leases the larger of that and the depth slices it carries, so a
  launch that declines its operands (a lead, batch stride, base or staged extent off the 4-float
  grid) or finds no ticket cell runs the slices on the same lease. A lease too short for both
  runs the plan drawn without scratch.
- **Bits.** The segment bounds are a function of the shape and `g`, so repeated runs with the same
  `g` agree bit for bit. A product that moves to stream-K changes its bits within the bound of the
  product, as depth slicing did when it came (plan decision 2).

The fast FLOAT32 kernel exposes `accumulate`, which sums a K range of one block into registers
between the group's barriers, and `store_tile`. `StreamKTiledKernel` composes the two over a
schedule and passes a group barrier before each tile, since the last K step of `accumulate`
leaves the local stages to items still reading them. The kernel's loop is not edited, and the
generic kernel and depth slicing keep their launches.

## Tensor Core tiles at every shape (phase 40)

- The slice plan of a HALF product is sized from the tile that will run, the
  Tensor Core tile on a device that has it.
- A call states the strides of its operands to the plan that sizes its lease: `plan_prepared_gemm`
  hands it `describe_operand_strides` of A and B. An operand's address is bound only when the task
  runs, so the plan takes it as aligned and `joint_matrix_fits` reads it at launch; an operand off
  its 16 bytes runs on the SIMT tile. A plan drawn without the strides names no matrix policy, and
  the 1024 square then runs four slices and a fold of 16 MiB: 104 to 118 µs on the device, against
  60 to 67 µs for the whole product (RTX 3080 Ti, 2026-12-23). It names no vector load either, so
  no FLOAT32 call takes [stream-K](#stream-k-phase-39). With the strides, the HALF call takes
  0.072 ms and four YOLOv4 products 0.30 ms less together.
- Depth slices fill the units whatever the block, so `small_matrix_block_covers_tighter` picks it by
  what it wastes: the 64 x 64 block where it covers the rows of C with fewer cells than the
  128 x 64 one and stages no more lines of A and B. That holds for 1 to 64 rows and for 129 to 192.
  A C of 64 rows leaves half of every large block empty, as in 64 x 288 x 184832: RowMajor went
  from 0.281 to 0.227 ms, and ColumnMajor stayed at 0.35 to 0.39 ms, cause not measured.
- The last tile in M, N or K loads through predicated copies that fill zeros: `cp.async` reads the
  first `2r` bytes of a 16-byte chunk with `r` halves before the edge and zero-fills the rest
  (`cp_async_16_bytes`, `half_chunk_bytes`); the portable `joint_matrix` path reads those halves
  in 4-byte loads (`load_half_chunk`). Both stores mask the rows and columns past the edge.
- The Tensor Core tile takes an operand only when its 16-byte copies read it: a lead and batch
  stride that are multiples of 8 halves and a 16-byte start (`joint_matrix_operand`). Any other
  operand keeps the SIMT tile. A tile that read such operands in 4- and 2-byte loads outside
  `cp.async` was measured on the RTX 3080 Ti on 2026-12-16 against the SIMT tile: 999 square
  ColumnMajor took 0.237 against 0.323 ms, but 2047 square RowMajor took 2.268 against 1.72 ms and
  deep 32 x 27 x 739328 RowMajor 0.455 against 0.291 ms.

A zero term adds an exact zero, so a shape that takes the Tensor Core tile today keeps its bits; a
shape that moves from the SIMT tile accumulates in `float` on both, so its bits move within the
bound.

## The fast tiles at every extent (phase 41)

- The fast FLOAT32 kernel takes each operand's staging width from
  `GemmOperandTraits<OperandAccess>::vector_stage_width`: the widest of 4 and 2 floats that the base
  address, the lead dimension and the batch stride align to and that divides the extent along the
  contiguous axis, else 1. A load then lies wholly inside the matrix or wholly past its edge, and
  the edge predicate drops it whole, so m, n and k need not be multiples of 4.
  dX 4608 x 722 x 1024 runs it on pairs.
- The width is a template parameter, `KFullWidth`, not a run-time value. Read at run time, it
  took the general `Large` kernels from 128 registers to 129 to 131, and those with a symmetric
  operand from 126 to 145 to 137 to 149: one 256-item group a unit, where 128 holds two. FLOAT32
  2048 went from 1.07 to 1.378 ms, and 4096 RowMajor from 6.754 to 12.4 ms (B-227).
  `stages_full_width` sends a product whose vector operands both stage 4 floats to the
  full-width kernel, the loads of the committed kernel, and any other to the narrow one; the
  second set doubles the 56 `FastFloatTiledKernel` instantiations, not the 96 stream-K ones.
- COMPLEX32 stages two elements, four floats, a 128-bit load: `GemmStagedLanes` gives it 2 where
  `GemmVectorLanes`, which also sizes the local fragment, keeps 1. The candidate
  `GemmLargeWideTile` holds 4 x 8 complex floats an item, the 256 accumulator bytes of a FLOAT32
  `Large` item where `Large` holds 4 x 4. `benchmark_gemm_tiles --complex` times it at depths 8
  and 16 beside `Large`; it replaces `Large` for COMPLEX32 in the tile table only if it is faster
  on the RTX 3080 Ti, as plan decisions 10 and 26 did for FLOAT32.

## A depth split that is weighed (phase 55)

A product planned without scratch ran the depth split wherever its tile left compute units idle and
K gave every work-item 16 steps. On three of the seven products `benchmark_gemm_tiles --variants`
timed on the RTX 3080 Ti on 2026-12-23, the `Dense` tile was faster:

| Product, FLOAT32 | Split | `Dense` | Products of the busiest unit, split / `Dense` | `Dense`, products a ns and unit |
| --- | --- | --- | --- | --- |
| 722x1024x4608 | 3.997 ms | 0.590 ms | 0.75 | 96 |
| 256x1152x11552 | 1.923 ms | 0.543 ms | 0.90 | 87 |
| 128x1152x11552 | 0.892 ms | 0.470 ms | 0.45 | 101 |
| 64x288x184832 | 4.35 ms | 7.32 ms | 0.063 | 103 |
| 64x64x184832 | 2.00 ms | 8.11 ms | 0.013 | 93 |
| 32x64x184832 | 2.35 ms | 7.79 ms | 0.006 | 97 |
| 27x32x739328 | 4.92 ms | 34.95 ms | 0.004 | 87 |

The tile's rate hardly moves, so the products its busiest unit computes give its time. The split
runs at 2 to 24 products a ns: it reads global memory at every step. It loses at a ratio of 0.45 and
wins at 0.063, and `plan_depth_split` takes it below 1/8. The factor is `K_TILED_PRODUCTS`, held for
FLOAT32 alone, the one type timed. The tile that runs instead is the tile chooser's pick, `Large`
for 722x1024x4608, which takes 0.669 ms where `Dense` takes 0.590.

## A convolution over its image (phase 56)

`im2col` writes every window of the image as a row, and the product then reads those rows. At 3 x 3 the matrix is nine
times the image, and `im2col` and `col2im` took 27 ms of the 147 ms a YOLOv8n training step of batch 16 spent on the
device. The product reads the image instead: `WindowAccess` gives element (window, tap) the offset of its pixel, `GatheredOperandTraits` tells the staging
that runs of four taps are adjacent, and the tile, its plan and its epilogue stay those of the GEMM. The filter gradient
is the product of the output gradient and the same windows. The input gradient has no such form at a stride above one,
so it is cut by stride phase: the pixels of one phase are reached by the same taps, which makes one dense product a
phase, and the phases write disjoint pixels.

## Tiles weighed by what they cover (phase 57)

A block of C costs a work-group the same time whether C fills it or not. The `Large` tile covers 128 columns, so a
product of 16 or 32 filters left three quarters of its work-items on columns past the edge, and 409600 x 16 took as
long as 409600 x 32. The table therefore holds the rate of each role at whole blocks, and `choose_gemm_tile` takes the
least covered elements over the rate. `DenseTall` runs at 0.8 of the rate of `Large` and covers half the columns, so it
wins up to 64 columns and between 129 and 192. A key with one entry answers as before, which keeps the small class and
the other element types on their measured winners.

The FLOAT32 rates are medians of four runs of `benchmark_gemm_tiles` on the RTX 3080 Ti. Runs of one tile differ by 2 to 23 %,
because the card lowers its clock as it warms, so two tiles whose weights lie within a few per cent of each other are a
tie.

## A HALF convolution on the matrix units (phase 59)

The matrix-unit policies read both operands with a leading dimension. A window of an image has none: its rows lie at
offsets a formula gives, and only its channels are adjacent. A policy whose facts say it gathers therefore takes its
loads from the access brick, 8 HALF elements at a time, through the stage type `GroupOf<Task>` names. An operand
qualifies when every 8 elements along its channels are one aligned run, so the channels of both images must divide
by 8. A convolution over 3 channels keeps the SIMT tile.

On the RTX 3080 Ti, 16 images and a 3 x 3 window, in milliseconds:

| Call | 160x160, 64 to 64, FLOAT32 | HALF | 640x640 by 2, 3 to 16, FLOAT32 | HALF |
| --- | --- | --- | --- | --- |
| `convolution` | 2.00 | 0.99 | 0.99 | 5.39 |
| `convolution_backward` | 2.08 | 0.95 | 2.95 | 10.96 |
| `convolution_weights_backward` | 2.32 | 0.90 | 0.96 | 1.04 |

The right half of the table is the cost of leaving the matrix units: HALF is up to five times slower than FLOAT32 there.
A caller that chooses the type of each layer keeps such a convolution in FLOAT32.

## Depth slices weighed by what they cover (phase 60)

`choose_slice_tile` took the largest block within C, so a C of 16 or 32 rows fell to `Compact`, whose 32 x 32 block fits
it and whose rate is a third of `Dense`. It now weighs the roles that sum slices as `choose_gemm_tile` does, covered
elements over the rate of the `Large` class, where the table rates two or more of them. The other keys keep the rule of
the largest block.

The weight gradients of three thin layers on 16 images, with the shape pinned, in milliseconds on the RTX 3080 Ti:

| Gradient | C | `Compact` | `Dense` |
| --- | --- | --- | --- |
| 3 x 3, 16 to 32, 320x320 by 2 | 32 x 144 | 1.06 | 0.81 |
| 3 x 3, 16 to 16, 160x160 | 16 x 144 | 1.09 | 0.83 |
| 3 x 3, 32 to 32, 80x80 | 32 x 288 | 0.80 | 0.31 |

Two gradients keep `Compact`, whose one block covers their C: 16 x 27 took 0.97 ms against 1.16, and 32 x 32 took 0.25 ms
against 0.27.

## Not designed here

- The FLOAT32 main loop at 4096 runs at 20.35 TFLOP/s against cuBLAS's 24.43. Stream-K lifts its
  wave efficiency from 0.914, 96 of 1120 slots idle, toward 1; the rest needs the stall reasons
  and bank conflicts of Nsight Compute (GPU validation phase 3, B-24) before a design.
- On gfx1036, FLOAT64 at 2048 runs at 21.7 to 23.3 GFLOP/s where 1024 reaches 33.4, on the same
  kernel. The cause needs a counter profile on that GPU.
