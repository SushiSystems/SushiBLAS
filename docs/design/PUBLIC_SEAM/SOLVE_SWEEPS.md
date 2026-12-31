# Solve sweeps

A page of [public seam](README.md). It holds phases 36 to 38, 49 to 51, 53 and 54: triangular solves
that run as one launch for one to 31 vectors, a band sweep for deep dependency chains, a transposed
sparse solve, and a diagonal block solve for many vectors that runs at the rate of a product. It
extends [kernel shapes](KERNEL_SHAPES.md), whose ruling it keeps: a solve keeps the order of its
subtractions, and the diagonal blocks are not inverted.

## Measured before these phases (RTX 3080 Ti)

Against cuBLAS 12.6, Release, from [the benchmarks](../../reference/BENCHMARKS.md) and a
SushiProfiler record of 2026-12-15:

| Solve | SushiBLAS | cuBLAS | Structure in the source |
| --- | --- | --- | --- |
| `trsv` FLOAT32 4096 | 4.994 ms | 0.274 ms | 32 fused passes of 128 rows, one kernel each |
| `trsv` FLOAT64 4096 | 12.029 ms | 0.494 ms | The same, a division on the FP64 pipe at every step |
| `tpsv` FLOAT32 8192 | 8.803 ms | 5.220 ms | 64 fused passes |
| `tbsv` FLOAT32 8192, band 8 | 3.707 ms | 3.506 ms | One `single_task` over 8192 rows |
| `trsm` FLOAT32 4096, 8 vectors | 4.928 ms | 0.903 ms | 32 group solves and 31 indexed updates |
| `trsm` FLOAT32 4096, 4096 vectors | 17.47 ms | 6.68 ms | 32 lane solves and 31 product updates, recursive |
| `sptrsv` FLOAT32, 1M rows, band 16 | 4147.7 ms | not timed | One `single_task`: the matrix has a level per row |

On gfx1036, `trsm` FLOAT32 at 1024 with 1024 vectors takes 34.65 ms against rocBLAS's 4.62 ms.

The profile of `trsv` at 4096 puts 522 µs in submitting the 32 kernels and 5068 µs on the device:
156 µs a pass. The cost of a pass grows with the block width: 1.2 µs a step at 128 rows, 1.8 µs
at 512 and 2.0 µs at 1024 (`benchmark_triangular`, rows `trsv b=`). The diagonal chain of one
work-group is the critical path, and its steps cost about 2000 cycles each. The source shows where
they go, in `sycl/level3/group_solve_body.hpp`:

- Every step runs two group barriers and a 64-bit `j % columns`.
- Every 32 steps, `stage` loops 32 times per lane, and each trip runs a 64-bit `/` and `%` and the
  generic brick access `block.triangle.brick.at(A, s, t)`.
- One lane divides while the others wait at the barrier.

A profile of one pass with Nsight Compute would split the 156 µs among these; the design below
removes all three, so it does not wait on that split.

The other solves have their own fault:

- A fused pass launches 1 + ⌈rest / 128⌉ groups (`fused_vector_update.hpp:95-102`), 32 to 64 on 80
  units.
- `tbsv` is unblocked, so it runs on one work-item (`single_task_solve.hpp:59`), 452 ns a row.
- With fewer than 32 vectors, `trsm` updates through `IndexedUpdate`, a serial dot of up to 2048
  terms per work-item (`indexed_update.hpp:62-68`).
- With many vectors, the lane solve runs 128 groups of 32 lanes, 1.6 warps per unit, each lane a
  chain of 8128 dependent multiply-adds (`lane_solve.hpp:70-79`,
  `substitution_lane_solve.hpp:168-277`).
- `sptrsv` rebuilds its levels on the host on every call (`triangle_index.hpp:83-130`). The
  benchmark's band matrix has as many levels as rows, so it falls to a `single_task`
  (`sparse_kernels/sycl/sptrsv.hpp:93`, `143-200`): 3.96 µs a row.

## One launch, groups chained by ticket

SYCL promises no forward progress between the work-groups of a launch unless the launch asks for
it. [Kernel shapes](KERNEL_SHAPES.md) allows groups to wait on each other under the two conditions
below.

A group takes its block from a ticket, an atomic increment on a counter cell as it starts, and
waits only on blocks of smaller tickets. A smaller ticket was drawn by a group that has already
begun, so a waiting group never waits on a group the device has not started. This is the order of
StreamScan (Yan, Long and Zhang, PPoPP 2013) and of decoupled look-back (Merrill and Garland,
NVIDIA 2016). The one guarantee it needs is that a work-group that has begun keeps running.

Two launches give it:

- On a device that reports `parallel` or `concurrent` for
  `work_group_progress_capabilities<execution_scope::root_group>` (`sycl_ext_oneapi_forward_progress`,
  read once into the device profile, [GPU validation](../GPU_VALIDATION/README.md) phase 14), any
  launch does.
- Elsewhere, a persistent launch does: no more groups than `max_num_work_groups` reports for the
  kernel, launched with root-group synchronisation (`use_root_sync`), which places every group on
  the device at once; on CUDA it is a cooperative launch. The groups then loop over the blocks by
  ticket.

A device that offers neither, or cannot count its resident groups, keeps the fused passes.
`plan_ticketed_launch` in `launch/ticketed_launch.hpp` makes this choice, and
`co_resident_groups` asks `max_num_work_groups` once per device, group size and local bytes.

The counter is the lease's fold counter, the one cell a lease hands over at zero. The done count
and the ready flags sit behind the running solution in the same lease, and nothing zeroes them
before the launch. `GroupTickets` in `launch/group_tickets.hpp` handles both:

- The group that draws ticket 0 zeroes the flags and the done count, fences with release and
  sets the top bit of the counter. Every other group waits for that bit after its draw, so no flag
  is read before it is zeroed.
- Every group adds one to the done count as it ends. The last one sets the flags, the done count
  and the counter back to zero, so the counter returns to the shelf as it was lent.

## The chained block sweep (phase 36)

For one to 31 vectors: `trsv`, `tpsv`, and `trsm` below `K_PRODUCT_UPDATE_VECTORS`.

1. Rows are cut into blocks of `B`: 64 for a running value of at most 4 bytes, 32 above, so two
   padded tiles of `Accumulator<double>` take 16.9 KB of local memory where 64 rows would take
   66.6 KB. `B` is at least the widest sub-group the device lists, so every width it runs divides
   `B`. A group holds `B` rows by `v = min(vectors, 8, max group / B)` vectors, one work-item per
   row and vector. A ticket names a batch entry, a row block and a group of vectors, the vector
   group fastest (`plan_chained_sweep`, `sycl/level3/chained_sweep_plan.hpp`).
2. A group stages each tile in local memory, read along the stored axis, with 32-bit offsets and a
   shift and a mask for the row and column, so both layouts read coalesced. An item issues
   `K_STAGE_LOADS`, 16, loads before it stores any, so their latencies overlap.
3. The group stages its diagonal tile first. For each earlier block `j`, in ascending order, it
   stages the off-diagonal tile, which does not depend on `x`, and only then waits on `ready[j]`:
   the leader polls it with acquiring loads (phase 53), and the other items wait at a
   group barrier behind it, so every item's read of block `j`'s `x` is ordered after the release
   that published it. Each item reads one value of that `x` into local memory, and
   after a barrier each row subtracts the terms of block `j` in ascending column order.
4. The diagonal block is solved a sub-group at a time, at the width the kernel runs at: at step
   `t`, lane `t` divides through `solved_by`, `select_from_group` hands the value to every lane,
   and the lanes below subtract it. No group barrier runs inside a chunk. The solved chunk goes to
   local memory, and after one barrier the later chunks subtract its terms.
5. The group stores its block of `x`, fences with release at device scope, and sets its flag.

`ChainedSweepKernel` in `sycl/level3/chained_sweep.hpp` holds steps 2 to 5, and `sweep_triangle`
in `sycl/level3/sweep_triangle.hpp` launches it, after the opening launch for HALF. It returns
nothing for a band triangle, a plan that does not run, cells too small for the tickets, or a
launch of no groups, and `substitute_triangle` then runs the passes. A caller leases
`chained_sweep_flag_bound` flags, one per 32- or 64-row block of every vector of every batch
entry, which holds for every device because `B` is never below its base and a group never holds
fewer than one vector. `trsv`, `tpsv` and `trsm` lease them behind the running solution, 16-byte
aligned (`triangular_scratch_bytes` and `sweep_cells` in `operands/scratch_lease.hpp`).

Each row subtracts its terms in ascending column order and divides as `solved_by` does, which is
the order of the fused passes and of the unfused solve, so all of them give one set of bits. Each
subtracts through `RunningSubtraction`, one fused multiply-add for a real term (decided
2026-12-24), because the OpenCL CPU compiler
[reorders a loop of separate products](../../../modules/foundation/arithmetic/README.md#multiply_addhpp).
A packed operand reads its tile through the packed brick with a column cursor.

The first build staged with one load at a time and read `x` from global memory inside the
subtract loop: `trsv` FLOAT32 at 4096 took 3.63 ms, about 56 µs a block. With `x` in local memory
and the tiles staged before the wait it takes 1.82 to 1.88 ms, and FLOAT64, with blocks of 32 rows,
1.94 to 1.95 ms (ColumnMajor, three runs, 2026-12-22). One poller a group in place of 4096 did not
change that. The staging loads set the time in both types, as the next section shows.

## The band sweep (phase 37)

For chains whose dependencies run row after row: `tbsv`, and `sptrsv` when its level count is
close to its row count.

One work-group walks the rows in windows of 32:

1. Each lane, one row, loads all its terms at once, `K_STAGE_LOADS` loads before it uses any,
   and subtracts those whose columns fall before the window, in ascending order. A value of `x`
   from the window just closed is read from local memory, where that window's solve left it; an
   older one from the running solution, written by this group and made visible by the barrier
   that closed its window. The terms inside the window go to local memory for step 2.
2. One sub-group solves the window: at step `t`, lane `t` divides, the value is broadcast, and each
   lane that holds a term at step `t` subtracts it. A mask of one bit a step names the terms a row
   holds, so a band row and a sparse row take the same solve.
3. The matrix entries of the next window do not depend on `x`, so the group asks for them before it
   solves the current one.

Every row takes its terms in ascending order, as the serial solve does, so the bits stay. A window
costs about 32 steps, near 1 µs in FLOAT32: `tbsv` at 8192 rows becomes 256 windows, and the
1M-row `sptrsv` 32 768. The first build read a row's earlier terms one dependent load at a time,
matrix and `x` from global memory, and took 0.903 ms for `tbsv` FLOAT32 8192 with a band of 8 and
a unit diagonal, about 3.5 µs a window. With no division, the window's chain of 32 shuffles costs
near 1300 cycles, so most of the window went to those loads. A batch held in an array took
1.380 ms, because the compiler puts such an array on the stack
([phase 49](#the-loads-the-compiler-left-serial-phase-49)).

`tbsv` takes the sweep (`band_sweep.hpp`, `sweep_band.hpp`) off a CPU when `plan_band_sweep`
fits a group of one window's rows and its local memory, one group a vector; a whole triangle and a
CPU keep the planned blocks. `sptrsv` takes `SptrsvSweepKernel`
(`sparse_kernels/sycl/sptrsv_sweep.hpp`) off a CPU for more than one row.

A window costs one load latency per term of its longest row, so the sweep loses as the band widens.
`tbsv` FLOAT32 at 8192 takes 43 to 46 ms with 512 off-diagonals and 145 to 158 ms with 2048, where
`tpsv` solves the whole triangle in 3.9 to 4.3 ms (`benchmark_triangular_blocked`, both layouts,
2026-12-22). That is 0.32 to 0.33 µs a term. Phase 50 gives these bands to the chained sweep.

Which `sptrsv` takes the band sweep and which the level schedule of phase 34 depends on the level
count. The level count comes from the analysis, which today runs on every call; where the analysis
lives in an analysis object the caller holds ([the topic](README.md), Solution); a call without
one counts the levels in scratch for that call.

## The diagonal block solve for many vectors (phase 38)

For `trsm` at `K_PRODUCT_UPDATE_VECTORS` vectors or more, inside the recursive solve of phase 26.

A group owns a panel of `B_leaf` rows by 32 vectors and stages the leaf triangle in local memory
(64 rows: 16 KiB in FLOAT32). Its 256 items hold 4 rows by 2 vectors each in registers. The panel
is solved in 4-row strips: the items that own strip `k` solve their tile through the strip's 4 x 4
triangle and write it to local memory; after one barrier every item with rows below subtracts the
strip's 4 terms. A block of 64 rows costs 16 barriers where it costs 64 dependent steps per lane
today, and an item keeps 8 independent chains where it keeps one.

Each (row, vector) pair still subtracts its terms in ascending column order, so the leaf gives the
bits the lane solve gives. `StripSolve` (`strip_solve.hpp`) takes the block `LaneSolve` would take
in a whole triangle, off a CPU, for blocks of 2 to `K_STRIP_WIDEST_BLOCK` (128) steps whose group
and local memory fit (`solves_block_by_strips`). `B_leaf` (64 or 128) and the vectors per group are
measured on the card; 4096 vectors make 128 groups.

The product updates of the recursion take 66.6 of the 68.7 GFLOP of `trsm` at 4096; at the 17 to
20 TFLOP/s the product executor reaches on those shapes they take about 3.6 ms, and the leaves
about 0.5 ms more at a quarter of that rate.

## The loads the compiler left serial (phase 49)

`stage` reads `K_STAGE_LOADS`, 16, elements into a private array and then stores them, so that 16
loads are in flight at once. The compiler does not unroll the two loops. The machine code of the
2026-12-17 build (`nvdisasm`, SM86) shows what is left:

| Kernel, FLOAT32 on a dense operand | Stack | The staging loop | The solve loop |
| --- | --- | --- | --- |
| `ChainedSweepKernel` | 64 B, `values[16]` | 50 instructions: one global load, one store to the stack | In registers |
| `SubstitutionStripSolve` | 64 B, `values[16]` and `sum[4][2]` in one slot | 59 instructions: one global load, one store to the stack | 24 stack loads and 24 stack stores a strip |

The store waits for the load and the next trip reuses its register, so an item has one load in
flight. The last block of a `trsv` at 4096 stages 64 tiles of 64 loads an item in FLOAT32 and 128
tiles of 32 in FLOAT64: 4096 loads either way. At 0.45 to 0.47 µs each they are the 1.82 to 1.95 ms
measured, which is why the two types take the same time.

Three kernels batch loads this way, and every built entry point of them holds a stack:
`ChainedSweepKernel` (120 of 120), `SubstitutionStripSolve` (80 of 80) and `SptrsvSweepKernel` (20
of 20). GEMM's staging, the rank updates and the blocked LU carry `#pragma unroll` on such loops.

Phase 49 unrolls every constant-count loop over a private array in the three kernels. The arrays
then live in registers and the loads leave together. The sparse sweep also loads the earlier `x`
values of a batch together, before it subtracts them in order. No arithmetic changes, so the bits
stay. Where the optimiser refuses `#pragma unroll`, which it reports only when it emits the device
code, the batch is expanded from an integer sequence.

A stack has a second cause. A member function the inliner leaves as a call takes the address of the
kernel, and the entry point then copies the kernel to the stack byte by byte and reads each field
back from there. In the first build of phase 50 `solve_ticket` was such a member: 107 byte copies, a
frame of 320 to 416 bytes, and a field read from the stack in every step. Every member the three
kernels reach is therefore `SUSHIBLAS_ALWAYS_INLINE`.

A third cause is an entry of the batch that some path leaves unset. Its register then holds a value
the compiler must keep from the start of the kernel to its end. A build whose loader skipped the
entries past the last line kept both batches of the chained sweep alive that way: 64 registers in
FLOAT32 and 128 in FLOAT64. Every dense and banded entry point reached the limit of 255, the banded
FLOAT32 one spilled 504 bytes an item, and `tbsv` FLOAT32 at 8192 with 512 off-diagonals took
3.1 ms (2026-12-23). The loader sets those entries to zero, which took the same `tbsv` to 1.17 ms.
Dense, packed, strip and sparse entry points now have no frame. Five of the ten banded kernels
still reach 255 registers and spill 8 to 80 bytes, 208 in FLOAT64 with a stored diagonal (B-240).

For `trsm` with 4096 vectors the leaf is the cost. The product updates are 66.6 GFLOP, 3.35 ms at
the 19.9 TFLOP/s `gemm` reaches at 4096, and the call takes 8.8 to 9.1 ms. The other 5.6 ms divide
into 175 µs for each of 32 leaves, launches included. That split is derived; the device spans of a
SushiProfiler record would measure it.

## Handing over a chunk at a time (phase 50)

With the loads in flight, the critical path of a 64-row block is one handoff through L2, 64
products in a chain and 64 steps of the diagonal, each with an IEEE division: 8 to 9 µs by count of
cycles, 0.55 ms at 4096. That estimate is above phase 36's 0.35 ms, so the sweep changes in eight
places.

1. **A flag a chunk.** A block publishes each sub-group chunk of `x` as it is solved, and a waiting
   group subtracts it at once. When the last chunk of block `j - 1` arrives, block `j` has 32 terms
   left to subtract in place of 64. The tickets stay one a block. A flag covers
   `K_SWEEP_FLAG_STEPS` (8) steps, so `chained_sweep_flag_bound` leases for any device, and a chunk
   of 32 sets one flag of its four. Each vector has its own flags, and the sub-group that solved
   the chunk publishes it, so the fence that makes the values visible stalls 32 lanes and not the
   group. A group behind schedule asks for the last flag of an earlier block without waiting
   (`GroupTickets::is_ready`) and, when it is set, skips the other flags of that block.
2. **Blocks of 128 rows** on the RTX 3080 Ti for a running value of at most 4 bytes and 64 above, so
   half as many handoffs cross L2 ([phase 54](#sizes-read-from-the-device-phase-54)). A group holds
   one rolling square, the block's rows by one chunk of columns, and each chunk's own triangle: `2 *
   rows * (width + 1)` values, 33 KB in either type. A group solves 4 vectors at 4 bytes and 2
   above. An RTX 3080 Ti unit has 65 536 registers, so a group of 1024 items leaves 64 each, too few
   for a batch of 32 loads. The same unit issues 2 FLOAT64 operations a cycle: the last block of
   eight vectors at 4096 would hold it for 1.26 ms. The device may allow the kernel a smaller group
   than its own limit: at 151 registers an item the driver gives 384 items, where four vectors ask
   for 512. The plan asks the built kernel (`Launch::most_group_items`) and takes as many vectors as
   fit, three there.
3. **Loads along the stored axis.** `SweepLines` gives each lane one element of a stored line, so a
   load is one coalesced line, and walks from line to line with the brick's cursor in place of the
   40 to 50 instructions of a generic address. The vectors of a group share the lines of a square.
4. **Loads under the wait.** The loads of a square are under way while the group waits for the flag
   or solves the chunk; phase 53 issues them a round earlier still.
5. **A pivot prepared once.** `PreparedDivisor` holds the pivot and its rounded reciprocal `y`. The
   quotient is `q = a * y`, then `q + (a - q * pivot) * y` with two fused multiply-adds.
   Brisebarre, Muller and Raina (IEEE Transactions on Computers, 2004) state that this returns the
   correctly rounded quotient when nothing overflows or underflows. An exact-rational check over
   every pair of mantissas at 5 to 8 bits, and 60 000 pairs each at 24 and 53 bits, found no
   difference. A pivot or a dividend outside `[2^-60, 2^60]` in FLOAT32 or `[2^-400, 2^400]` in
   FLOAT64, zero and NaN take the division as before, so the bits stay. A complex pivot keeps
   `divide`.
6. **Bands.** A row starts at its first stored term and a block at the first chunk any of its rows
   reads. `tbsv` runs the window sweep up to a band as wide as the window, 32 rows on this card, and
   the chained sweep above it (phase 54). A term outside the band is skipped and never subtracted as
   a zero, which could turn a negative zero positive.
7. **A step without a branch.** A chunk's 32 steps depend on one another, so a range check on each
   dividend is paid 32 times. `ChunkSolve` takes every quotient through the reciprocal, keeps the
   dividends, and asks once after the last step whether the reciprocal covers all of them. Where it
   does not, it solves the chunk again with the checked quotient.
8. **Neighbouring sub-groups for one chunk.** The sub-groups that solve the same chunk for
   different vectors have consecutive ids. A unit hands sub-groups to its four schedulers by id, so
   the ones that work at the same time land on different schedulers.

By count of cycles, a chunk then costs about 1.3 µs and a handoff 1.2 µs, which gives about 0.2 ms
for `trsv` FLOAT32 at 4096 against cuBLAS's 0.274 ms. The inverse of the diagonal block stays set
aside, as in phase 32.

## A round that waits once (phase 53)

After phase 50 `trsv` FLOAT32 costs 18 to 23 µs a block of 128 rows at every order from 1024 to 8192
(RTX 3080 Ti, 2026-12-23), about twice the count of cycles above. A block solves four chunks, and a
later group must subtract those four as fast as they are solved, so either side costs near 5 µs a
chunk. The machine code of that build shows where a round of the later group waits:

1. It issues the 32 loads of the square.
2. It reads the flag of the block's end, then the flag of the chunk: two loads, one after the other.
3. It runs a device fence (`MEMBAR.ALL.GPU`), which orders every earlier load, those 32 included.
4. It loads the chunk of `x`, stores both in local memory, meets a barrier, subtracts and meets a
   second barrier.

These latencies follow one another. Phase 53 leaves two of them, the chunk's flag and its `x`:

- **The loads leave one round early.** `ask` issues the loads of the next square as soon as the
  current one is in local memory, before the barrier and the subtraction, and `place` stores them a
  round later. The barrier does not hold them: in the built kernel no `BAR.SYNC` waits on a load,
  and one passes with a load pending. The rounds inside the block do the same, so the square of the
  block's first chunk is under way before the last earlier chunk is subtracted.
- **One flag a round.** A group asks for the flag of a block's end at the block's first chunk only.
- **An acquiring load in place of a fence.** `GroupTickets::wait` and `is_ready` read the flag with
  acquire order. The leader's load pairs with the publisher's releasing store as the fence did, and
  the group barrier after it hands the order to the other items. It waits for no earlier load.

- **No test for the diagonal.** A square lies below the diagonal, so `SweepLines` and the band sweep
  read it through the brick `UnitDiagonal` wraps (`OffDiagonalBrick`). With a test on every load the
  FLOAT32 kernel for a unit diagonal holds 465 branches against 113 for a stored one, and a block
  takes 17.6 µs against 13.3 at about 1.9 GHz (RTX 3080 Ti, 2026-12-23).

The batch of 32 terms lives across the subtraction and the chunk solve. Those regions hold 60 to 130
live registers of 255, and the batch takes 32 in FLOAT32 and 64 in FLOAT64. No arithmetic changes,
so the bits stay.

At 8192 `trsv` FLOAT32 then takes 0.880 ms, 13.8 µs a block with the core at 1665 MHz, and `tbsv`
with 512 off-diagonals 0.868 ms (RTX 3080 Ti, 2026-12-23). The first is over the phase's 0.8 ms.

## Sizes read from the device (phase 54)

The sizes of phase 50 were constants of the running value's width, which only shrank where a device
was smaller than the RTX 3080 Ti. The plan now takes them from the device:

| Size | Taken from | RTX 3080 Ti |
| --- | --- | --- |
| Rows of a block | The most rows, a power of two up to 256, whose items fit the kernel's group limit and at whose local memory the device holds a group on every compute unit at once | 128 in FLOAT32, 64 in FLOAT64 |
| Vectors of a group | 4, or 2 for a running value above 4 bytes on a card without fast FLOAT64 units, then as many as fit | 4 and 2 |
| Widest band of the window sweep | The window's rows, the widest sub-group or 32: a row then reads no value older than the window before its own | 32 |

A larger block saves handoffs through global memory, so the plan takes the largest that fits.
Fitting one group is not enough. The RTX 3080 Ti reports 101 376 bytes of local memory, yet its
driver holds 160 groups of 33.9 KB at once and one group of 67.7 KB
(`urKernelSuggestMaxCooperativeGroupCount`). Blocks of 256 rows would run the sweep in one group, a
block after another: `trsv` FLOAT32 4096 then takes 2.51 ms (2026-12-23). The plan therefore asks
`co_resident_groups` for each size and refuses one that holds fewer groups than the device has
compute units. The vectors of a group share one unit, and the last block of a solve is the most work
one unit gets. Where FLOAT64 runs at a sixty-fourth of the FLOAT32 rate, four vectors would hold
that unit longer than the whole chain takes, so two run there.

`Device::has_fast_doubles` (`launch/double_rate.hpp`) names these from their makers' peak rates:

| Architecture | Card | FLOAT64 to FLOAT32, TFLOP/s |
| --- | --- | --- |
| `sm_70`, `sm_80`, `sm_90` | V100, A100, H100 | 7.8 to 15.7, 9.7 to 19.5, 34 to 67 |
| `gfx908`, `gfx90a`, `gfx942` | MI100, MI250X, MI300X | 11.5 to 23.1, 47.9 to 47.9, 81.7 to 163.4 |
| `intel_gpu_pvc` | Max 1550 | 256 operations a cycle and core in both |

Every other architecture counts as slow, an unknown one included. So does `sm_100`: no figure of
NVIDIA's own was found for it on 2026-12-23.

The loads in flight, 32 or 16, stay a constant: they size an array at compile time, so each choice
would be one more kernel to build. Only the RTX 3080 Ti has timed these sizes; on another card they
are an estimate the benchmarks can correct.

## The transposed sparse solve (phase 51)

A transposed `sptrsv` runs in one work-item: it solves a row and pushes its terms into the rows it
reaches. At one million rows and 16 entries a row it takes 3141 ms in FLOAT32, where the
untransposed solve takes 276 ms (`benchmark_sparse`, 2026-12-22).
That is one kernel longer than the 2 s after which Windows by default resets a display driver
(B-180).

`sptrsv_by_columns` gives it the window sweep. It lays A out by columns in leased scratch with
`build_csc_view`, as the transposed `spmv` does, so column `s` of A is row `s` of op(A). The sweep
kernel reads its rows through one of two types, `CsrSolveRows` or `CscSolveRows`, and is written
once. `CscSolveRows` hands a column's entries over in the order the solve reaches their rows, from
the last one up when op(A) is upper triangular. That is the order in which the one-item solve pushes
them, so the bits stay. The one-item solve remains for a CPU and past 32-bit counts. The view takes
8 bytes an entry in FLOAT32, 128 MB for 16 million entries, the same lease `spmv` makes.

Both directions also load ahead, as step 3 of [the band sweep](#the-band-sweep-phase-37) does: the
row offsets two windows ahead, since the entries need them for their addresses, and the right-hand
side and the first batch of entries one window ahead. None of these depends on `x`, so their latency
falls under the solve. A row of at most `K_STAGE_LOADS` entries whose earlier values lie in the last
window then reads nothing from global memory while the group waits.

The band sweep and the sparse sweep solve a window through one function, `solve_window`, and the
block sweep solves its chunks through the same `ChunkSolve`
(`blas_kernels/sycl/level3/chunk_solve.hpp`).
