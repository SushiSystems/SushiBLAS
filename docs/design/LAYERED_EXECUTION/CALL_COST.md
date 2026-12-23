# What one call costs on the host

A page of [layered execution](README.md). It holds phase 27: the host time a SushiBLAS call spends
before its kernel reaches the device, and the change to the scratch shelf that removes most of it.

## Measured

RTX 3080 Ti, Windows 10 IoT LTSC (WDDM driver), Release, chain layer, 2026-12-15. Each row is the
median of the 10 timed iterations of `measure` in
`modules/operations/benchmark_harness/include/SushiBLAS/benchmark_harness/benchmark_harness.hpp`:
record one operation, build the plan, run, wait. The columns come from the SushiProfiler record
the harness writes when `SB_BENCH_PROFILE` names a folder; the record adds about 7 µs to a call
(`copy` FLOAT32 16M: 0.182 ms in the benchmarks table, 0.189 ms with the record).

| Call | Wall | Submit | Device span | Queued to start |
| --- | --- | --- | --- | --- |
| `copy` FLOAT32 65 536 | 24.5 µs | 17.2 µs | 6.1 µs | 7.4 µs |
| `dot` FLOAT32 65 536 | 47.7 µs | 39.8 µs | 22.5 µs | 7.0 µs |
| `nrm2` FLOAT32 65 536 | 59.3 µs | 47.2 µs | 28.2 µs | 9.0 µs |
| `gemm` FLOAT32 1024, depth sliced | 216.0 µs | 40.7 µs | 196.1 µs | 7.2 µs |
| `gemm` YOLOv4 F 2888 x 512 x 2304, tiled | 693.1 µs | 18.2 µs | 673.2 µs | 5.9 µs |
| `trsv` FLOAT32 4096 | 5112 µs | 521.8 µs | 5068 µs | 7.3 µs |

`device_ceilings` puts the floor of one empty kernel, submitted and waited on, at 9.17 µs on this
card. Recording takes 0.5 µs and the plan build 0.5 µs (`blas.record`, `plan.build` with
`plan.reuse`); SushiRuntime's `chain.submit_step` holds the rest of the host time.

Three readings follow from the record:

- A task body that leases scratch and notes work on it pays 31 to 50 µs in submit; one that keeps
  no lease pays 15 to 18 µs. GEMM shows both on one kernel family: the tiled YOLOv4 F and dX shapes
  submit in 15.3 to 18.2 µs, the depth-sliced shapes in 31.8 to 50.5 µs. The lease call itself,
  `blas.scratch.lease`, takes 0.7 to 0.8 µs.
- The Level 1 reductions take a counter cell from the lease (`dot.cpp`, `fold_counter`), so no
  memset is submitted. Their extra submit time comes from the lease, not from a second command.
- A node that submits several kernels pays the submit for each: `trsv` at 4096 submits 32 in
  522 µs. [Solve sweeps](../PUBLIC_SEAM/SOLVE_SWEEPS.md) removes those launches.

What the 15 to 35 µs is has not been measured. The inference: `ScratchShelf::give_back_lent`
(`modules/engine/engine/include/SushiBLAS/engine/scratch_shelf.hpp`) asks the state of every event
noted on a block when its last handle drops, and the next lease runs `reclaim_completed`, which
asks again for every pending block. Each answer is a driver query, and under WDDM a query on an
event can flush the batched command buffer. A zone around each call settles it.

## Design

### Zones first

Three zones split the submit: `blas.scratch.return` around `give_back_lent`, `blas.scratch.reclaim`
around `reclaim_completed`, and `blas.task_body` around the task body a node submits. The profile
then separates SushiBLAS's own host time from SYCL's, and the rest of this page is checked
against it before it is built.

The shelf's zones go through `Internal::in_scratch_zone` with a `ScratchZone` (`profile_hooks.hpp`),
one hook for the lease, the return and the reclaim, so `scratch_shelf.hpp` still includes no
profiler header. `blas.task_body` is written in `graph_task_sink.cpp`, a source file, directly.

### Scratch reuse in queue order

A block whose work was submitted to an in-order queue can serve the next lease on that queue at
once: the queue starts the next task only after the noted work ends, so nothing needs to be asked.
This is the rule of the stream-ordered allocator CUDA added in 11.2 (`cudaMallocAsync`) and of
PyTorch's caching allocator, which keeps a pool per stream.

- The shelf keeps a block returned with noted work on an idle list of its queue, and asks no event
  for its state.
- A lease from the same in-order queue takes that block with no wait and no query.
- A lease from another queue, or from an out-of-order queue, takes only a block whose noted work
  has ended, read through an event query; when none has, it allocates. The shelf never waits.
- A query runs in `trim()` and `close()`, which hold a block whose work still runs, and when no
  idle block of the size class belongs to the asking queue.
- The fold counter keeps its rule: zero when leased, set back to zero by the last folding item.

The shelf owns the choice of block (`ScratchShelf::lease_block`, `engine/scratch_shelf.hpp`), and
a task body takes the block it is handed with no events of its own to add, so the reuse rule
changes in one place. `ScratchBuffer` takes the queue of the lease; no other interface changes.
A block that serves its queue again is never asked for its state, so a kernel that failed before
setting the fold counter back to zero is not seen there.

### Device time beside wall time

With `SB_BENCH_PROFILE` set, `ResultTable` adds a `device ms` column: the median over the timed
iterations of the device spans of each iteration. A row then shows how much of its time is host
cost and how much is kernel time, which the cuBLAS and rocBLAS comparisons in
[the benchmarks](../../reference/BENCHMARKS.md) need. The change is in
`modules/operations/benchmark_harness`, a module no topic owns. The harness adds a run observer
through `Runtime::add_run_observer()`, which turns on the runtime's device timing. Each run's
span is its first record's start to its last record's end on each device, the widest device's.
An iteration that ran no graph, such as a kernel submitted straight to a queue, has no span, and
its row prints `-`.
