# Layered execution in SushiBLAS: report

**Status:** Open — B1 to B12 landed on 2026-10-24; not built yet.

## B1

`Test::RecordingFixture` (`modules/engine/engine_fixture/`) owns a `SushiRuntime::Graph` and a
`TaskRecorder` over its recorder, the engine's scratch pool and mode. `GraphProbe` holds one and
no `RecordedGraph`; its public interface is unchanged, so no test changed. `run()` empties the
graph after a run that succeeded and keeps it after one turned away with `InvalidState`, as
`RecordedGraph::run()` did.

Verification: `clang++ -fsyntax-only` of the probe's test, the fixture's test and three probe
users in other modules; the checkers under `tools/` pass. The other 16 probe users were not
syntax-checked. Not built: the owner ruled that each repository is built once at the end.

## B2

The tests record through `SushiBLASTest::recorder()`, a `RecordingFixture` the fixture holds
over its engine, and run with `recording->run()`; `set_mode()` sets the mode of the engine and
of the recorder together. The examples and the package test write the design's four lines and
run `graph.run()`. A runtime graph keeps its nodes after a run and refuses an empty run, so the
examples that record twice call `graph.clear()`.

Left for later tasks: `IO` and its tests (B3), the benchmarks (B4), and the tests whose subject
is `Engine::execute()` or `discard_recorded()` (B5 deletes them). About 120 of the mechanically
migrated test files were not syntax-checked; 38 were, one or more per changed folder.

## B6

`write_binding.hpp` mirrors `read_binding.hpp`. `bind_writes(bind_reads(f, reads...), writes...)`
calls `f(i, reads..., writes..., scalars...)`; the reverse nesting does not compile.
`WriteBound::declare_into` runs after the reads are declared: a tensor already read gains one
write region, a repeated write is skipped, and a write that overlaps a read region without being
it is refused. `AddressedOp::typed` calls a qualified `Detail::narrow_for`, so `scalar_binding.hpp`
now narrows any op with a `narrow<T>()` member. The accessors `element_dtype()` and `IsWriteBound`
that B7 needs land with this change, in the same two headers.

Seen and kept: `write_dtype` duplicates `read_dtype` in a few lines.

## B11

`ordered_sum(span<const Tensor> inputs, span<const double> weights, Tensor& out)` runs one
functor on both paths: each element reads input 0 to n-1 in order, so the work-group size cannot
change the result. `Half` accumulates in `float` and rounds once; a complex input takes its real
weight per component, so no complex product enters the rounding; integers add through
`wrapping_add` and refuse a weight other than 1. The kernel carries the input addresses and
weights by value, which caps n at `K_MAX_ORDERED_SUM_INPUTS` (32); a scratch table would lift
the cap.

## B8

`SignalOps::convolve_1d` lives in `modules/operations/signal/`, with its kernels in
`modules/kernels/signal_kernels/`: a first version went into `SpatialOps`, and the owner moved
it to a family of its own on 2026-10-24. The SYCL kernel runs one work-item per output sample
over `Device::plan_1d` and accumulates in `Accumulator<T>` (`Half` in `float`), k ascending; it
is not tiled, for want of a measurement. The reference kernel sums in double. The family has a
constructor over `TaskRecorder&` only. Its names stay apart from the quarantined
`TransformsOps` of `experimental/signal`.

Seen and kept: the spatial and signal tests copy the same helper block (`tensor_from`,
`elements_from`, `residue_pattern`); the spatial_kernels README names dependencies its CMake
does not list.

## B9

`BlendOps::blend_transforms` lives in `modules/operations/blend/` with its kernels in
`modules/kernels/blend_kernels/`, shaped as `SignalOps` is; the owner ruled it out of
`SpatialOps` on 2026-10-24. A `[P,3]` point is a position (w = 1), a `[P,4]` point is homogeneous
and its output holds w; a 3×4 transform has the implicit row (0,0,0,1). Indices are INT32 or
INT64; weights need not sum to one. One work-item per point, j ascending then component
ascending, `Half` accumulating in `float`. An index outside `[0, T)` adds no term in either mode,
since device-resident indices cannot be checked when the call is recorded.

Seen and kept: signal and blend repeat the dense-rows helper and the kernel structure as the
family pattern.

## B12

`modules/engine/cluster/` builds under `SB_ENABLE_DISTRIBUTED`, which also turns on SushiRuntime's
distributed layer. A pack lays its tensors out in one segment per type, in `Core::DataType`
order, each non-empty segment on a 128-byte boundary; `PackLayout` is its own brick, so a worker
builds a layout from shapes alone. The fingerprint is a 64-bit FNV-1a over a fixed little-endian
byte sequence (version, entry count, per entry type, type size, layout, rank, extents, offset and
size, then each segment and the total); a big-endian host fails to compile. The operation name of
a remote task is `"<name>:<16 hex digits of the fingerprint>"`, so a worker of another layout
never advertises it, and `bind_views()` refuses a view count or a size it does not expect. A pack
allocates shared USM on device 0, so `Cluster::share()` accepts it; gather and scatter record
through `TaskRecorder::record_pair`. `record_remote()` takes the runtime recorder, since
`TaskRecorder` has no registered-task path, and cannot keep packs alive: their life is a
precondition. `ordered_sum()` is not used here; the gradient sum is SushiAI's.

Seen and kept: `PackSpan::as<T>()` uses `Detail::HostDataType` from `tensor`'s internal
namespace; `tensor_pack.cpp` casts away the const of a scatter target's data. No fingerprint
golden is pinned yet: the first run gives the value.

## B3

`IO` needed nothing in place of the engine: it copied through each tensor's own queue and used
the engine only to run its graph first. It now has no constructor and no member. A host or shared
tensor is read in place; a device tensor is copied with `queue.memcpy(...).wait()` on the event
the copy returns. The three host-transfer tests that checked the flush now record, run and read in
the caller's order. `IOStatus::RunFailed`, which nothing returns any more, is removed by the
owner's ruling of 2026-10-24. RW-4 keeps only the split by format.

SushiAI's two checkpoint savers never call `IO`; their unread `Engine&` can go (A0 left it for
this change).

## B4

`Bench::measure(BenchmarkGraph&, Record)` records each iteration on an empty graph, runs it and
clears it, so recording, the plan compile and the run stay inside the timing as they were;
replaying one recording would skip the compile, since `PlanCache::stale` is false for an
unchanged graph, and would change what a number means. `BenchmarkGraph` owns a runtime graph, a
`TaskRecorder` over it and a reused `RunReport`; it is not `Test::RecordingFixture` because that
fixture includes gtest and the benchmark programs link none. One `Graph` construction per
iteration leaves the timing, and the environment line reads `record mode:`.

Seen and kept: `BenchmarkGraph` repeats the fixture's graph, recorder and run-and-clear logic; a
gtest-free base in `engine_fixture` would serve both, a boundary for the owner.
`print_environment` and `device_supports` still take an `Engine&` for a probe tensor and the
layout.

## B7 and B10

`IndexOps::for_each(count, bound, options)` and `for_each(capacity, count_tensor, bound, options)`
take only a `bind_writes` bundle, so a task always declares a write. A fixed count runs through
`IndexTask`; a late count goes through `TaskRecorder::record_late_pair`, which records the
runtime's dynamic node, so the launch is the count a previous node wrote, not the capacity with a
guard (the owner's ruling of 2026-10-24). The count is an INT32 tensor in host memory, named to
the runtime by `Interop::borrow` over its storage; an INT64 count is refused. A first version
retyped `Storage` as a `Buffer<std::uint32_t>` for this one consumer and was reverted. The kernel
capture of a dynamic node must be device-copyable and cannot hold the operands' storage, so the
recorder keeps a liveness token over every operand's storage and the count until the next late
record on an empty graph; a run after the recorder is gone is refused as `DanglingResource`. The
determinism class rides `TaskDescription` into `NodeOptions::determinism` (the owner's ruling).
B10's test shows a node recorded inside `Recorder::within` carries the scope's class and key.

Seen and kept: `ScratchPool` now hands `TaskRecorder` its runtime; a `Runtime&` on the
`TaskRecorder` constructor is the cleaner shape and lands with B5, which changes every
construction site anyway.

## B5

`Engine` keeps the runtime, the scratch pool, the tensor factory, the random stream, the layout and
an execution mode, and holds no graph; `RecordedGraph` is deleted with its test. The eight
families lose their `Engine&` constructor and their include of `engine.hpp`; `SparseBLAS`, an
unused placeholder (KI-9), takes a `TaskRecorder&`. `check_engine_seams.py` gains
`rule_removed_engine_members`, which fails an engine graph member or a `*Ops`/`*BLAS` constructor
over `Engine&`. SushiAI uses none of what went. A docs-sync worker, under the owner's exception of
2026-10-24, made the manual true again, `ENGINE_AND_RECORDER.md` most of all.

## B4, follow-up

The owner ruled that the fixture and the benchmark harness share one gtest-free owner of a graph.
`RecordingGraph` lives in a new engine-tier module `recording_graph`, built under
`SB_BUILD_TESTS OR SB_BUILD_BENCHMARKS`, since B5 took graphs out of `engine` itself.
`RecordingFixture` holds one by composition and adds `run_succeeds()`; the benchmarks use it
directly and `BenchmarkGraph` is gone. Adopting the fixture's run changes two things for the
benchmarks: an empty graph's run succeeds, and a run refused as `InvalidState` keeps its tasks.

## B14

`make_sushi<Storage>(Storage::Borrowed{}, runtime, std::move(buffer))` builds a storage over a
buffer it does not own; every `Storage` in the tree is made through `make_sushi`, so a tagged
constructor keeps the one creation idiom. Its size is the buffer's and its base is aligned to
`alignof(std::max_align_t)` at least; no kernel relies on the 128-byte alignment of owned storage
(only the `Tensor::is_aligned()` query names it, and its comment now says so). `OperandSet`
collects one liveness observer per distinct borrowed storage and `TaskRecorder` declares them on
the task, so the runtime refuses a run after the owner let go; an owned-only task adds nothing.

Seen and kept: `Storage` serves two lifetimes behind a flag, since a second storage type would
make `Tensor::storage` polymorphic; two tests carry near-identical helpers for owned memory.

## B15

`UInt32 = 7` is appended, so no value changes, and `K_DATA_TYPE_COUNT` writes the number of types
once. `is_real_dtype` became an explicit list, since by elimination it would have counted `UInt32`
as real. `domain_of(UInt32)` is `Domain::None`, which no domain admits, so every computing
operation refuses it through its existing dtype check and no kernel gains an instantiation; copy,
fill and comparison stay refused too, which costs nothing and can be widened later on purpose.
`.npy` and the text render support it; the `.sushi` header stores the enumerator as before and an
older reader refuses value 7 in words, so the format version stays. A pack gains an eighth segment
and its fingerprint version moves to 2.

Seen and kept: `TypedTaskBody` and `with_element_type` are two dtype switches kept in step by hand;
`random/dispatch.hpp` keeps a hand-written dtype list for its message.

## B16

`TensorPack::tensor(index)` and `segment_tensor(dtype)` mirror `BoundPack::tensor()` and
`segment()`; `view()` already names the runtime `BufferView`, so the names stay apart. Both are
plain `Tensor`s over the pack's storage, so a view outlives the pack it came from. `BoundPack`,
which holds only a worker-side address, gains nothing until a worker needs a tensor there. The
`ordered_sum()` test sits in the umbrella tests, since `cluster` lies below `elementwise`, and is
built only under `SB_ENABLE_DISTRIBUTED`.

## B17

SushiEngine's SushiBLAS adapter found that `convolve_1d` and `blend_transforms` took no name and
no determinism, so their engine nodes were anonymous and `Unstated`. Both take a trailing
`OperationOptions`; a call without it keeps the operation's name and `Unstated`, through an
overload, since a default argument cannot hold a name while an empty one is refused. The first
round made `signal` and `blend` include `index` for its `IndexOptions`, a sibling edge for a type
no family owns, with the record-time check copied twice. The orchestrator ruled the move: the type
is `OperationOptions` in the engine module, with one shared check, and `index_options.hpp` is gone,
with no alias since the branch is unreleased. The blend takes `UInt32` indices, a count type held
and not computed on, as B15 allows.

## B18

Each primitive takes one trailing window struct (`ReduceWindow`, `SegmentedReduceWindow`,
`PrefixScanWindow`, `CountingSortWindow`) whose default is offset 0, so every existing call compiles
unchanged; a per-operand window type in place of `Buffer<T>` would break the deduction of `T` and
double the overloads. Each operand's length is what the primitive touches, and only the segmented
reduction's values take a count, which runs to the buffer's end by default. Segment offsets and the
indices the sort writes are relative to the keys' or values' window, so a window equals a compact
buffer. The access is the window's byte interval on the buffer's own key, narrowed from `Reads()`,
so the buffer's liveness observer stays. A call without a window now declares the interval it
touches, not the whole buffer: every real hazard is still ordered, and a node over an untouched
tail is no longer serialised after it. The fit check is overflow-safe and names the operand.

## B19 and B20, the branch review

A review found `ordered_sum` reading `double` weights in device code for single-precision types;
the weights narrow once on the host to the accumulation type, which the old kernel already cast to
before each multiply, so no bit moves. Three read-only seams took a `bind_writes` bundle depending
on include order; all eight refuse it, and `read_binding.hpp` declares the write-bundle overloads.
A pack's device is an argument, since a worker builds a pack from a layout before any tensor
exists. The late-count hold lived in `TaskRecorder`, while SushiEngine and SushiAI build a recorder
per call, so every replayed late node would have been refused as `DanglingResource`; the
orchestrator ruled that the hold belongs to the graph's owner. `LateCountHold` is public, the
recorder takes it by reference, and `RecordingGraph` owns one and releases it after a run or a
discard. A hold shared by several graphs keeps every token until its owner releases it.

## B21

SushiEngine's physics and matter passes read and write their bodies, positions and lambdas, and
`for_each` could declare them only as writes. SushiRuntime has no read-write intent of its own: a
region in both the read and the write list is read-write, and a worker pulls only a node's inputs,
pinning an output to whatever its cache holds (`dispatch_executor.cpp` 483-494,
`worker_buffer_cache.cpp` 354-377). So a read-modify-write kernel declared as a write alone reads
stale bytes on a worker. `bind_updates` declares an operand as one read and one write through the
existing `OperandSet::updates`; a functor takes reads, then updates, then writes; an update may
overlap no other operand, not even an equal one, so the functor never holds two pointers to one
tensor. A `for_each` task carries a lambda no worker can register, so no test offloads one; the
rule matters for registered kernels.

## B22

The graph primitives sit in `foundation`, below the engine that holds `OperationOptions`, so they
take a `PrimitiveOptions` of their own with the same two fields; `std::nullopt` keeps an unnamed
call as it was, since an empty name is a refusal. A primitive that records one node names it
`<name>`; one that records several names each `<name>.<stage>`, with the stages listed in the
module README, so a fixed `segmented_reduce` reports `<name>` and a late one `<name>.resolve` and
`<name>.segment`. A null or empty name, or a class outside the enum, is `InvalidGraph` before
anything is recorded.

## The audit

A late `for_each` planned at a capacity of zero returned before recording, which skipped its
count's type and residency checks and let a live count above zero run silently; only a fixed count
of zero records nothing now.


## The final build

The first configure stopped on `graph_probe`'s edge to `engine_fixture`, which the same-layer edge
list lacked. The suite then passed 3001 of 3028. In code: an emptied recording graph kept
SushiRuntime's compiled plan, which holds a copy of every task body, so operands and scratch stayed
held after `run()` (SushiRuntime's `Graph::clear()` now frees the plan, R18); a `LateCountHold` token's deleter kept
its storages for as long as any observer of the token lived (it drops them when the token dies); and
`record_remote` compared rule counts, which an open rule scope keeps unchanged, so a recording read
as refused (it compares node counts). In tests: a reference test read a tensor before running its
graph, which IO has not done since it stopped running graphs, and a plan-label helper looped over a
member of a destroyed temporary. All 3028 pass, with the CLI's 104 and the package check.

## Dispatches

```
dispatch: B1 — sonnet medium, 31 turns, passed, rung 1
dispatch: B2 — sonnet medium, 112 turns, passed, rung 1
dispatch: B6 — sonnet medium, 46 turns, passed, rung 1
dispatch: B11 — sonnet medium, 48 turns, passed, rung 1
dispatch: B9 — sonnet medium, 77 turns, passed, rung 1
dispatch: B12 — opus low, 99 turns, passed, rung 1
dispatch: B3 — sonnet medium, 53 turns, passed, rung 1
dispatch: B4 — sonnet medium, passed, rung 1
dispatch: B7 — sonnet medium, 69 turns, then B7b sonnet medium, 87 turns, then B7c sonnet medium, 88 turns, passed, rung 1
dispatch: B10 — haiku medium, 38 turns, passed, rung 1
dispatch: B5 — sonnet medium, 89 turns, passed, rung 1
dispatch: B4 follow-up — sonnet medium, 52 turns, passed, rung 1
dispatch: B14 — sonnet medium, 69 turns, passed, rung 1
dispatch: B15 — sonnet medium, 80 turns, passed, rung 1
dispatch: B16 — sonnet medium, 44 turns, passed, rung 1
dispatch: B17 — sonnet medium, 87 turns over two rounds, passed, rung 1
dispatch: B18 — opus low, 75 turns, passed, rung 1
dispatch: B19 and B20 — opus low, 158 turns over two rounds, passed, rung 1
dispatch: B21 — opus low, passed, rung 1
dispatch: B22 — sonnet medium, passed, rung 1
dispatch: final-build fixes — opus low, passed, rung 1
dispatch: docs-sync after B5 — sonnet medium, 18 turns, passed, rung 1
dispatch: B8 — sonnet medium, 55 turns, then B8b sonnet medium, 28 turns, passed, rung 1
```

## Work left under B-104

These follow-ups of the work-sharing change stay in this work folder, under B-104, until one of
them is taken up as its own entry.

- Price a sparse row part by its stored entries, not by its rows. Done when parts of a CSR matrix
  with uneven rows carry equal stored entries in a hand-worked sizing test.
- Fill the row product geometry once instead of in each level 2 operation. Done when gemv, symv,
  spmv and sbmv build their `RowProductGeometry` through one function.
- Allocate a reduction's leaf slots only when the runtime cuts the node. Done when a sharing
  engine recording a reduction the runtime runs whole allocates no slot buffer, checked by a test.
- Split the axis reductions along their segments. Done when an axis reduction states a split on
  segments and a part writes exactly its segments, with a test.
- Measure the local memory, solve panel, product vector and fold leaf constants. Done when
  `K_LOCAL_MEMORY_RESERVE`, `K_LOCAL_ARRAY_ALIGNMENT`, `K_PRODUCT_UPDATE_VECTORS`, `K_SOLVE_PANEL`,
  `K_LANE_SOLVE_VECTORS` and `K_FOLD_LEAF` each cite a benchmark row.
- Split `scratch_lease.hpp`, which holds three concerns. Done when lease, lending and return each
  sit in their own header with a test.
- Bring the blas_seam_kernels README under its 800-line ceiling. Done when check_docs_truth
  reports no page length for `modules/kernels/blas_seam_kernels/README.md`.
- Test a split SYMV through the operation past the workspace gate. Done when a Medium test records
  a SYMV that takes the row product path and runs its registered part over a sub-range.
