# Layered execution

**Status:** Open — phases 21-23, 27 to be verified
**About:** SushiBLAS's share of the stack's layered execution: the library becomes the one door to computation for SushiAI and SushiEngine.
**Modules:** modules/engine/engine

## Problem

SushiBLAS's share of the stack's layered execution: the library becomes the one door to
computation for SushiAI and SushiEngine, records only into the graph its caller owns, offers a
per-index seam with declared reads and writes, gains two general operations, and carries the
tensor side of a training run over several machines.

Each repository of the stack holds its own share in a document of this name:

| Repository | Its share |
| --- | --- |
| SushiRuntime | Placement class and key, scopes, topology, placement rules, the distributed layer's needs |
| SushiBLAS | This document |
| SushiAI | Data-parallel training over five machines; it also holds the programme's backlog entry |
| SushiEngine | Two lanes behind one contract, SushiBLAS in the runtime lane and SYCL-free host tier in the native lane; placement scopes; continuum domains on several machines in the runtime lane |

What exists in the source, read on 2026-10-19:

Read from the source on 2026-10-19.

- `Engine` (`modules/engine/engine/include/SushiBLAS/engine/engine.hpp`) holds the runtime, a
  `ScratchPool`, a `RecordedGraph`, a `TaskRecorder` over that graph's recorder, a
  `TensorFactory` and an `RNGStream`. `execute()` returns `graph_.run()`, and
  `discard_recorded()` drops what was recorded.
- `TaskRecorder` already records on any `SushiRuntime::Recorder` it is built over:
  `TaskRecorder(SushiRuntime::Recorder&, ScratchPool&, ExecutionMode = Auto)`. Its private
  `insert()` is the one caller of `Recorder::task()`.
- Every operation family is a view over a `TaskRecorder`: `BLASOps` has a constructor that
  takes `Engine&` and one that takes `TaskRecorder&` (`blas/blas.hpp`); so do the elementwise,
  sparse, spatial, logic, reductions, nonlinear and random families.
- SushiAI's `CompiledStep` already works the way this document asks of everyone: it records on
  its own `SushiRuntime::Graph` through a `TaskRecorder` built over that graph's recorder, and
  borrows only the engine's scratch pool, mode and random stream
  (`sushiai/modules/core/graph/source/compiled_step.cpp`).
- What calls `Engine::execute()` or `discard_recorded()`: `IO` through two helpers at nine call
  sites (`operations/io/source/io.cpp`), the benchmark harness (`benchmark_harness.hpp`), six
  example programs, the package test and about fifteen test files; in SushiAI,
  `run_recorded()` and `discard_recorded()` of `modules/core/execution` and four test files.
  `IO` takes an `Engine&` (`io/io.hpp`), which is why every `IO` call runs the whole recorded
  graph first (RW-4).
- `functor_map` holds the per-element seam: `MapTask` (one output from some inputs), `ZipTask`
  (N tensors advanced together), `bind_scalars`, and `bind_reads` with `read_as_element` and
  `read_as<U>`. A functor writes only its own element. Its headers are installed, but no page
  says they are a public surface.
- No 1-D convolution exists outside the quarantined `experimental/signal` (FFT only); no
  weighted sum of indexed transforms exists; `gemm` batches above rank 2 and nothing batches a
  `gemv` (RW-45).
- The build pins no SushiRuntime version (KI-26, RW-89).

## Solution

### Roles

| Layer | Role | Never |
| --- | --- | --- |
| SushiRuntime | The one scheduler: graphs, memory, dependencies, placement, transport | Computes |
| SushiBLAS | The one door to computation: operations recorded into the recorder it is handed | Runs a graph, orders work, picks a device or a machine |
| SushiAI, SushiEngine | Own a graph per step or per frame, open placement scopes, combine their formulas with SushiBLAS's operations | Write a device kernel outside SushiBLAS, touch a transport |
| The person running it | Writes the placement rules | |

### The owner's rulings

Made on 2026-10-19.

Made on 2026-10-19.

| # | Subject | Ruling |
| --- | --- | --- |
| 1 | The engine's graph | `Engine` keeps no graph and has no `execute()`. Every operation records into a recorder its caller owns |
| 2 | General operations | The computations SushiEngine writes by hand today and that other fields can use enter SushiBLAS under general names, never as a field's kernel |
| 3 | Field formulas | A formula of a field, such as a physics constraint projection, stays in its field and runs through a SushiBLAS per-index seam whose reads and writes are declared |
| 4 | Placement | SushiBLAS stamps no placement of its own; its nodes take the class and key of the caller's scope |
| 5 | Grain across machines | SushiBLAS does not offload its operations one at a time |
| 6 | Gradient types | The exchange of a training run works for every data type |
| 7 | Order | SushiRuntime's share comes first, SushiBLAS's second, SushiAI's third |

Decided on 2026-12-15, with the owner's choices handed to the work: `ScratchBuffer::after()` joins
the engine (phase 27). A lease that takes a block last used on another queue must order after that
queue's work, and the shelf hands the events to the task body instead of waiting on them itself.

### SushiEngine's native lane

SushiEngine builds a lane without SYCL for the platforms SushiRuntime cannot reach, without
distributed support. The owner ruled on 2026-12-10 that the engine owns no general math: SushiBLAS
gains a host tier that builds without SYCL, and the engine's native lane calls it in place of a BLAS
of its own (PUBLIC_SEAM phase 8). SushiBLAS holds general numerical kernels only and knows no
physics. Its SYCL-free value-type and fold headers, such as `BLAS::fold_fixed_order`, are included
by the engine's native backend, so a change to them is checked against SushiEngine's native CI job.

## Literature review

None.

## Design

### An engine without a graph

`Engine` keeps what is per process: the runtime, the scratch pool, the tensor factory, the
random stream, the execution mode and the layout. It loses `RecordedGraph`, its `TaskRecorder`,
`execute()`, `discard_recorded()` and `recorder()`.

A caller that owns a graph builds a `TaskRecorder` over that graph's recorder and the engine's
scratch pool, and builds the families over it, as `CompiledStep` does:

```cpp
SushiRuntime::Graph graph = runtime.graph();
SushiBLAS::TaskRecorder recorder(graph.recorder(), engine.scratch_pool(), engine.mode());
SushiBLAS::BLASOps blas(recorder);
blas.gemm(a, b, c);
graph.run();
```

The family constructors that take `Engine&` go with the engine's recorder. A caller that wants
one graph for a few operations, a test or an example, writes those four lines; the tests share a
fixture that holds them.

`IO` stops taking an `Engine`. A read or a save is a host action on a tensor whose writer has
run, and running it is the caller's business: `IO` reads what the storage holds when it is
called. RW-4 closes with this change.

### The per-index seam

```cpp
SushiBLAS::IndexOps index(recorder);
index.for_each(n,
    SushiBLAS::bind_writes(
        SushiBLAS::bind_reads(update_cell, read_as<CellState>(cells), read_as_element(inverse_mass)),
        write_as_element(fluxes)),
    SushiBLAS::OperationOptions{"continuum_flux", SushiRuntime::Determinism::Bitwise});
```

`IndexOps::for_each(count, functor, options)` records one task that calls `functor(i, reads...,
writes...)` for each `i` below `count`, on the device or on the host by the execution mode, with
the same functor on both paths as `MapTask` does. `bind_writes` is the counterpart of
`bind_reads`: it checks each tensor, declares it as a write region on the task and hands the
functor a typed pointer. A tensor named in both is declared once as read and written.

Two things the seam cannot check are part of its contract and written on it:

- **Disjoint writes.** Two indices of one call may write the same element only if the caller
  orders them, as a constraint colouring does. The seam declares whole tensors as written; it
  does not see which element an index writes. Under `ForceReference` the indices run in order on
  the host, which gives the result a test compares the device against.
- **A count known late.** A call may take a capacity and a count read at run time instead of a
  fixed count, for the ECS chunks and `CONTINUUM` tile/particle passes of SushiEngine whose size a
  previous node writes. It records through the runtime's dynamic node (`Residency::Device` count
  buffers supported once `SushiRuntime` `GRAPH_REPLAY` phases 10 to 11 land).

`OperationOptions` (`engine/operation_options.hpp`), which `IndexOps`, `SignalOps` and `BlendOps`
all take and check through one engine function, carries the node's name and a `SushiRuntime::Determinism` (`Unstated`, the
default, `Bitwise`, `Tolerant` or `Cosmetic`), which rides the task description into the runtime
node's `NodeOptions::determinism`, so a caller's contract travels with the node; the owner ruled
on 2026-10-24 that the class lives on the runtime node. A late count is a `UInt32` or `Int32`
tensor in host memory (SushiEngine's counts are `uint32`, phase 15), read by the runtime's dynamic node
through a buffer borrowed over the tensor's storage; an `Int64` count is refused rather than
narrowed.

`IndexOps` is a new operation family in `operations/index/`, beside the index operations RW-94
asks for. `write_binding.hpp` and `index_task.hpp` join `functor_map`.
`docs/design/PUBLIC_SEAM/README.md`'s list of what is public gains `functor_map`'s bindings.

### Two general operations

| Operation | Computes | Its first user |
| --- | --- | --- |
| `SignalOps::convolve_1d(signal, taps, out[, options])` | For each row, `out[n] = Σ_k signal[n + K - 1 - k] · taps[k]`, valid mode, rows batched over the leading dimensions | SushiEngine's audio FIR, which feeds its history as the first `K - 1` samples |
| `BlendOps::blend_transforms(points, transforms, indices, weights, out[, options])` | For each point `p`, `out[p] = Σ_j weights[p][j] · transforms[indices[p][j]] · points[p]`, with 4×4 or 3×4 transforms | SushiEngine's linear blend skinning; morph and attachment blends after it |

Both have a serial reference path and a SYCL path, and take `Half`, `Float32` and `Float64`. Both
take a trailing `OperationOptions` for the node's name and determinism; without it the node is
named after the operation and `Unstated`. The blend's indices may be `Int32`, `Int64` or `UInt32`.
Dual-quaternion skinning has no general form and goes through the per-index seam.

### The cluster module

The tensor side of a training run over several machines. The design is in SushiAI's
`docs/design/LAYERED_EXECUTION/README.md`, section 6; this is what lands here.

```
modules/engine/cluster/                  built only when SB_ENABLE_DISTRIBUTED is on
    include/SushiBLAS/cluster/
        tensor_pack.hpp                  TensorPack
        cluster_binding.hpp              ClusterBinding
        remote_task.hpp                  record_remote(), bind_views()
        cluster_node_buffers.hpp         ClusterNodeBuffers
        worker_part_kernels.hpp          register_part_kernels()
modules/operations/elementwise/source/
    ordered_sum.cpp                      ElementwiseOps::ordered_sum()
```

| Brick | Does one thing |
| --- | --- |
| `TensorPack` | Lays an ordered list of tensors out in one flat buffer, one segment per type, and records the gather into it and the scatter out of it; hands out `tensor(index)` and `segment_tensor(dtype)` views over its buffer, so a sum reads the packs in place; its fingerprint hashes every offset, type, shape and type size |
| `ClusterBinding` | Holds the cluster and the kernel registry one engine works with and shares the buffer of a pack or the allocation of a tensor for its life; it exposes only what the bricks use, never the whole `Cluster` |
| `ClusterNodeBuffers` | Shares the buffers the nodes of a graph own, the slots of a fold, as they are allocated |
| `register_part_kernels()` | Gives a worker the kernels that run parts of an engine's operations ([work sharing](WORK_SHARING.md)) |
| `record_remote()` | Records a registered task over packs: the tensor form of the runtime's `record_registered_task()` |
| `bind_views()` | On a worker, checks each `BufferView` against a pack's layout and hands the segments back typed |
| `ordered_sum()` | Adds `n` tensors of one shape and type in index order, each with a weight, in one kernel |

`ordered_sum()` accumulates `Half` in `Float32` and rounds once after the last input; `Float32`,
`Float64` and both complex types accumulate in their own type; `Int32` and `Int64` add exactly
and wrap, and refuse a weight other than 1.

### Placement

SushiBLAS adds nothing to a node's placement. A node it records inside the runtime's
`Recorder::within(scope, ...)` carries the scope's class and key, because `TaskRecorder::insert()`
builds `NodeOptions` without them and the runtime stamps every node that has none. A test pins
this.

### Work sharing

How an operation states that its work can be cut, so that the runtime shares it among devices and
machines, is on its own page: [work sharing](WORK_SHARING.md).

### Submit-time successor release (phase 26) and direct fixed-kernel lowering (phase 28)

SushiRuntime releases a successor at submit time (`submit_release.hpp:58`) when a node submits
device work under `NodeOptions::orders_after_dependencies`. Phase 26 adds
`bool orders_after_dependencies = true` to `TaskDescription`, which `GraphTaskSink::add_pair`
forwards and clears under `ExecutionMode::ForceReference`. True is the default because every
`record_pair` body receives its dependency events and orders after them: a SYCL body passes them to
its kernel, and `Detail::HostOnlyBody` waits on them before it runs on the host. A body that
submits no device work is never released early, whatever the flag says.

`GraphTaskSink::add_pair` emits `Recorder::task(...)` (`ExecutionMode::Host`,
`SubmitForm::StepBound`), which keeps a graph with independent nodes off Layer 1/2
(`Chain`/`Replay`), unless the task promises `submits_fixed_work`, which makes its node
`SubmitForm::Fixed`. Phase 28 lowers single-kernel fixed dispatches onto `SushiRuntime::Recorder`'s
`SubmitForm::Fixed` command-group path (paired with `SushiRuntime` `GRAPH_REPLAY` phase 12, decided
2026-12-17) and keeps `Recorder::task` for multi-submission or host-orchestrated bodies.

A body names its one kernel in a const member `launch(KernelRun&)`, and its pair form calls the same
member, so the graph and the queue launch one kernel. `TaskRecorder::record_kernel` hands the member
to the `KernelSink`; under `ForceReference` it records the pair. The one-kernel elementwise, logic,
nonlinear and broadcast operations and `IndexOps::for_each` with a fixed count record this way.

Reductions, random fills, products and solves record a pair. Most submit several kernels or lease
scratch, which no single command group holds; a random fill and `gemv` launch one kernel and record a
pair all the same. SushiRuntime records a task body that promises to submit the same work every step
(`GRAPH_REPLAY` ruling 14), and `TaskDescription::submits_fixed_work` states that promise. [Bodies a command graph records](../../architecture/ENGINE_AND_RECORDER.md#bodies-a-command-graph-records)
says what the promise covers and which operations make none. Three decisions stand behind it:

- The task keeps the scratch its recorded body leased, and all recordings of the body share it. A
  recorded kernel names its addresses, so a block that went back to the shelf would be lent to
  another task while the replay still writes it. Sharing is safe because the runtime runs the copies
  of a step and the raced layouts one after another.
- A body a command graph cannot hold throws while it is recorded, and the plan runs as a chain. The
  body does not pick another kernel, which could round differently, so replay never changes a bit.
- GEMM, SYMM, HEMM and GMRES ask their own plan whether it launches resident groups and promise
  accordingly. The triangular solves learn that from the built kernel at submit, after the promise is
  due, so they make none.

### What one call costs on the host (phase 27)

A call that leases scratch spends 31 to 50 µs submitting on the RTX 3080 Ti where one that leases
none spends 15 to 18 µs. The measurements, the zones that locate the difference, and scratch reuse
in queue order are on their own page: [call cost](CALL_COST.md).

## Phases

Hierarchy first: what callers stand on before the callers move, and the engine's graph goes only
when nothing calls it. Each task has one acceptance criterion and one build. The manual pages a
task makes false (`docs/architecture/ENGINE_AND_RECORDER.md`, the module READMEs, the examples
README) change in its own commit.

| Id | Phase | State |
| --- | --- | --- |
| 1 | A test fixture that owns a runtime graph and a `TaskRecorder` over it; `GraphProbe` rebuilt on it instead of `RecordedGraph`. Done when: every test that uses `GraphProbe` passes with the probe holding no `RecordedGraph`. | verified |
| 2 | Tests, examples and the package test record on their own graph. Done when: no file outside `modules/engine/engine/` calls `Engine::execute()` or `discard_recorded()`, and the suites pass. Waits on phase 1. | verified |
| 3 | `IO` without an engine: host actions on a tensor whose writer has run. Done when: `IO`'s header names no `Engine`, its tests pass with the caller running the graph, RW-4 closes. | verified |
| 4 | The benchmark harness times a caller's graph. Done when: the harness names no `Engine::execute()` and its benchmarks run. Waits on phase 1. | verified |
| 5 | `Engine` without `RecordedGraph`, `TaskRecorder`, `execute()`, `discard_recorded()`, `recorder()`; the family constructors over `Engine&` removed. Done when: `engine.hpp` declares none of them, every suite passes, and the seam checker forbids them coming back. Waits on phases 2, 3 and 4 and on `sushiai` LAYERED_EXECUTION phase 1. | verified |
| 6 | `bind_writes`, `write_as_element`, `write_as<U>`. Done when: a test declares a read and a write on one task and the runtime orders a later reader after it. | verified |
| 7 | `IndexOps::for_each` with a fixed count and with a late count; `OperationOptions` with the determinism class. Done when: a scatter kernel over a coloured batch equals its `ForceReference` run bit for bit, and a late-count call runs the count a previous node wrote. Waits on phase 6. | verified |
| 8 | `SignalOps::convolve_1d`, in a family of its own (`modules/operations/signal/`, `modules/kernels/signal_kernels/`): the owner ruled on 2026-10-24 that `SpatialOps` stays the operations over an NHWC grid. Done when: each of the three float types equals the serial reference within the test's stated tolerance. | verified |
| 9 | `BlendOps::blend_transforms`, in a family of its own (`modules/operations/blend/`, `modules/kernels/blend_kernels/`), as the owner ruled on 2026-10-24 for the same reason as phase 8. Done when: each of the three float types equals the serial reference within the test's stated tolerance. | verified |
| 10 | A node recorded inside a runtime scope carries its class and key. Done when: the test reads the scope's class and key from a SushiBLAS node. Waits on `sushiruntime` LAYERED_EXECUTION phase 2. | verified |
| 11 | `ordered_sum()`. Done when: it equals a serial sum bit for bit for each of the seven types, and refuses a weighted integer sum. | verified |
| 12 | The `cluster` module and `SB_ENABLE_DISTRIBUTED`. Done when: a pack of every type round-trips through a worker on `InProcessFabric` with its fingerprint checked. Waits on phase 11. | verified |
| 13 | The runtime pin moves to the tag that carries `sushiruntime` LAYERED_EXECUTION phases 1 to 10. Done when: the build resolves that tag; KI-26 closes with RW-89. Waits on `sushiruntime` LAYERED_EXECUTION phase 10. | verified |
| 14 | A `Storage` that borrows a `SushiRuntime::Buffer<std::byte>` another owner keeps alive, so SushiEngine's BLAS adapter hands operations tensors over its own buffers with no allocation or copy; a task watches the owner. Ruled by the owner on 2026-10-24 for `sushiengine` E5. Done when: a tensor over a borrowed storage records and runs, and a run after the owner lets go is refused as `DanglingResource`. | verified |
| 15 | A `UInt32` data type, which the late count of `IndexOps::for_each` takes as it is: SushiEngine's late count is a `uint32` buffer. Ruled by the owner on 2026-10-24 for `sushiengine` E5. Done when: a late-count `for_each` runs over a `UInt32` count, and every operation either takes the type or refuses it in words. | verified |
| 16 | `TensorPack` hands out a `Tensor` view of one entry and a 1-D view of one segment, over its own buffer, so SushiAI's exchange sums result packs with `ordered_sum()` in place instead of copying them out first. Ruled by the orchestrator on 2026-10-24 for `sushiai` LAYERED_EXECUTION phase 4. Done when: each entry view reads the bytes the gather wrote, each segment view of the eight types has the segment's size and offset, and an `ordered_sum()` over the same segment of three packs into a fourth gives the sum. | verified |
| 17 | `SignalOps::convolve_1d` and `BlendOps::blend_transforms` take the node's name and determinism, through `OperationOptions`, which moves to the engine module with one shared check; the blend's indices may be `UInt32`. Ruled by the orchestrator on 2026-10-24 for `sushiengine` E5: the engine's adapter keeps every verb's name and determinism on its node. Done when: both nodes carry the name and class a caller gives, a call without options keeps the operation's name and `Unstated`, and the three index types give equal bits. | verified |
| 18 | Each graph primitive (`reduce`, `segmented_reduce`, `prefix_scan`, `counting_sort`) takes a trailing window that places each buffer operand at an element offset, declared as that interval of the whole buffer. Ruled by the orchestrator on 2026-10-24 for `sushiengine` E5: SushiRuntime keys an access on its buffer's base, so a borrowed sub-range is never ordered against its parent, and the engine's two lanes must take the same windows. Done when: a window past 0 equals a compact buffer bit for bit, a node over a disjoint window is not ordered after it and an overlapping one is, and a window past its buffer is refused. | verified |
| 19 | `bind_updates` declares an operand a task reads and writes as both, so a worker receives its contents. Ruled by the orchestrator on 2026-10-24 after the SushiEngine review: SushiRuntime pulls only a node's inputs to a worker. Done when: an update is ordered after an earlier writer and before a later reader, its functor sees the previous contents, and an overlap with another operand is refused. | verified |
| 20 | The four graph primitives take a name and a determinism class and name each node they record `<name>` (one node) or `<name>.<stage>`. Ruled by the orchestrator on 2026-10-24 after the SushiEngine review: unnamed primitive nodes reported as SushiRuntime's `unnamed_task`, so the engine's two lanes labelled them differently. Done when: a named call's plan carries the names and the class, and an unnamed call's is unchanged. | verified |
| 21 | Operands by handle and planning at the part (WORK_SHARING.md). Done when: profile_of takes a queue, scratch is leased in the task body, and no operation records a raw address. | built |
| 22 | The split of each brick. Done when: each brick has one split_of beside its launch and an operation of every family states a split through it. | built |
| 23 | One registered kernel per brick. Done when: a part of an operation of every family runs through the registry over a sub-range and equals the whole run. | built |
| 24 | Sums that do not depend on the split. Done when: a dot and a sum give the same bits whole, in two parts and in three. | verified |
| 25 | Engine::set_work_sharing and TaskRecorder::placed. Done when: a test turns sharing on through the engine and a placed scope stamps its class on the nodes recorded inside it. | verified |
| 26 | Audit record_pair callers and add TaskDescription::orders_after_dependencies, true by default and forwarded by GraphTaskSink::add_pair, for submit-time successor release. Done when: multi-op dependent BLAS graphs on TaskScheduler release successors at submit time and match ForceReference outputs. | verified |
| 27 | Zones around the scratch shelf's return and reclaim, and scratch reuse in queue order: a block whose work went to the same in-order queue serves the next lease with no event query (CALL_COST.md). Done when: on the RTX 3080 Ti, dot FLOAT32 65536 takes at most 3 µs more submit time than copy, and every scratch and engine test passes. | building |
| 28 | Direct `SubmitForm::Fixed` single-kernel recording path in `GraphTaskSink::add_pair` / `TaskRecorder::record_pair` (paired with `sushiruntime` `GRAPH_REPLAY` phase 12, decided 2026-12-17), lowering fixed-count single-kernel `IndexOps::for_each` and single-kernel BLAS ops onto `Recorder`'s `SubmitForm::Fixed` command-group path instead of `Recorder::task` (`ExecutionMode::Host`). Done when: static graphs with independent fixed-count `for_each` nodes stay on Layer 1/2 (`Chain`/`Replay`), allocate zero `host_dependencies` vectors per dispatch, and match `ForceReference` bit for bit. `IndexOps::for_each` and the one-kernel elementwise, logic, nonlinear and broadcast operations record this way, and the operations that record a pair promise fixed work where a command graph can hold their launches. | verified |
| 29 | An operation over tensors shared with a cluster runs parts on a worker (WORK_SHARING.md, "A part on a worker"). Done when: a GEMM and a dot product each run one part on this machine and one on a worker on `InProcessFabric` and stay exact. | verified |

Phase 5 waits on SushiAI's LAYERED_EXECUTION phase 1, which moves SushiAI's two execution helpers and four tests off the
engine's graph. Phases 6 to 9 have disjoint files and could share a wave; the owner chooses inline or
waves.

### Work

<!-- work:begin -->
- [2026_10_24_LAYERED_EXECUTION](../../agent/2026_10_24_LAYERED_EXECUTION/PLAN.md): 14, 15, 16, 17, 18, 19, 20, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13
- [2026_12_15_KERNEL_GAPS](../../agent/2026_12_15_KERNEL_GAPS/PLAN.md): 27
<!-- work:end -->

## Open questions

- The recorded bodies of one device ask for at most 1 GiB of scratch
  (`Detail::K_SCRATCH_RECORDED_BYTES`). A plan whose bodies lease more runs as a chain. At 256 MiB,
  the shelf's idle ceiling, the training step of YOLOv8n at 640 by 640 fell back to a chain with
  batch 8 and with batch 16. Each body keeps a block of its own although the bodies of one layout
  run in turn; sharing one block between them is open.
