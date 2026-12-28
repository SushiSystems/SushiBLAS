# 5. `Engine`, the recorder and the views

`Engine` (`engine/engine.hpp`) is what a program holds once per process. It is built on a
`SushiRuntime::Runtime` with the layout of the tensors it creates, and owns, in this order, the
`ScratchPool`, the execution mode, the `TensorFactory` and the `RNGStream`. It holds no graph and
runs nothing. Its interface is short:

- `create_tensor(dims, dtype, residency, device_index)`, from a brace list or a span.
- `set_mode` and `mode`, the execution mode a recorder built from the engine starts with, and
  `layout`.
- `set_work_sharing` and `work_sharing`, whether the runtime shares an operation that states a
  split among devices.
- `tensor_factory()`, `rng()`, `scratch_pool()`, `node_buffers()`, the source of the buffers
  recorded nodes own, and `part_kernels()`, the table the parts of split tasks run through, which
  is null on a host engine. The engine keeps no runtime; the program that built it holds one.

The program owns the graph. It takes one from `runtime.graph()`, builds a `TaskRecorder` over the
graph's recorder with the engine's scratch pool and mode, and builds the operation families over
that recorder. `graph.run()` runs what was recorded; [the first program](../getting_started/FIRST_PROGRAM.md)
shows the four lines. The engine is not copyable or movable, and the `Runtime` object must outlive it.

`Engine(Engine::Host{}, layout)` builds a host engine that needs no `Runtime`: the tensor factory makes
host storages, the scratch pool takes its blocks from a `HostScratchSource`, and a `HostModeAdmission`
admits `ForceReference` only. `set_mode` asks the engine's `ModeAdmission` on both kinds of engine, so
another mode throws `UnsupportedExecution` here. A test of an operation
records on it through a `TaskRecorder` over a `HostTaskSink` the test fixture owns, and runs the
bodies on the host. No operation body takes a queue, so every operation runs on it.

## `TaskRecorder`, `OperandSet` and `TaskHandle`

`TaskRecorder` (`engine/task_recorder.hpp`) records tasks through a `TaskSink` (`engine/task_sink.hpp`)
under one mode. The sink is a port with two adapters. `GraphTaskSink` adds each task to one
`SushiRuntime::Recorder` and is the only caller of its `task` and `raw_kernel` in SushiBLAS; the
recorder builds it itself from the constructor every caller uses. `HostTaskSink` keeps the bodies in
record order and runs them on the host when told to, under `ForceReference` only; a recorder on a
host sink refuses any other mode with `UnsupportedExecution`. It has three recording calls,
`record_pair`, `record_kernel` and `record_late_pair`.

`record_pair(description, operands, family, body)` checks host reachability and adds one task
whose reads and writes are the operand set's regions, and whose name, operation and parameters
are those of the `TaskDescription`, handed to the runtime as `SushiRuntime::NodeOptions`. A
recording the runtime refuses throws `std::runtime_error` with the runtime's message. The body
is a copyable callable `(const KernelPairDispatcher&, const std::vector<sycl::event>&)` that must
order its work behind the events it is given. A third parameter, a
`const SushiRuntime::BoundOperands&`, is optional and gives it the address each operand has in this
run. It returns a `sycl::event`, or a `Device::SubmittedEvents` when it submits several kernels. It
reaches the queue through the dispatcher: `KernelPairDispatcher` holds the mode and the queue the
task runs on, and
`dispatcher.run(deps, reference_fn, sycl_fn)` hands that queue to `sycl_fn`. A dispatcher on a host
sink holds no queue, and `queue()` throws `UnsupportedExecution`. On the SYCL side every command
group calls `h.depends_on(deps)`; `check_engine_seams.py` reports a command group without it, and a function
that is given `deps` and never uses them. Every
operation body reaches the queue through `sycl_fn` alone.

`record_kernel(description, operands, family, body)` is `record_pair` for a body whose SYCL half is
one kernel launched the same way at every run, which it names in a member `launch(KernelRun&)`. Outside
`ForceReference` it adds a command group instead of a task body, so the runtime's chain and replay
take the node. `IndexOps::for_each` with a fixed count and the one-kernel elementwise, logic, nonlinear
and broadcast operations record through it.

`record_late_pair(description, operands, family, count, capacity, host_body, kernel)` records a
task over `capacity` indices whose width is read from `count`, a contiguous `UINT32` or `INT32`
tensor in `Residency::Host` that an earlier node writes. Under `ForceReference` it records
`host_body` through `record_pair`. Under any other mode it adds `kernel` to the graph as a
dynamic kernel of the runtime, and throws `UnsupportedExecution` on a recorder built without a
late-count sink.

One mutex in the recorder serialises record calls, so several threads may record on one recorder
at once; the tasks reach the graph in the order the threads took the lock. A run of the graph and
`set_mode` are outside that lock and must not overlap a record call. `run_exclusive(work)` runs a
callable under the same mutex.

`OperandSet` (`engine/operand_set.hpp`) is how a task says what it touches, and it takes tensors,
never raw regions:

| Call | Declares |
| --- | --- |
| `reads(t)` | `t.region()` as a read |
| `writes(t)` | `t.region()` as a write |
| `updates(t)` | Both, for an operand changed in place |
| `scratch(buffer)` | A leased scratch block as a write |
| `merge(other)` | Every declaration of another set, such as an epilogue's |

`reads`, `writes` and `updates` also retain the tensor's storage and note a device-only residency.
`scratch` retains the block's storage, and `merge` carries over what the other set retained and
noted. A tensor without storage adds nothing. Taking the region from `Tensor::region()` in one
place is deliberate: a `SushiRuntime::BufferRegion` is keyed on the `GlobalHandle` of an allocation
and narrowed to a byte interval, so a region built by hand that names another handle or interval
makes two views of one arena look unrelated to the tracker, which emits no edge between them.

`TaskHandle` (`engine/task_handle.hpp`) is what every record call returns: the identity of the
recorder and the sequence number the recorder gave the task. A call that records nothing, such as an
elementwise operation on an empty tensor, returns the default handle, for which `is_valid()` is
false. The handle is a name for the task and gives no way to wait on it; `Graph::run()` is the only
way to run the graph.

## Views

A view is a small class of record calls bound to a `TaskRecorder` the caller owns:

```cpp
RuntimeScratchSource pool_source(TestEnvironment::runtime());
ScratchPool pool(pool_source);
SushiRuntime::Graph first_graph = TestEnvironment::runtime().graph();
LateCountHold late_counts(TestEnvironment::runtime());
TaskRecorder first_recorder(first_graph.recorder(), pool, late_counts);

// ...

ReductionOps(first_recorder).sum(*input_, *result_);
```

Source: `tests/operations/reductions/test_reductions/test_scratch_buffer.cpp`

The test builds two such recorders. `TestEnvironment::runtime()` returns the `SushiRuntime::Runtime&` of the test program. The
recorder's third constructor argument is the `LateCountHold`, which keeps the storages of a late
count, and the fourth is the `ExecutionMode`, `Auto` by default. The caller owns
the graph and runs it with the run verbs of `SushiRuntime::Graph`. `RandomOps` also takes the
`RNGStream` it draws from. `IO` (`io/io.hpp`) takes neither an engine nor a recorder: it reads and writes what a tensor's storage
holds when it is called, so the caller runs the graph that writes the tensor first.

| View | Header | Family |
| --- | --- | --- |
| `BLASOps` | `blas/blas.hpp` | Dense BLAS: `Level1`, `Level2` and `Level3` in one class |
| `SparseOps` | `sparse/sparse.hpp` | Sparse BLAS |
| `ElementwiseOps` | `elementwise/elementwise.hpp` | Arithmetic and elementary functions, and `convert` |
| `NonLinearOps` | `nonlinear/nonlinear.hpp` | Activations and their backward forms |
| `LogicOps` | `logic/logic.hpp` | Comparisons, logical operations, `where`, `all`, `any` |
| `ReductionOps` | `reductions/reductions.hpp` | Whole-tensor and axis reductions |
| `RandomOps` | `random/random.hpp` | Distributions, initialisers, `shuffle`, `set_seed` |
| `PositionedRandomOps` | `random/positioned_random.hpp` | Bernoulli mask whose seed and offset come from a position tensor read when the plan runs |
| `BroadcastOps` | `broadcast/broadcast.hpp` | A matrix combined with up to four vectors along its leading or trailing axes |
| `RowIndexOps` | `gather/gather.hpp` | Row gather and scatter by an INT32 or INT64 index: `take_rows`, `add_rows`, `take_along`, `put_along`; and `select_rows`, the positions of the nonzero elements of a mask |
| `IndexOps` | `index/index_ops.hpp` | One task that calls a functor once per index below a fixed or late count |
| `SignalOps` | `signal/signal.hpp` | Operations that act on each row of a signal on its own |
| `BlendOps` | `blend/blend.hpp` | Moves each point by a weighted blend of indexed transforms |
| `SpatialOps` | `spatial/spatial.hpp` | Windowed and strided movement over NHWC tensors |
| `IO` | `io/io.hpp` | Host transfer, `.sushi`, `.npy` and raw files, printing |

A view holds a reference to its recorder, `RandomOps` one more to its stream, and no other
state. It can be copied and cannot be re-bound.

## The random stream

`RNGStream` (`engine/rng_stream.hpp`) is a seed and an offset counter under one mutex.
`reserve(count)` returns the seed with the current offset and advances the counter, so two
random tasks never share a Philox counter range, even when recorded from two threads. The stream
and the recorder lock one after the other, so two random tasks recorded from two threads may
reach the graph in the other order than their offsets.
`reseed(seed)` sets the seed and rewinds the offset, so one seed followed by one sequence of calls
draws the same numbers. `RandomOps::set_seed` calls it. The reservation is made at record time and
captured by the task.
