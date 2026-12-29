# Engine headers

`modules/engine/engine/include/SushiBLAS/engine` declares `Engine`, the recorder and the machinery the operation views record through.
Each operation family is a module of its own under `modules/operations/`, with its README. The device policy and the launch shapes are in
[the launch module](../../foundation/launch/README.md), the reduction shapes in
[the reduction module](../../foundation/reduction/README.md), the serial host loops in
[the reference module](../../foundation/reference/README.md) and the window geometry in
[the geometry module](../../foundation/geometry/README.md).

| File | Declares |
| --- | --- |
| `task_recorder.hpp` | `TaskRecorder`, the one caller of the sinks that add nodes to a `SushiRuntime::Recorder` in SushiBLAS |
| `profile_hooks.hpp` | `in_recording`, `in_scratch_zone` with its `ScratchZone`, `count_scratch_lease` and `install_profile_hooks`, the zones and counters of the recorder and the scratch shelf, declared with no profiler header |
| `late_count_hold.hpp` | `LateCountHold`, which keeps the storages of late-count tasks for as long as the owner of their recording keeps it |
| `task_handle.hpp` | `TaskHandle`, the value a record call returns for the task it recorded |
| `task_cost.hpp` | `task_access`, `task_cost` and `node_cost_of`, the access and the cost of one recorded node as value functions of the operation, the shape and the operand set; `node_cost_of` also names the kind of work from the shape |
| `task_description.hpp` | `TaskDescription`, what an operation states about the task it records |
| `part_kernel.hpp` | `PartKernel`, the function one part of a split task runs; `StatedSplit`, a split with its kernel; `part_operation`, the operation a part runs under |
| `part_kernel_table.hpp` | `PartKernelTable`, the `SushiRuntime::PartKernels` the runtime runs the parts of SushiBLAS's split tasks through |
| `part_parameters.hpp` | `PartParameterWriter` and `PartParameterReader`, the packing of a part's state into the words of a split's parameters, as many as the runtime's `K_MAX_SPLIT_PARAMETERS` |
| `operand_part.hpp` | `OperandPart`, `operand_part_parameters`, `read_operand_part`, `OperandPartKernel` and `make_operand_split`: the part of a split over N bound operands, written once for every body that runs one |
| `part_binding.hpp` | `put_element_binding` and `take_element_binding`, the slot and element offset of an operand in a split's parameters |
| `operand_set.hpp` | `OperandSet`, the tensors one task reads and writes, and the storage it retains |
| `operation_options.hpp` | `OperationOptions`, the name and the determinism class a caller states for one node, and the check the three families that take it apply: `IndexOps`, `SignalOps`, `BlendOps` |
| `execution_mode.hpp` | `ExecutionMode`, which names the kernel a recorded task runs |
| `kernel_pair_dispatcher.hpp` | `KernelPairDispatcher`, which routes one kernel of a reference and SYCL pair and holds the queue the SYCL half runs on |
| `task_sink.hpp` | `TaskSink`, the port `TaskRecorder` records its tasks through; it names no SYCL type |
| `pair_run.hpp` | `PairRun`, one run of a recorded body: its dispatcher, its dependencies, the operand pointers it bound and the event that ends its work |
| `kernel_sink.hpp`, `kernel_run.hpp` | `KernelSink`, the port a `TaskRecorder` adds a one-kernel task through, and `KernelRun`, one build of its command group: the handler, the device profile and the operands bound there |
| `operand_binding.hpp` | `OperandBinding` and `operand_address()`, how a recorded body finds the address of an operand its task bound by handle in the runtime's `BoundOperands` |
| `late_count_sink.hpp` | `LateCountSink`, the port a `TaskRecorder` adds a late-count kernel through |
| `late_count_keeper.hpp` | `LateCount` and `LateCountKeeper`, the port a `TaskRecorder` borrows a late count through and keeps its owner in |
| `host_late_count_keeper.hpp` | `HostLateCountKeeper`, the adapter that makes no runtime and counts the owners it keeps |
| `host_graph_sink.hpp` | `HostGraphSink`, the adapter of `TaskSink` and `LateCountSink` that admits every mode and keeps what each late-count node stated |
| `graph_task_sink.hpp` | `GraphTaskSink`, the adapter of the three sink ports that adds each task to a `SushiRuntime::Recorder` |
| `host_task_sink.hpp` | `HostTaskSink`, the adapter that keeps bodies in record order and runs them on the host under `ForceReference` |
| `mode_admission.hpp` | `ModeAdmission`, the port `Engine::set_mode` asks which modes the engine admits |
| `host_mode_admission.hpp` | `HostModeAdmission`, the adapter of a host engine: `ForceReference` only |
| `runtime_mode_admission.hpp` | `RuntimeModeAdmission`, the adapter of an engine on a runtime: every mode |
| `task.hpp` | `execute_typed_task`, the recorder of one dtype-dispatched task that runs a kernel pair |
| `dispatch.hpp` | What every dispatch family shares: the element domain and the dtype switch |
| `operand_check.hpp` | The record-time checks an operation runs on its tensor operands |
| `tensor_profile.hpp` | `Dispatch::profile_of(queue)`, the `Profile` a task body plans for, and `Dispatch::home_profile_of(tensor)`, the `Profile` of the device a tensor lives on, which only what is decided at record time reads: the capability checks and the fixed-work promise of GEMM, SYMM and HEMM |
| `profile_plans.hpp` | `ProfilePlans`, the plans of one recorded task kept per device `Profile` |
| `scratch_lender.hpp` | `ScratchLender`, which a task body leases scratch through on the device of its queue |
| `scratch_lending.hpp` | `ScratchLending`, the port a `ScratchLender` leases through |
| `shelf_scratch_lending.hpp` | `ShelfScratchLending`, the adapter that leases from a pool's shelf |
| `scratch_event_state.hpp` | `ScratchWorkState`, `scratch_work_state` and `wait_for_scratch_work`, how the shelf reads and waits on the work on a block through a watcher |
| `scratch_work_watcher.hpp` | `ScratchWorkWatcher`, the port that reads and waits on the events of a block's work |
| `sycl_work_watcher.hpp` | `SyclWorkWatcher`, the watcher that asks SYCL |
| `scratch_pending_returns.hpp` | `ScratchPendingReturns`, the returned blocks that wait for their work, their recovery and the drain at close |
| `scratch_lease_counters.hpp` | `ScratchLeaseCounters`, the counts of how the shelf answered its leases |
| `placement_label.hpp` | `PlacementLabel` and `NodePlacement`, the class and key a placed scope stamps on a node |
| `node_stamp.hpp` | `NodeStamp`, the origin and placement a recorder hands its sink with each task |
| `work_sharing.hpp` | `WorkSharing`, `Off`, `Time` or `Energy` |
| `work_sharing_switch.hpp` | `WorkSharingSwitch`, the port `Engine::set_work_sharing` applies a sharing through |
| `host_work_sharing_switch.hpp` | `HostWorkSharingSwitch`, the switch of a host engine, which keeps what it is given |
| `scratch.hpp` | `ScratchBuffer` (also named `ScratchLease`), the lease on one pooled device scratch block; its `region()` is named by the handle of the block's storage, its `fold_counter()` is the block's reduction counter cell |
| `scratch_pool.hpp` | `ScratchPool`, the owner of the scratch blocks an `Engine` lends |
| `scratch_shelf.hpp` | The shelf of idle scratch blocks |
| `scratch_block.hpp` | The allocation a shelf lends |
| `scratch_block_return.hpp` | `ScratchBlockReturn`, the port a lent block notes work and returns through; `ScratchShelf` implements it, so `scratch_block.hpp` never names the shelf |
| `scratch_large_idle.hpp` | The idle blocks above the size classes, under a ceiling of bytes |
| `recorded_scratch.hpp` | `Detail::RecordedScratch`, the blocks a task's body leased while a command graph recorded it |
| `scratch_recorded_hold.hpp` | `ScratchRecordedHold`, the bytes one device's recordings keep, under `K_SCRATCH_RECORDED_BYTES` |
| `scratch_block_source.hpp` | `ScratchBlockSource`, the port a `ScratchPool` takes its blocks from |
| `node_buffer_source.hpp` | `NodeBufferSource`, the port a recorder takes the buffers its nodes own from, which no pool keeps |
| `runtime_node_buffer_source.hpp` | `RuntimeNodeBufferSource`, the adapter that allocates shared memory from a runtime |
| `host_node_buffer_source.hpp` | `HostNodeBufferSource`, the adapter that allocates host memory |
| `runtime_scratch_source.hpp` | `RuntimeScratchSource`, the adapter that allocates device memory from a runtime |
| `host_scratch_source.hpp` | `HostScratchSource`, the adapter that serves host memory and counts what it served and what was released |
| `engine.hpp` | `Engine`, which owns what a process shares between graphs; a runtime constructor and a host constructor |
| `rng_stream.hpp` | `RNGStream`, the seed and counter offset random operations draw from |

## How an operation is recorded

Every view holds a `TaskRecorder&` and nothing else of the engine; `RandomOps` also holds the
`RNGStream&`. A view is built from the recorder. An operation checks
its operands, declares them in an `OperandSet`, and hands the set, a `TaskDescription` and a task
body to the recorder, directly or through a seam (`execute_typed_task`, `execute_blas_task`, an
executor of `Dispatch`). It returns the `TaskHandle` of the recorded task. Nothing runs until
the caller runs the graph the recorder records on. An operation that has nothing to do, such as one over a tensor without
elements, records no task and returns a default `TaskHandle`, for which `is_valid()` is false.

Each section below holds the reasoning behind one header, under the name of the file and of the
symbol it belongs to. The header states the rule in one line and cites this page.

## `dispatch.hpp`

The shared vocabulary of SushiBLAS's generic op-dispatch seam.

`SushiBLAS::Dispatch` is the low-level, functor-templated layer every op in this library is built
on: one `execute_*` helper per op family that records a task on a recorder's graph, switches on the
tensor's runtime dtype, and inlines a caller-supplied functor into a single SYCL kernel. The five
family headers are:

`<SushiBLAS/elementwise/dispatch.hpp>` `<SushiBLAS/nonlinear/dispatch.hpp>`
`<SushiBLAS/reductions/dispatch.hpp>` `<SushiBLAS/random/dispatch.hpp>`
`<SushiBLAS/logic/dispatch.hpp>`

These headers are installed and public, because a layer above (an autodiff/NN framework) fuses
through them: several math ops composed into one functor and handed to `execute_binary` are one
kernel launch, and the functor is a plain C++ lambda with no line of SYCL.

This header carries only what all five families share; include the family header for the executors
themselves.

### `Domain`

Not a runtime filter: it selects, at compile time, which `case` arms of the dtype switch actually
instantiate the caller's functor. That distinction matters because the functor is a generic lambda
whose body is only well-formed for some element types: `sycl::max(x, y)` and `sycl::floor(x)`, for
instance, reject `std::complex`, and a generic lambda gives no SFINAE-visible signal of that
(return-type deduction instantiates the body, which is not the immediate context). So the caller
states the domain, the dispatch instantiates only the arms inside it, and every arm outside it
throws naming the op and the dtype.

It is a bit set over element-type families: a new family costs one bit, the query stays
`domain_admits`, and `Real` and `RealAndComplex` name two of the combinations.

Warning: `Real` is the default deliberately: a functor written for real scalars always compiles
under it. Widen it only when the functor is well-formed for the family being added: see the `safe_*`
helpers in `<SushiBLAS/arithmetic/safe_math.hpp>` for the complex case, and note that an integer
functor must not use `sycl::` floating-point builtins.

### `domain_admits`

The one query every dispatch arm asks, always in an `if constexpr`, so an arm outside the domain is
never instantiated, only compiled as a throw.

### `domain_of`

Returns `Domain::None` for `UINT32`, which no family admits, so a dtype check refuses it by name
and a new storage type never lands in `Real` by elimination.

The runtime companion to `domain_admits`, for the few places that must reject a whole family before
the switch rather than inside it, a shape or dtype-agreement check that runs at record time, where
the compile-time domain is known but the arm has not been chosen yet.

### `require_domain`

Throws `std::invalid_argument` through `Detail::throw_dtype_error`. `with_element_type` would
reject it too, but not until the task runs, which is a worse place to find
out: by then the graph is recorded, the caller is inside the run of the graph, and the failure is
attributed to a submission rather than to the line that queued it. This is the same question asked
at record time, where a caller can still act on the answer.

### `ElementTag`

An empty tag that hands a type to a C++17 generic lambda, which takes the tag as an argument and
reads the type back off it:

```cpp
[&](auto tag) { using T = typename decltype(tag)::type; ... }
```

### `with_element_type`

Runs `arm` instantiated for the C++ type `dtype` denotes, or throws.

The dtype switch, once. A switch written per executor is eight `case` arms, four of them
differing only in a type name, two of them wrapped in an `if constexpr` domain guard, and one
`default` carrying the failure message. Eight copies of that is
eight places to forget an arm when a `DataType` is added, and eight slightly different wordings when
one is rejected. This is the whole thing in one function: the caller supplies a generic callable and
says nothing about dtypes at all.

An arm outside `Dom` is never instantiated: the `if constexpr` sees to that, which is what lets a
functor that is only well-formed for real scalars be dispatched on a tensor whose dtype *could* have
been complex.

**Two ways to write the arm, both supported.** The tag form is what this library writes and what a
C++17 caller can spell; the explicit-template-argument form is what a C++20 caller's templated
lambda offers, and it kept working when the library moved to C++17 rather than being taken away from
consumers already using it. `Detail::invoke_arm` picks whichever the arm provides.

```cpp
// C++17 and later - a generic lambda over an ElementTag:
Dispatch::with_element_type<Dom>(dtype, "Elementwise operation", name,
    [&](auto tag)
    {
        using T = typename decltype(tag)::type;
        Launch::map(h, q, n, ok, op, (T*)out, (const T*)in);
    });

// C++20 - a templated lambda, still accepted:
Dispatch::with_element_type<Dom>(dtype, "Elementwise operation", name,
    [&]<typename T>() { Launch::map(h, q, n, ok, op, (T*)out, (const T*)in); });
```

- `family`: What kind of operation this is, for the failure message ("Elementwise operation", "Logic
  operation", ...).
- `name`: The op's own name, for the failure message.
- `arm`: Callable either as `arm(ElementTag<T>{})` or as `arm.template operator()<T>()`, for every
  element type in `Dom`.

Throws `std::runtime_error` naming `family`, `name` and `dtype` when the dtype falls outside `Dom`,
or is not an element type at all. An executor calls `require_domain` first, at record time, so a
caller sees `std::invalid_argument` there and this throw is not reached.

### The helpers of `with_element_type`

- `Detail::arm_takes_tag` is asked only for a `T` the domain admits: detecting the call
  instantiates the arm's body, and a body that rejects `T` is a hard error there.
- `Detail::invoke_arm` states as a `static_assert` that the arm takes the type, so a wrong arm
  fails with a sentence instead of a page of overload resolution.
- `Detail::run_arm_if_admitted` holds the `if constexpr` out of the `switch`; written inside it,
  this project's clang loses the switch and reports every later `case` as outside one.
- A dtype outside `Dom`, or a value outside the enumeration, throws by name: a silent no-op there
  once left seven operations doing nothing.
- `set_task_params` throws `std::invalid_argument` at record time for an index past
  `K_MAX_PARAMETERS`, which `TaskDescription::set_parameter` ignores under `NDEBUG`.

## `operand_check.hpp`

The record-time checks an operation runs on its tensor operands before it records a task. Each
function checks one rule and throws with a message that names the operation, so the failure
points at the call that queued the operation instead of at a kernel that read past a view. They
live in `SushiBLAS::Dispatch` beside the dtype checks of `dispatch.hpp`.

| Function | Rule | Throws |
| --- | --- | --- |
| `require_storage` | A tensor with `num_elements > 0` has storage with a host address, so not a planned one. | `std::invalid_argument` |
| `require_bindable_storage` | A tensor with `num_elements > 0` has storage, planned or not; the check of an operation that records its operands by handle. | `std::invalid_argument` |
| `require_dtype` | The tensor holds the expected dtype. | `std::invalid_argument` |
| `require_same_shape` | Two tensors have the same rank and the same size in every dimension. | `std::invalid_argument` |
| `require_same_layout` | Two tensors of rank 2 or more have the same layout. | `std::invalid_argument` |
| `require_same_element_count` | Two tensors hold the same number of elements. | `std::invalid_argument` |
| `require_min_elements` | The tensor holds at least the stated number of elements. | `std::invalid_argument` |
| `require_contiguous` | The strides are the dense strides `Tensor::layout_strides` gives for the shape under the tensor's layout. | `std::invalid_argument` |
| `require_rank` | The tensor has the stated rank. | `std::invalid_argument` |
| `require_scalar` | The tensor holds exactly one element. | `std::invalid_argument` |
| `require_extent` | A named extent has the expected value. | `std::invalid_argument` |
| `require_operand` | A rule the caller states and has already evaluated holds. | `std::invalid_argument` |
| `require_device_dtype` | The tensor's device can compute in its dtype: fp64 for FLOAT64 and COMPLEX64, fp16 for HALF. | `UnsupportedExecution` |

### `require_contiguous`

An operation whose kernel indexes its operand as a flat array cannot honour a stride, and must
reject a view it would read wrongly. The check accepts a storage offset, because the kernel starts
at `data()`, and skips the stride of a size-1 dimension, because that stride is never multiplied
by a non-zero index. It rejects a zero or negative stride in any other dimension, a transposed
view, and a slice that narrows an inner dimension. A slice along the outermost dimension keeps
dense strides and passes. An empty tensor passes, since no element is read.

### `Detail::throw_operand_error`, `throw_execution_error`, `throw_dtype_error`

Each logs its message at error level and throws it, so every check reports in the same shape.
`throw_operand_error` throws `std::invalid_argument` as `<op>: operand '<name>' <rule>`.
`throw_execution_error` throws `UnsupportedExecution` as `<op>: <refusal>`; it takes no operand
name, because the recorder's refusal has none to give: an `OperandSet` knows that one of its
tensors is device-only, not which. `throw_dtype_error` throws `std::invalid_argument` naming the
family, the operation and the dtype it does not serve. `core/README.md` says how
`UnsupportedExecution` relates to `std::invalid_argument`.

## `execution_mode.hpp`

`ExecutionMode` has three enumerators. `Auto` lets the library choose, and it chooses the SYCL
kernel. `ForceSYCL` runs the SYCL kernel. `ForceReference` runs the reference path on the host:
a reference kernel where the operation has one, and a serial loop over the operation's own
functor in the elementwise, non-linear, logic, random and reduction families. The mode is a
property of the recorder, read once per record call and fixed in the task; changing it later does
not change a task already recorded.

## `task_recorder.hpp`

`TaskRecorder` records through a `TaskSink`. The constructor every caller uses is bound to the recorder of one
`SushiRuntime::Graph`, one `ScratchPool` and one `LateCountHold`, and holds the execution mode, in that constructor
order; it builds a `GraphTaskSink` over the graph recorder and owns it. A caller builds one over a graph it owns; the
recorder may be a local of one record call, since it owns nothing a run needs. The other constructor takes a
`TaskSink&`, an optional `ScratchPool*`, an optional `LateCountKeeper*`, a mode that defaults to `ForceReference`, an
optional `LateCountSink*`, an optional `NodeBufferSource*` and an optional `KernelSink*`. The graph constructor takes it
after its part kernel table. It throws `UnsupportedExecution` for a mode the sink does not admit, and so does
`set_mode`. `scratch_pool()` throws `UnsupportedExecution` on a recorder built without a pool, and `node_buffers()` on
one built without a `NodeBufferSource`; `can_state_fold_split()` is false for it, so it states no shared fold.
`states_splits()` asks the sink whether a split a task states reaches the runtime: `TaskSink` declares it pure,
`HostTaskSink` and `HostGraphSink` answer false, and `GraphTaskSink` answers true when it holds a part kernel table. A
task recorded under `ForceReference` states none; the operation applies that condition where it builds the description.

`GraphTaskSink` is the only caller of `SushiRuntime::Recorder::task` and `raw_kernel` in
SushiBLAS, and `TaskRecorder` is the only caller of the sink.

Record calls from several threads on one `TaskRecorder` are serialised by one `std::mutex` in it. The lock covers
reading the recorder's node count, the call of `Recorder::task` and the draw of the sequence number, so each thread gets
the handle of its own task and the runtime's recorder sees one caller at a time. The order of two tasks recorded from
two threads is the order in which the threads took the lock. `run_exclusive(work)` runs a callable under the same lock;
a caller that empties its graph does it through it. Three things are outside the lock:

- A run. The graph must not run while a thread records on its recorder, and a task body must
  not record on the recorder of the graph that runs it.
- `set_mode`. No thread may be recording while the mode changes.
- A second `TaskRecorder` bound to the same `SushiRuntime::Recorder`. Each has its own mutex.

### `TaskSink`, `GraphTaskSink` and `HostTaskSink`

`TaskSink` is the port: `admits(mode)` and `add_pair(description, operands, mode, stamp, body)`, where the body is a
`std::function<void(PairRun&)>`. `PairRun` (`pair_run.hpp`) carries the dispatcher and the dependencies in, and
`finish(event)` carries the event that ends the work out, so `task_sink.hpp` names no SYCL type and a host consumer
includes it without SYCL. `TaskRecorder` calls the sink with its recording mutex held.

A task that bound operands (`OperandSet::bind`) is added by handle. `GraphTaskSink` records it with
`Recorder::task(access, handles, body)`, so the runtime may place it on any device, and the run carries the
`BoundOperands` view the runtime bound for the node on that device; SushiBLAS keeps no view of its own. `HostTaskSink`
keeps the base address of each bound allocation and hands those to the run as a view of raw bytes, and refuses a task
that binds an allocation with no host address, such as a planned tensor. `OperandSet::bind_owned(storage)` declares the
whole of a buffer the task owns as written, keeps it alive with the task and binds it by handle, such as the leaf slots
of a shared fold. A task that bound nothing is recorded as before and stays on its home device. The body finds an
operand with `operand_address<T>(run.operands(), binding)`, which throws `std::runtime_error` when the view refuses the
slot, the element type or the offset; `Detail::RecordedPairTask` and `TypedTaskBody` pass the pointers to a body that
takes them as a last argument and call any other body without them.

`KernelSink` (`kernel_sink.hpp`) is a second port, for a task that is one device kernel launched the same way at every
run. `GraphTaskSink::add_kernel` records it with `Recorder::raw_kernel(access, handles, body)`, a command group the
runtime's chain and replay take without the promise a task body has to make for them
(`TaskDescription::submits_fixed_work`). It hands the body a `KernelRun` with the profile of
`SushiRuntime::dispatch_device()`, so the launch is planned for the device the node runs on.

`LateCountSink` (`late_count_sink.hpp`) is a third port, for a late-count kernel: a graph node whose count a previous
node writes. `add_late_node(description, cost, origin, record)` adds the node `record` adds. Neither has a host form. A
`TaskRecorder` holds each beside its `TaskSink`, or none: without a `KernelSink` a kernel is recorded as a pair, and
`record_late_pair` outside `ForceReference` throws `UnsupportedExecution` without a `LateCountSink`.

`HostGraphSink` implements `TaskSink` and `LateCountSink` with no runtime: it admits every mode, keeps pairs in a `HostTaskSink`, and keeps the name, cost and origin of each late-count node as a `HostLateNode` without calling its record, so a late-count recording is read in a test that makes no runtime. It pairs with `HostLateCountKeeper`, the host adapter of `LateCountKeeper` (`late_count_keeper.hpp`), the port `TaskRecorder` borrows a late count through; `LateCountHold` is its runtime adapter.

`GraphTaskSink` implements the three ports. It admits every mode and hands each body a dispatcher that holds the device's
queue; `HostTaskSink` hands one that holds none. `add_pair` records a node with the cost of the table plus the bytes,
the region access of the operands, and a task that builds `KernelPairDispatcher(mode, q)` with the queue the runtime
gives the task and keeps one reference to each operand storage. A task that promises fixed work also keeps a
`Detail::RecordedScratch`, which its copies share, and hands it to the dispatcher when `q` records. The task runs the body inside the zone
`blas.task_body`, so a profile tells the body's host time from the runtime's submit. That task and the node insertion
(the `NodeOptions`, the node count before and after, and the refusal message) are defined in
`source/graph_task_sink.cpp`, not in the header.

`HostTaskSink` admits `ForceReference` only. It keeps the bodies, what each task stated (its name, operation,
determinism class, declared regions, cost and origin label, which `records()` returns as `HostTaskRecord`s) and the
operand storages in record order, in a type `source/host_task_sink.cpp` defines. A recording is made once and replayed
as often as its owner asks: `replay()` runs the bodies in that order, each with `KernelPairDispatcher(ForceReference)`
that holds no queue and with no dependencies, and keeps them; `discard()` drops them unrun; `run()` replays once and
then discards. The first body that throws stops the replay, which returns a `HostTaskFailure` with its index, name and
message; the bodies after it do not run, and every body stays kept. It is not thread-safe beyond the recorder's own
serialisation of `add_pair`; `replay()`, `run()` and `discard()` take no lock, so a caller does not record while it
replays.

Both adapters pass `TaskSinkContract` (`tests/engine/engine/test_task_sink.cpp`): record
order is run order, the reference half runs under `ForceReference`, a failing body stops the run
and is reported, and the dispatcher holds a queue exactly when the adapter has one.

### `Engine`

The two constructors are the engine's composition roots. Each wires a `TensorFactory`, an owned
`ScratchBlockSource` the `ScratchPool` lends from, an owned `NodeBufferSource`, an owned `ModeAdmission`, and the random stream.
`Engine(Runtime&, Layout)` wires a `RuntimeScratchSource` and a `RuntimeModeAdmission`, which admits
every mode, and starts in `Auto`. `Engine(Engine::Host{}, Layout)` needs no `SushiRuntime::Runtime`
and wires `TensorFactory(TensorFactory::Host{})`, a `HostScratchSource` and a `HostModeAdmission`,
which admits `ForceReference` only, and starts there. `set_mode` is one call for both: it asks the
`ModeAdmission`, and a refused mode throws `UnsupportedExecution` saying the engine does not admit it,
and leaves the mode. The engine owns no `TaskSink`, since the recorders of an engine on a runtime
record on a graph each. The engine keeps no runtime after its constructor wires its adapters, so it
has no accessor for it, and a host engine differs from the other only in the adapters it wired; a caller that needs the runtime holds it. `RNGStream` holds a seed and an offset under a mutex and reaches no runtime, so the host
engine uses it as it is.

A recorder on a host engine records through a `HostTaskSink` its owner builds:
`TaskRecorder(sink, &engine.scratch_pool(), nullptr, engine.mode(), nullptr, &engine.node_buffers())`. `HostRecordingFixture` in
`engine_fixture` owns that sink and recorder. A host engine accepts a body of the shape
`(const KernelPairDispatcher&, const std::vector<sycl::event>&)`: `pair.run(deps, reference_fn,
sycl_fn)` runs `reference_fn`, and `pair.queue()` throws. Every operation body has that shape, so
every operation records and runs on a host engine.

`EngineContract` (`tests/engine/engine/test_engine/test_engine_contract.cpp`) runs on both: `Small_` on
the host engine, `Medium_` on the engine on a runtime. It creates a tensor and reads its bytes back,
records a reference task and runs it, leases scratch and returns it, and checks the mode rule.

### `TaskRecorder::record_pair`

Takes a `TaskDescription`, an `OperandSet`, the family name for diagnostics, and a body callable as `(const
KernelPairDispatcher&, const std::vector<sycl::event>&) -> sycl::event`; the body reaches the queue only through the
`sycl_fn` half of `dispatcher.run(deps, reference_fn, sycl_fn)`, which gets the queue the dispatcher holds.
`record_pair` first calls `require_host_reachable`. It then wraps the body in a `Detail::RecordedPairTask` and hands it,
with the description, the operands, the mode and the current stamp (origin and placement), to `TaskSink::add_pair`, and
returns a `TaskHandle` of its own identity and the task's sequence number. If the graph adapter's recorder refuses the
recording, `record_pair` throws `std::runtime_error` whose message is `<name>: the runtime refused the recording: <the
runtime's message>`. The refusal stays in the runtime's recorder: the next run returns it and empties the graph, and
emptying the graph forgets it.

### `TaskRecorder::record_kernel`

Takes what `record_pair` takes, with a body that also has a const member `launch(KernelRun&)`, which launches the one
kernel of its SYCL half. Outside `ForceReference` it hands `launch` to the `KernelSink`; otherwise it is `record_pair`.

### `TaskRecorder::record_late_pair`

Records a task over `capacity` indices whose live width is a `UINT32` or an `INT32` a previous node writes. It takes
what `record_pair` takes, plus the count tensor, the capacity, a host body and a per-index kernel. Under
`ForceReference` it records the host body, wrapped in `Detail::HostOnlyBody`, through `record_pair`: the body runs after
the task's predecessors and reads the count itself. Under every other mode it records `Recorder::dynamic_kernel` with
`sized_from_device`, so the runtime reads the width in the kernel when the task runs, and the runtime fails the run for
a width above the capacity.

The count tensor is checked before the mode is looked at, so both modes refuse the same tensors: it must hold at least
one element, have storage, be contiguous, be `UINT32` or `INT32` and live in `Residency::Host`. The runtime takes the
width as a `Buffer<std::uint32_t>` in host USM, so the call borrows one with the runtime's `borrow` call over the whole
allocation of the count's storage and names the word at `storage_offset` (one word for each `UINT32` or `INT32`
element). `Storage` is not involved beyond its address, size, device and residency. `INT64` is refused, not narrowed:
narrowing would be a copy of the count or a silent loss of its high word, and the runtime reads one 32-bit word.
`UINT32` is the runtime's own word type; a negative `INT32` reads as a width above the capacity, so it fails the run.

A device-mode task cannot hold its operands' storage itself, because the runtime's kernel captures
must be device copyable. The `LateCountHold` (`late_count_hold.hpp`) the recorder was given holds it
instead. `borrow` makes the owner token, a `LivenessToken` whose deleter holds one reference to
every storage in `operands` and to the count, and borrows the count under it from the hold's
runtime; `keep` stores the token and the borrowed words once the task is recorded, since the
runtime releases a borrow when its buffer dies. The deleter drops those references
when the token dies, not when its last observer does, since a `LivenessObserver` keeps the deleter
itself alive. The runtime watches the token, so a
run after the hold lets go is refused as `DanglingResource` and never reads freed memory.

The hold belongs to whoever owns the recording's lifetime, never to the recorder, because a recorder
is often a local of one record call while the graph runs later and again. It takes the runtime in
its constructor, so the recorder's constructor needs none. It lets go of its tokens, and so of the
storages, on `release()` and in its destructor:

- A one-shot graph, run once and emptied: the owner releases the hold after the run or a discard.
  `RecordingGraph` owns one and releases it in `run()` and `discard()`, inside `run_exclusive`,
  right after it clears its graph.
- A replayed graph, compiled once and run every step: the owner keeps the hold as long as it keeps
  the graph's nodes, and releases it, or destroys it, after clearing the graph.

A hold shared by several graphs keeps every token until its owner releases it; it does not know
which graph a token came from.

### `TaskRecorder::require_host_reachable`

Under `ForceReference`, throws `UnsupportedExecution` when `OperandSet::has_device_only_operand()`
is true, that is, when a declared tensor's storage has `Residency::Device`. The host reference
path would otherwise dereference device-only USM. Under any other mode it returns at once. The
message is `<name>: <family> cannot run under ForceReference: an operand is device-only USM,
which the host reference kernel cannot dereference`. It is public for the caller that must refuse
before a side effect: `execute_random` calls it before it reserves a stream offset, and the
reduction executors before they lease scratch.

### `Detail::RecordedPairTask`

The callable handed to the sink. It holds the body, calls it with the dispatcher and the
dependencies of the `PairRun`, and finishes the run with `runtime_events` of the result. The sink
keeps one reference to each distinct storage the task declared (the graph adapter in its node task,
`HostTaskSink` in its kept list), so an operand's allocation stays
alive until the graph or the sink drops the task even if the caller's `Tensor` is destroyed first.

### Cost, origin and the events of a body

The node insertion of `GraphTaskSink` states the node's cost: `cost_of(operation, shape)` from [`cost`](../../foundation/cost/README.md), plus the bytes `OperandSet::touched_read_bytes()` and `touched_written_bytes()` give, as `NodeOptions::cost`: `operations` is the flops, `read_bytes` and `written_bytes` are those two sums, `dtype` is the ceiling class of the cost, and `kind` is `K_COMPUTE_BOUND` for a product, a convolution, a matrix-matrix task over a triangle or a factorisation, `K_MEMORY_BOUND` for a matrix-vector, elementwise, reduction, window or copy task and generic for a transform or a task with no shape. A task with no stated cost carries none. A task that states a split carries it as `NodeOptions::split` from `TaskDescription::split`; the host sink keeps it in `HostTaskRecord::split`, and `GraphProbe` reports it as `RecordedTask::splittable`. `record_late_pair` always states none, because its width is read on the device at run time (`DataDependent`).

`origin(label)` returns an `OriginScope`. Every node recorded on this recorder while the scope lives gets `NodeOptions::origin` equal to the label, and the spans of those nodes name it. Scopes nest, and a scope that ends restores the label that was open when it began. The recorder holds the label as a string under its recording mutex, so it must not be called from inside `run_exclusive`.

`record_pair` takes a body that returns a `sycl::event`, or a `Device::SubmittedEvents` when it submits several kernels. In the second case the recorder calls `SushiRuntime::note_dispatch_event` for each event and returns the last, so the runtime times the whole body.

`TaskRecorder::commit` runs the sink call and the draw of the sequence number through `Internal::in_recording`, which is the zone `blas.record` and takes the recording mutex with a recorded wait when it was contended. The function is defined in `engine_profile.cpp`, so `task_recorder.hpp` includes no profiler header; with the profiler off the zone and the wait compile out of that one file.

## Placed scopes

`TaskRecorder::placed(PlacementLabel, key)` returns a `PlacedScope`. Every task recorded while it
is open carries the label as `NodeOptions::placement_class` and the key as
`NodeOptions::placement_key`. An inner scope wins over an outer one, and closing it restores the
outer one. A sink receives the placement in the `NodeStamp` beside the origin.

## Work sharing

`Engine::set_work_sharing(WorkSharing)` applies a sharing through the engine's
`WorkSharingSwitch` and `Engine::work_sharing()` returns it; a new engine holds `Off`. An engine
built on a runtime passes it to `SushiRuntime::Runtime::set_work_sharing` through
`RuntimeWorkSharingSwitch`, private to `source/`. A caller that builds
its own runtime and never builds an `Engine` on it sets the sharing on the runtime itself.

### Split tasks and their part kernels

A shared launch brick states its split through one `split_of` beside its launch, and an
operation states it on its `TaskDescription` with `state_split(StatedSplit)`: the runtime's
`NodeSplit` and the `PartKernel` each part runs. The split's `operation` is
`part_operation<Kernel>(description.operation)`, so two kernels of one operation, such as two
epilogues of one product or two element types, run under two operations.

A part kernel reads nothing but its range, the split's `parameters` and the bound operands, so the
same function runs a part on any device. Its state is packed with `PartParameterWriter` into at
most `K_PART_PARAMETER_WORDS` words, the runtime's `K_MAX_SPLIT_PARAMETERS`; a state that does not fit, a
functor that is not trivially copyable, or one that holds bindings states no split and the task
runs whole. No pointer or heap state rides in the parameters: `put_bytes` refuses a pointer type.

`operand_part.hpp` holds the part every split over N bound operands shares. `OperandPart<Args, N>`
is the element type (8 bits), each operand's slot (8 bits) and byte offset (48 bits), and the
bytes of `Args`; an operand past slot 255 or 2^48 bytes, or `Args` wider than the words left,
does not fit. `OperandPartKernel<Body>` reads the part back and calls `Body::run` with the part's
first element and count, and `make_operand_split<Body>` sets the split's operation and parameters
on the `NodeSplit` its brick states. A body names `Args` and `K_OPERANDS`. The map and zip parts of
`functor_map` and the Level 1 maps of `blas` are its bodies.

`Engine(SushiRuntime::Runtime&)` owns one `PartKernelTable` and installs it once with
`AdvancedControls::install_part_kernels`; `Engine::part_kernels()` returns it, null on a host
engine. `GraphTaskSink` takes it as an optional port, and so do `TaskRecorder(Recorder&,
ScratchPool&, LateCountHold&, ExecutionMode, PartKernelTable*)`, `RuntimeGraphHost`,
`RecordingGraph` and `RecordingFixture`. When a task states a split and a kernel, the sink adds the
kernel under the split's operation (adding an operation that has one keeps the first) and records
the split. A split whose join is `JoinKind::Fold` also carries `StatedSplit::fold_kernel`, which the
sink adds under `join.fold`; a Fold split without one is recorded whole, because the runtime's fold
would find no kernel. `fold_kernel` defaults to null; a sink without the port, or a task recorded under `ForceReference`, records no split and
the node runs whole. `PartKernelTable` takes lookups under a shared lock and adds under an exclusive one, so recording threads add
while parts run; `entries()` copies it out, by which the [`cluster`](../cluster/README.md) module gives a worker the same kernels.

## Planning at submit

A task body plans for the device it is given: `KernelPairDispatcher::profile()` returns the
`Profile` of its queue, or the host `Profile` when it holds none. A body that runs again keeps its
plan per `Profile` in a `ProfilePlans` it shares with its copies. A record-time capability check
reads `home_profile_of`, the device the tensor lives on, so an unsupported dtype still throws at
record time.

## `task_handle.hpp`

`TaskHandle` names one task a recorder recorded, or none. It holds the recorder's identity, a
process-wide counter value that is never 0 (`Internal::Detail::next_recorder_identity()`, defined in
`source/recorder_identity.cpp` so every binary that loads the library draws from one counter), and the count of tasks that recorder had recorded
before this one. A default handle has identity 0 and `is_valid()` false. Two handles are equal when
both fields are. The handle exposes no event and no way to wait: the work finishes when
the caller runs the graph.

## `task_description.hpp`

`TaskDescription` is what an operation states about one task besides its operands: the `name` it
reports under, the `SushiRuntime::OperationID` in `operation`, the `SushiRuntime::Determinism` in
`determinism` (`Unstated` by default, copied to `NodeOptions::determinism` and read back as
`PlanNode::determinism`), and `K_MAX_PARAMETERS` (eight) slots of 64 bits in `parameters`.
`set_parameter<T>(index, value)` copies the bytes of a trivially copyable value of at most 64 bits
into one slot and `parameter<T>(index)` reads them back; a slot never written holds 0. An index
outside the slots is an `SB_ASSERT`, and a build with `NDEBUG` ignores the write and reads `T{}`.
`TaskRecorder` hands the slots to the runtime as `NodeOptions::parameters`, and a `static_assert`
beside that call holds `K_MAX_PARAMETERS` at or below `SushiRuntime::NodeOptions::K_MAX_PARAMETERS`.

The type belongs to SushiBLAS and names nothing of the runtime but `OperationID` and `Determinism`.
`TaskRecorder` turns it into `SushiRuntime::NodeOptions` when it records. The runtime copies the
name and the slots, so `name` has to outlive the record call only as far as the runtime is
concerned; a seam that keeps the pointer for its own diagnostics, as `execute_typed_task` does,
needs it for the life of the task, and every operation passes a string literal.

`split`, `part_kernel` and `fold_kernel` hold the split the task states, the kernel its parts run
and, for a Fold join, the kernel its fold runs, set together by `state_split`; see [Split tasks and their part kernels](#split-tasks-and-their-part-kernels).
`orders_after_dependencies` is `true` by default: the task orders its device work through SYCL event
dependencies alone and reads no operand data on the host. `submits_fixed_work` is `false` by default;
an operation sets it when every run of the body submits the same kernels and waits for nothing, which
lets a command graph record the body. `GraphTaskSink` copies both to the node's options, clearing
them under `ExecutionMode::ForceReference`; no operation sets the first.
[Bodies a command graph records](../../../docs/architecture/ENGINE_AND_RECORDER.md#bodies-a-command-graph-records)
names the operations that make no promise.

`shape` holds the facts the cost rule of the operation reads, as one of the structs of [`cost_shape.hpp`](../../foundation/cost/README.md). A description that states none has an empty shape, and its task states no cost.

## `operation_options.hpp`

`OperationOptions::name` is the label of the node and must not be empty.
`OperationOptions::determinism` is a `SushiRuntime::Determinism`, with the runtime's values
`Unstated`, `Bitwise`, `Tolerant` and `Cosmetic`; `Unstated` is the default. An operation copies it
to `TaskDescription::determinism`, `TaskRecorder` to `NodeOptions::determinism`, and the runtime's
plan reports it as `PlanNode::determinism`. No second enum mirrors the runtime's, and no parameter
slot carries it. `Dispatch::require_operation_options(options, operation)` is the one record-time
check: it throws `std::invalid_argument` naming `operation` and `'options'` for an empty or null
name and for a class outside the enum. `IndexOps`, `SignalOps` and `BlendOps` take an
`OperationOptions` and call it; every other family takes a name and an `OperationID` instead.

## `operand_set.hpp`

`OperandSet` is what an operation declares about one task. `reads`, `writes` and `updates` take a
tensor, append its `Tensor::region()` to the read list, the write list or both, and retain its
storage; a tensor without storage adds nothing. `updates` is how a task states that it reads what
it writes: SushiRuntime has no read-write intent of its own and reads a region in both lists as
one. `functor_map`'s `bind_updates` declares through it. `scratch` declares a `ScratchBuffer` as written
and retains its block's storage. `merge` adds another set's declarations, which is how a GEMM
epilogue's operands join the task's. The recorder reads the two region lists for the dependency
tracker, `retained()` for the keep-alive, `owner_liveness()` for the owners of borrowed storage
the runtime checks before a run, and `has_device_only_operand()` for the refusal under
`ForceReference`.

`bind(tensor)` adds the tensor's handle and the base address of its allocation to the task's bound list and returns the
`OperandBinding` of its first element: the slot, in bind order, and the bytes from the base of the allocation to that
element. A task binds every tensor its body dereferences, in a fixed order, and records no address of any of them. A
tensor without storage binds nothing and its binding reads as a null address. `bind` declares no region and `merge`
copies no binding. A task whose body also holds a raw address, such as a leased scratch, binds nothing, because the
runtime cannot rebind that address.

`GraphTaskSink::add_pair` records every node through one call, `Recorder::task` with the access set
and `bound_handles()`. A node that bound no handle is recorded host-fixed: the runtime does not
rebind it.

### `Internal::StorageKeepAlive`

Holds one reference per distinct `Storage`. The first six sit in an inline array and a seventh
spills to a `std::vector`, so the common task allocates nothing for it. Retaining a storage twice
holds it once.

`declared_read_bytes()` and `declared_written_bytes()` are the sums of the lengths of the read and of the write regions, and `declared_bytes()` is their sum, so an updated operand counts twice and a region with no length of its own counts nothing. For a dense operand it is a lower bound of the traffic, and for a strided one the span of the view. A task that touches part of an operand says how many elements: `reads(tensor, elements)`, `writes(tensor, elements)` or `updates(tensor, elements)`. The dependency tracker still sees the whole region. `touched_read_bytes()` and `touched_written_bytes()` are the declared bytes without the elements left alone, and they are the bytes of the task's cost. `trmv` declares its matrix with the elements of one triangle, and `take_rows` its table with the elements of the rows it takes.

## `kernel_pair_dispatcher.hpp`

`KernelPairDispatcher` holds the execution mode the recorder had when the task was recorded
and the queue the task runs on. It is built from the mode and an optional queue: the graph adapter
builds one per run with the runtime's queue, and the host adapter builds one with none.
A task body calls `dispatcher.run(deps, reference_fn, sycl_fn)`. Under
`ForceReference` it waits on the dependencies, calls `reference_fn` on the calling thread and
returns an empty event; under `Auto` and `ForceSYCL` it returns what `sycl_fn(queue(), deps)`
returns. It is the one place the two branches are written. `queue()` returns the held queue and
throws `UnsupportedExecution` when there is none, as on a host engine; `has_queue()` tells which.
`run(q, deps, reference_fn, sycl_fn)` takes the queue as an argument and is deprecated; it goes
with the old body shape in H5.

`run` returns what its SYCL function returns: a `sycl::event`, or a `Device::SubmittedEvents` for a function that submits several kernels. Under `ForceReference` it returns an empty value of that type.

`recorded_scratch()` returns the `Detail::RecordedScratch` of a body that is being recorded into a command graph, and null when the queue runs its work. A `ScratchLending` keeps its leases there.

## `rng_stream.hpp`

`RNGStream` holds one counter-based random stream: a seed and an offset counter, both guarded by
one `std::mutex`. The engine owns one by value and hands it out through `Engine::rng()`. A
`RandomOps` view holds a reference to a stream, the engine's or one the caller built, and passes
it to `Dispatch::execute_random` in `<SushiBLAS/random/dispatch.hpp>`, which reserves
the offset of each task. No random operation reaches the engine.

- `reseed(seed)` stores the seed and rewinds the offset to zero under the lock, so one seed
  followed by one call sequence always draws the same numbers. It is what
  `RandomOps::set_seed` runs.
- `seed()` returns the current seed.
- `reserve(count)` returns an `RNGPosition` holding the seed and the current offset, then adds
  `count` to the offset, all under the lock. Every random task reserves one offset, so tasks
  recorded from different threads get distinct `(seed, offset)` pairs, and a `reseed` racing a
  reservation can never pair one seed with the other seed's offset. The record call that follows
  the reservation waits on the mutex of `TaskRecorder`, so two random tasks recorded from two
  threads may reach the graph in the other order than their offsets.

The lock is taken once per recorded random operation, never inside a kernel.

## `scratch.hpp`

`ScratchBuffer` leases one device scratch block from a `ScratchPool`. The constructor takes the
pool, a byte count and the device index of the operand's storage, so the scratch sits on the
device the work was planned for. A size of 0 leases nothing and `data()` is null. Copies share
the block through a handle count; a task body captures the buffer by value, and the block goes
back to the shelf when the last copy is destroyed, which is when the graph drops the task.
`bytes()` is what the caller asked for, not the size of the block. `region()` is the write region
a task declares for the scratch, and `OperandSet::scratch` declares it and retains the block's
storage. A task body leases through `ScratchLender` (`scratch_lender.hpp`) at submit, on the
device of its queue, and calls `return_after(event)` or `return_after(events)` on the lease: the
shelf notes each event under its mutex, so any copy may call it from any thread, and keeps the
block pending until every noted event completes. `Internal::return_scratch_after` notes every
event of a `Device::SubmittedEvents`, not only the last. When the last handle is dropped while an
exception is in flight, the body may have submitted kernels it never returned an event for, so
the shelf waits on the noted events of the block, then on the whole queue of the block's device
when the block has one, re-zeroes the fold counter cell, and only then lends the block again.
A host block (`HostScratchSource`) has no queue. When a driver that launches several times throws
part-way on a host block, the shelf waits only on the events noted through `return_after`; a
launch the driver submitted without noting its event is not covered, and the block may be lent
again while that launch still runs. A device block is covered either way by the queue wait. The reduction executors in
`reductions/dispatch.hpp` and `Internal::lease_blas_scratch` in `operands/scratch_lease.hpp` lease
this way; none of them builds a `Storage` for scratch itself. `ScratchLease` names the same type.

`fold_counter()` returns one `std::uint32_t` cell in the block's memory, on the lease's device,
valid for the lease's lifetime. It is the last 4 bytes of the block, after the bytes the caller
asked for, so a request of `bytes` takes a block of at least `bytes` rounded up to 4, plus 4. The
cell is zero whenever a lease is handed out: the shelf writes zero into it when it allocates the
block, a reduction's folding group leaves it zero when it finishes, and the shelf writes zero
again before it lends a block whose work failed (a dropped handle during an exception, or an event
whose state query or wait threw) or one a recording held. A block whose cell cannot be written is freed, never lent. A fold and
a ticketed launch write the cell; see `docs/design/KERNEL_THROUGHPUT/README.md`, "One launch".

`ScratchBuffer::for_recording(shelf, bytes, device_index)` leases a block for a body a command graph
records. `return_after` notes nothing on such a lease, since the events of a recorded launch belong to
the graph. `Detail::RecordedScratch` keeps the leases of one task: `begin_recording()` starts one recording,
and `lease` hands out the kept block of that size the recording has not taken yet, or the one its callable leases.

`ScratchLender` holds a `std::shared_ptr<const ScratchLending>`. `ScratchLending`
(`scratch_lending.hpp`) is the port; `ShelfScratchLending` (`shelf_scratch_lending.hpp`) leases from
a pool's shelf, and a test hands `ScratchLender(std::shared_ptr<const ScratchLending>)` a double.
Operations keep taking a `ScratchLender` by value.

## `scratch_pool.hpp`

`ScratchPool` owns the shelf through a shared pointer; a lent block and a `ScratchLender` hold the
shelf too, so the shelf can outlive the pool. `idle_block_count()` reports how many
blocks sit idle and `trim()` frees them, holding pending one whose queued work runs; neither touches a lent block.
`pending_block_count()` reports the blocks that came back while work that used them may still
run. They are the pool's, and the next lease moves those whose work ended to the idle ones. The one constructor,
`ScratchPool(ScratchBlockSource&)`, takes the blocks from a source the caller keeps alive for the
pool: a `RuntimeScratchSource` built over a runtime for device memory, or a `HostScratchSource`.
The pool keeps no runtime. `Engine` owns one
pool and its recorder hands it to operations through `TaskRecorder::scratch_pool()`.

Destruction runs in this order. `Engine` declares its block source before its pool, so the pool
dies first. `~ScratchPool` calls `ScratchShelf::close()`, which waits on the work of every pending
block, frees every idle and pending block and drops the source pointer. After it, `take()` and
`device_index_of()` throw, and a block that comes back is freed at once. A lender a graph or a
static keeps past the engine holds only an empty shelf, whose destructor frees nothing and waits on
nothing. A block still out on lease when the pool dies keeps its own `Storage`; its holder must drop
it while the memory's runtime lives.

`ScratchBlockSource` serves `serve(bytes, device_index)`, a `Storage` of at least `bytes`, and
`device_count()`; it refuses zero bytes and a device past the last with `std::runtime_error`.
The pool hands out no buffer a node owns: `NodeBufferSource::allocate(bytes)` does, with no shelf.
`RuntimeNodeBufferSource` allocates `Residency::Shared` when device 0 supports shared USM and `Residency::Device` otherwise, so the coherence plan copies it between devices;
`HostNodeBufferSource` makes host memory. `Engine` owns one beside the pool and returns it
from `node_buffers()`; `RecordingGraph`, `RecordingFixture` and the probes pass it to the recorder.
`RuntimeScratchSource` serves `Residency::Device` storages of a runtime. `HostScratchSource` serves host
storages for device 0 and counts them (`served_blocks()`, `served_bytes()`) and the ones released when their last `Storage` goes (`released_blocks()`, `live_blocks()`), so a pool runs in a test that
makes no device. Both pass `BlockSourceContract` (`tests/engine/engine/test_scratch_block_source.cpp`),
`Small_` on the host source and `Medium_` on the runtime source.

## `scratch_shelf.hpp`

`Detail::ScratchShelf` keeps idle blocks per device queue and per size class. There are six
classes, 128 bytes to 4096 bytes in powers of two, and a request with its fold counter cell is
rounded up to the smallest class that holds it: 124 bytes fit the 128-byte class, 125 bytes take
the 256-byte one. `take` hands out an idle block of that class or asks the block source for a new
storage (`Residency::Device` from the runtime source). A request above 4096 bytes is allocated at its own size
unless `Detail::ScratchLargeIdle` holds an idle block for it: the smallest one that holds the request and at most
twice as much. When such a block comes back it is kept idle while the device's idle blocks above the classes stay
within 256 MiB and 32 blocks, and freed otherwise; the owner set the ceiling on 2026-12-06. `give_back` keeps at
most 64 idle blocks per class per device and frees the rest. The idle lists are reserved to that ceiling when the shelf is built, so returning a block
never allocates. One `std::mutex` guards the lists; it is taken at record time and when a task
is destroyed, never inside a kernel.

`take_recorded` lends a block to a recording. It counts the bytes the body asked for, not the block's size, in
the device's `Detail::ScratchRecordedHold` and throws `std::runtime_error` when they would pass
`Detail::K_SCRATCH_RECORDED_BYTES`, 256 MiB; the bytes are taken off when the block comes back.

A block returned with work noted on an in-order queue stays idle for that queue, and `take` hands it to the next lease
from that queue with no event query; a lease from another queue takes only a block whose work ended. Any other block
whose work has not completed waits in `Detail::ScratchPendingReturns` (`scratch_pending_returns.hpp`), which the shelf
owns; the shelf keeps only the classes. `take`, `trim` and `reclaim_completed` move a block out once its work ends. A block whose work failed is
taken out under the pending list's mutex, waited on and re-zeroed with no mutex held, and then
kept idle or freed under the shelf's mutex, so a lease of another class is served meanwhile.
`close` drains the list the same way. The work is read through a `Detail::ScratchWorkWatcher`
(`scratch_work_watcher.hpp`); the shelf takes one as a constructor argument, `SyclWorkWatcher`
(`sycl_work_watcher.hpp`) by default. An event whose state query throws is logged and counts as
failed. If the pending list cannot grow, the return waits on the work instead.

`take` counts each lease in a `Detail::ScratchLeaseCounters` (`scratch_lease_counters.hpp`) as a pool hit, a pool miss or, above the classes when it allocates, an unpooled lease (`pool_hits()`, `pool_misses()`, `unpooled_leases()`), and adds the same counts to SushiProfiler as the counters `blas.scratch.pool_hit`, `blas.scratch.pool_miss` and `blas.scratch.unpooled`. A lease is the zone `blas.scratch.lease`, `give_back_lent` the zone `blas.scratch.return` and `reclaim_completed` the zone `blas.scratch.reclaim`, which a lease also enters; the zones and the counters go through `profile_hooks.hpp` (`Internal::in_scratch_zone` with a `ScratchZone`), so `scratch_shelf.hpp` includes no profiler header.

## `task.hpp`

`execute_typed_task` holds the eight-arm dtype switch of the operations that record their pair through
it, and takes the family its diagnostics name as a parameter. `execute_blas_task` of `blas/blas_task.hpp`
names "BLAS operation" and forwards here.

The header includes the recorder, the operand set and the dispatcher, and not
`<SushiBLAS/engine/engine.hpp>`: the seam takes a `TaskRecorder&` and never sees an `Engine`.

### `execute_typed_task`

Calls `Dispatch::require_domain<Dom>` and then `TaskRecorder::record_pair` with a `Detail::TypedTaskBody`: one `switch
(dtype)` that calls the operation's closure with a value of the element type. An unsupported dtype fails at record
time (P1 corollary), never silently no-ops. Its arguments are the recorder, the `TaskDescription`, the `OperandSet`,
the dtype, the family and `op_func`, which is callable as `(auto scalar_type, const KernelPairDispatcher&, const
std::vector<sycl::event>&) -> sycl::event`. The BLAS, sparse and spatial operations record through it, so none of them
reads the execution mode: the dispatcher the body receives already holds it.

- `Dom`: Which element types to instantiate `op_func` for, in exactly the sense `Dispatch::Domain`
  defines for the math and logic families. It defaults to `Domain::RealAndComplex` because that
  is what every built-in BLAS *arithmetic* op wants; the parameter exists for callers whose functor
  is written outside this library and is therefore no more likely to be well-formed for
  `std::complex` than an elementwise lambda is, and for operations that pass another domain:
  `window_dot` passes `Domain::Real`.
- `family`: What kind of operation this is, for diagnostics: "BLAS operation", "Spatial operation".
  A string literal, because the task body keeps the pointer.

Returns: The `TaskHandle` of the recorded task; the work is deferred until the caller runs the graph.

Throws `std::invalid_argument` at record time if `dtype` falls outside `Dom`, and
`UnsupportedExecution` at record time as `TaskRecorder::require_host_reachable` describes.

At `switch (dtype)`: spelled out rather than routed through Dispatch::with_element_type, which is
what the elementwise, non-linear and logic families use. `op_func` takes a *value* of the element
type alongside the queue and the dependency list and returns the submitted event, which is not the
one-argument, void-returning arm that helper calls. Wrapping it to fit with a nested generic lambda
crashes this project's clang outright under -fdelayed-template-parsing (a null-dereference during
instantiation of the HALF arm; the device pass also fails with "SmallVector unable to grow"). The
body is therefore a class, `Detail::TypedTaskBody`, whose `operator()` holds the switch, not a
lambda. Eight arms, the same eight as with_element_type (`UINT32` falls to the throw in both) and the
same domain rule on the complex and integer arms, kept in step by hand until that compiler bug is gone.

The `SB_THROW_IF(true, ...)` that ends the dtype switch is unreachable in practice, because
`require_domain` rejected the dtype at record time. A switch that can fall through to nothing is how
a silent no-op gets in, so it ends in a throw rather than in a default return.

`Detail::TypedTaskBody::operator()` throws `std::runtime_error` from that last statement.

The result type is `std::invoke_result_t` of `op_func` on `float`, and each arm calls `op_func`
directly rather than through a helper with a deduced return type: a `decltype(auto)` call inside the switch makes this clang instantiate a generic
`op_func` while it parses the switch and reports "'case' statement not in switch statement".

`TypedTaskBody` returns the type its function returns for every dtype: a `sycl::event`, or a `Device::SubmittedEvents`. The recorded function must return one type for all of them.

## Designs

<!-- designs:begin -->
- [LAYERED_EXECUTION](../../../docs/design/LAYERED_EXECUTION/README.md): SushiBLAS's share of the stack's layered execution: the library becomes the one door to computation for SushiAI and SushiEngine.
<!-- designs:end -->
