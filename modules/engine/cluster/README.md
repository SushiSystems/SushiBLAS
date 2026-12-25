# cluster

The tensor side of SushiRuntime's distributed layer. It gives a caller two ways to a worker: tensors
packed into one pinned host buffer that a registered task computes on, and tensors shared where they
lie, so that the runtime sends parts of ordinary operations to workers. The design is in
`docs/design/LAYERED_EXECUTION/README.md`, section "The cluster module", and in `WORK_SHARING.md`
beside it.

The module is added only when `SB_ENABLE_DISTRIBUTED` is on, and needs SushiRuntime built with
`SR_ENABLE_DISTRIBUTED`, which is when the `SushiRuntime::distributed` target exists.

It depends on `core`, `engine` and `tensor`, and on `SushiRuntime::distributed`. Its headers are included
as `<SushiBLAS/cluster/<name>.hpp>`.

| File | Declares |
| --- | --- |
| `bound_pack.hpp` | `BoundPack` and `PackSpan`, the typed segments and tensors of a pack a kernel received |
| `cluster_binding.hpp` | `ClusterBinding`, the cluster and the kernel registry one engine works with |
| `cluster_node_buffers.hpp` | `ClusterNodeBuffers`, a node buffer source whose buffers the workers know |
| `pack_layout.hpp` | `PackLayout`, `PackEntry` and `PackSegment`, where each tensor of a pack lies |
| `remote_task.hpp` | `record_remote()`, `bind_views()`, `remote_operation()` and `remote_operation_name()` |
| `tensor_pack.hpp` | `TensorPack`, the buffer of one layout, tensor views over it and the gather and scatter tasks |
| `worker_part_kernels.hpp` | `register_part_kernels()`, which gives a worker the kernels of an engine's split tasks |

## Operations whose parts run on a worker

An operation that states a split needs no change to run on a cluster. The runtime cuts its node by
the time or the energy it models for each machine, as `WorkSharing` says, and sends a worker the
parts that pay; how an operation states its split is in
[the engine's README](../engine/README.md#split-tasks-and-their-part-kernels).

The master does three things before the first run of the graph:

1. `Engine::set_work_sharing(WorkSharing::Time)`, or `Energy`, turns sharing on.
2. `ClusterBinding::share(tensor)` shares every tensor of the operation, the result included. While
   the workers do not know one of them, every part of the node runs on this machine.
3. The recorder takes `engine.part_kernels()`, and a `ClusterNodeBuffers` over
   `engine.node_buffers()` as its node buffer source. A shared fold, such as `dot`, a norm or a sum,
   writes one result per leaf into a buffer the node owns, which no caller holds to share.

```cpp
ClusterNodeBuffers node_buffers(engine.node_buffers(), binding);
Operands over = operation.make(engine);
binding.share(over.left);
binding.share(over.right);
binding.share(over.result);
RecordingFixture recording(*master_, engine.scratch_pool(), engine.mode(),
                           engine.part_kernels(), &node_buffers);
operation.record(recording.recorder(), over);
```

Source: `tests/library/umbrella/test_SushiBLAS/test_cluster_operations.cpp`

A worker needs the part kernels of the same operations. It builds an `Engine` on its own runtime,
records the calls the master records over tensors of its own, drops the graph without running it, and
hands the engine's table to `register_part_kernels()`:

```cpp
Engine engine(runtime);
RecordingFixture recording(runtime, engine);
Operands over = operation.make(engine);
operation.record(recording.recorder(), over);
(void)recording.discard();

auto kernels = SushiRuntime::make_sushi<KernelRegistry>();
register_part_kernels(*engine.part_kernels(), *kernels);
```

Source: `tests/library/umbrella/test_SushiBLAS/test_cluster_operations.cpp`

The id of a part kernel hashes the kernel's type name, which holds the element type and the functor
of the call, so master and worker run the same build. A worker refuses a part whose kernel it lacks;
the master then runs that part itself and sends the worker no more parts.

A worker over an OpenCL CPU device compiles the kernels of a part when the first such part arrives.
`Medium_ClusterOperations.AProductSendsOnePartToTheWorkerAndStaysExact`, where master and worker are
one process, took 0.13 s with an empty kernel cache and 0.03 s with a full one (Ryzen 5 7600X,
intel-llvm clang 21, Windows, 2026-12-25). A part with no result within
`ClusterOptions::task_deadline`, 30 s unless the master sets it, is taken back and runs on the master,
so a master whose parts compile for longer sets the deadline above the compile, or to 0 for no bound.
`SYCL_CACHE_PERSISTENT=1`, which the `sb` commands set, keeps the compiled kernel on the worker's disk
for its next start.

The bits of a fold do not depend on the cut: it combines the results of the same leaves in the same
order wherever they were computed. The parts of a map or a product write disjoint elements, and each
part of a product is planned for the device that runs it.

## pack_layout.hpp

`PackLayout::of()` takes an ordered list of tensors and reads only their type, layout and shape.
It gives each data type one segment, in the order of `Core::DataType` (`Half`, `Float32`,
`Float64`, `Complex32`, `Complex64`, `Int32`, `Int64`, `UInt32`), and places the tensors of a type
inside its segment in the order given, with no gap. A segment that holds anything starts on a multiple
of `K_PACK_SEGMENT_ALIGNMENT`, 128 bytes; an empty segment takes no bytes. `size_bytes()` ends at
the end of the last segment. A list that is empty or holds no element is refused.

`PackLayout::segment(dtype)` throws `std::runtime_error` for a value outside `Core::DataType`, as
`of()` does, instead of returning another type's segment; `BoundPack::segment()` passes the refusal
on.

### The fingerprint

`fingerprint()` is the 64-bit FNV-1a hash of this byte sequence, every field little-endian
whatever the host:

| Field | Bytes |
| --- | --- |
| `K_PACK_FINGERPRINT_VERSION` (2) | 4 |
| Entry count | 8 |
| Per entry: data type | 1 |
| Per entry: size of the type in bytes | 8 |
| Per entry: layout (`RowMajor` 0, `ColumnMajor` 1) | 1 |
| Per entry: rank | 4 |
| Per entry: each extent | 8 each |
| Per entry: offset and size in bytes | 8 and 8 |
| Per segment, all eight: offset and size in bytes | 8 and 8 |
| Pack size in bytes | 8 |

Two builds that disagree on any of these, a type size among them, get different fingerprints. A
change to the sequence raises `K_PACK_FINGERPRINT_VERSION`.

### Byte order

A pack carries elements as raw bytes. `pack_layout.cpp` refuses to compile on a host whose
`__BYTE_ORDER__` is not `__ORDER_LITTLE_ENDIAN__`, so a big-endian build never exists; a compiler
that does not define the macro fails the same check. Every toolchain the stack builds with is
clang-based and defines it.

## tensor_pack.hpp

`TensorPack(runtime, layout, device_index)` allocates a `Storage` of the layout's size as
`Residency::Host`, pinned host memory of the device its caller names, and `device_index()` reports
that device. The master and a kernel both reach pinned host memory in place, so a pack crosses to a
worker with no copy through a device, and a host kernel may read it while any other kernel runs: CUDA
on Windows faults a host access to `Residency::Shared` memory during a kernel. The device is an
argument, not read from tensors, because a pack is built from a layout alone: a worker builds one
from shapes, and no tensor exists yet when the buffer is allocated. Copies of a pack name the same
buffer.

`TensorPack::tensor(index)` returns a `Tensor` over the place of one entry, with the entry's type,
layout and shape, and `TensorPack::segment_tensor(dtype)` a one-dimensional `Tensor` over the whole
segment of a type, every entry of that type one after the other. A type no entry has gives an empty
tensor. Both are views of the pack's own `Storage`: nothing is copied or allocated beyond the
`Tensor`, and the view holds the storage, so it outlives the pack. `tensor()` throws
`std::out_of_range` for an index past the entry count. The two names follow
`BoundPack::tensor()` and `BoundPack::segment()`; `view()` already names the `BufferView` of the
buffer. `BoundPack` offers no tensor views: it holds a raw address, not a `Storage`, and the
worker side has no use for them yet. A caller can sum the same segment of several packs with
`ElementwiseOps::ordered_sum()` without scattering any of them first.

`record_gather()` records through a `TaskRecorder` one task that copies each tensor into its
place, and `record_scatter()` one that copies each place into its tensor. The pack enters the
task's `OperandSet` as a `Float32` tensor over the whole buffer, whose size is a multiple of 128. Each takes one tensor per entry in
the layout's order. `PackLayout::require_tensors()` makes those checks without a runtime or a
recorder: it refuses a list of another length, a tensor whose type, layout or shape differs from
its entry, and one with no storage, that is not contiguous or that lives on another device than
the pack. The task reads the tensors and writes the pack, or the
reverse, and keeps every storage it touches alive. The copies run one after the other on the
task's queue; under `ForceReference` they run as host `memcpy` calls, and a tensor in
`Residency::Device` is refused at record time with `UnsupportedExecution`, as
`TaskRecorder::record_pair` refuses every device-only operand.

## cluster_binding.hpp

`ClusterBinding` holds a `Cluster` handle and the `KernelRegistry` the engine's remote tasks run.
It exposes `share()`, `is_shared()`, `has_worker_for()` and `kernels()`, never the cluster
itself. The static `require_kernels()` refuses a null registry, as the constructor does, and
needs no runtime.

`share()` registers a buffer with the master by its `global_handle()`: the buffer of a pack, a whole
`Storage`, or the `Storage` a tensor lies in, which shares every other tensor over it too. The buffer
leaves the registry when its last owner frees it, through the allocator's release observer. A tensor
with no storage is refused, and so is memory no device owns: a host block, which the runtime does not
hold, and a `Residency::Planned` one, which the runtime moves. The binding does not notice a tensor of
another runtime than the cluster's; the caller keeps them apart.

## cluster_node_buffers.hpp

`ClusterNodeBuffers` is a `NodeBufferSource` over another one. `allocate()` takes a buffer from the
source beneath it and shares it through the binding, so the engine allocates as before and a recorder
needs no knowledge of a cluster. It borrows both and outlives neither.

## worker_part_kernels.hpp

`register_part_kernels()` copies `PartKernelTable::entries()` into a `KernelRegistry` through
`register_part_kernel()`. It is called before the registry is handed to a `WorkerAgent` or
`run_worker()`, which seal it.

## remote_task.hpp

`record_remote()` is the tensor form of `record_registered_task()`. It takes the caller's
`SushiRuntime::Recorder`, never an engine graph: a caller with a `TaskRecorder` passes the
runtime recorder it built that `TaskRecorder` on. Each pack becomes one `TaskBuffer`, its view and its handle, inputs
first. It refuses a null pack, a pack the binding has not shared, an operation the registry has
no kernel for and a recording the runtime refuses. The node does not keep the packs alive, so
they must outlive the run.

`bind_views()` runs on the machine that runs the kernel. It takes the views the kernel received
and one layout per view, refuses a different count and a view whose size is not its layout's,
and returns one `BoundPack` per view. `BoundPack::segment()` and `BoundPack::tensor()` return a
`PackSpan`, whose `as<T>()` refuses an element type other than the span's.

`remote_operation_name(name, fingerprint)` returns `<name>:<16 lower-case hex digits>` and
`remote_operation()` its `OperationID`. A worker registers its kernel under it, so a worker whose
layout differs advertises another operation and the master never sends it the task; the task
then runs on the master. `bind_views()` checks sizes only, so the operation name is what refuses
a layout of the same size.
