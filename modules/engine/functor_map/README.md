# functor_map

The per-element seam: the map and zip task bodies, and the bindings that declare the tensors and
narrow the scalars a functor reads. `elementwise`, `nonlinear` and `logic` record their operations
through it, and `broadcast` records through the broadcast task body.

It depends on `core`, `support`, `tensor` and `engine`. Its headers are included as
`<SushiBLAS/functor_map/<name>.hpp>`.

| File | Declares |
| --- | --- |
| `broadcast_task.hpp` | The task body of the broadcast seam, with its nested host loops and its SYCL path |
| `index_task.hpp` | The task bodies of the per-index seam, `IndexTask` and `TypedIndexTask`, with their serial host path and their SYCL path |
| `map_operand.hpp` | MapOperand, which names where a task finds one operand at each run, and the two calls that bind a tensor to a task or record its address |
| `map_task.hpp` | The task bodies of the per-element seams, each with its serial host path and its SYCL path |
| `read_binding.hpp` | The binding that declares the tensors an element functor reads and hands them to it as typed pointers |
| `scalar.hpp` | ElementScalar, a double operation parameter narrowed once to every element type |
| `scalar_binding.hpp` | The binding that narrows an operation's scalar parameters on the host before its functor reaches a kernel |
| `update_binding.hpp` | The binding that declares the tensors an element functor reads and writes in place and hands them to it as typed pointers |
| `write_binding.hpp` | The binding that declares the tensors an element functor writes and hands them to it as typed pointers |

Each section below holds the reasoning a header carried in its comments until 2026-10-05, under the
name of the file and of the symbol it belongs to.

## The per-element seam

The executors in `elementwise/dispatch.hpp`, `nonlinear/dispatch.hpp` and `logic/dispatch.hpp`
share one task body. Each checks its operands, declares them in an `OperandSet` and records a
`Detail::MapTask` (one output from some inputs) or a `Detail::ZipTask` (N tensors advanced
together) through `TaskRecorder::record_pair`. The functor the caller hands over is one of three
things:

- a bare callable over elements;
- a `bind_scalars(fn, s0, s1, ...)` bundle, whose scalars the seam narrows to the element type on
  the host and passes after the elements;
- a `bind_reads(fn, read_as_element(t0), read_as<U>(t1), ...)` bundle, whose tensors the seam
  checks, declares on the task and passes as typed pointers after the elements. `fn` may itself
  be a `bind_scalars` bundle, and its scalars then come last;
- a `bind_writes(bind_reads(fn, ...), write_as_element(t0), write_as<U>(t1), ...)` bundle, whose
  tensors the seam checks, declares as written on the task and passes as writable typed pointers
  after the read pointers: `fn(elements..., reads..., writes..., scalars...)`;
- a `bind_updates(bind_reads(fn, ...), update_as_element(t0), update_as<U>(t1), ...)` bundle,
  whose tensors the seam checks, declares as read and written and passes as writable typed
  pointers between the read and the write pointers. Only `IndexOps` takes the last two.

### `functor_map/map_task.hpp`

`MapTask` and `ZipTask` hold the dtype, where each operand is found, the element count and the
functor. A `MapOperand`, declared in `map_operand.hpp`, names an operand by a binding into the table the
task's run is given or by a recorded address; the task reads the addresses and their alignment at each run. A functor that
declares reads (`bind_reads`) holds raw read addresses, so its task records addresses and binds
nothing. Under
`ForceReference` the body runs `Serial::map` or `Serial::zip_inplace` on the host; under any other
mode it submits one kernel, with the launch shape planned from the queue's device: `MapTask`
through `Launch::strided_map` over contiguous views, which is `Launch::map`, and `ZipTask` through
`Launch::zip_inplace`. Both paths call the same functor, so the host path is not a second
implementation of the operation. `make_map_task` builds a `MapTask` from recorded addresses and `make_operand_map_task` from
`MapOperand`s.

### `functor_map/scalar_binding.hpp`

`bind_scalars` returns a `ScalarBound`, which holds each scalar as an `ElementScalar` and stays on
the host. Inside the `with_element_type` arm the seam calls `narrow_for(tag, op)`, which returns a
`NarrowedOp<Fn, T, N>` holding the scalars in the element type `T`; that is what the kernel
captures. A HALF or FLOAT32 kernel therefore carries no double. A plain functor passes through
`narrow_for` unchanged.

### `functor_map/read_binding.hpp`

A functor that dereferences a tensor the seam does not know about, such as a per-channel table,
reads memory the task never declared, and the graph is free to run the task that writes it at the
same time. `bind_reads` closes that: `read_as_element(t)` names a tensor read as an array of the
operation's own element type and `read_as<U>(t)` one read as an array of `U`. The seam then

- checks each read with `ReadBound::require`: it must hold elements, have storage, hold the dtype
  it was declared with and be contiguous, and its device must be able to compute in that dtype;
- declares each read with `ReadBound::declare_into`, which refuses a read that overlaps a region
  the task writes;
- keeps only the base addresses in the task (`AddressedOp`) and hands the kernel a `ReadingOp`
  typed for `T`.

Declaring a read also retains its storage until the task is destroyed, and a device-only read is
refused under `ForceReference` with the operands. A bare functor declares nothing:
`require_declared_reads` and `declare_reads` are no-ops for it.

### `functor_map/write_binding.hpp`

`bind_writes` is the counterpart of `bind_reads` for the tensors a functor writes through a
pointer: `write_as_element(t)` names a tensor written as an array of the operation's own element
type and `write_as<U>(t)` one written as an array of `U`. Both take a tensor that outlives the
call, never a temporary. `bind_writes` wraps a bare functor, a `bind_scalars` bundle or a
`bind_reads` bundle; reads bind inside, so the call order is
`bind_writes(bind_reads(fn, reads...), writes...)`. The seam then

- checks each write with `WriteBound::require`, which applies the checks of a read under the
  operand name `write k`;
- declares each write with `WriteBound::declare_into`, after the reads were declared with
  `declare_reads`;
- keeps only the base addresses in the task (`WriteAddressedOp`, held as the functor of the
  `AddressedOp` when the bundle also reads) and hands the kernel a `WritingOp` typed for `T`.

A tensor named in a read and in a write of one task is one region read and written: the read stays
declared once by `declare_reads`, and `declare_into` adds the write once and skips a write whose
region the task already holds, so a tensor named in two writes is declared once too. A write that
overlaps a region the task reads without being that region is refused, because the seam would
declare one tensor under two views. The seam cannot see which element an index writes: whole
tensors are declared as written, and indices of one call that write one element are ordered by the
caller.

The seam calls `require_declared_reads` and `require_declared_writes`, then `declare_reads` and
`declare_writes` in that order, and records `task_functor` with the kernel built by `kernel_op`.
A bundle that declares writes does not suit the elementwise, nonlinear and logic seams, which
write their own output. A write that overlaps a region the task already writes is refused; before
`declare_writes` runs, the only such regions are the task's updates.

`element_dtype_of` returns the dtype of the first `read_as_element`, `update_as_element` or
`write_as_element` tensor of a bundle, in that order, for a seam that has no tensor of its own to take the element type from.
`IndexOps` is the one caller.

The kernel functor is narrowed by `narrow_for`, which calls the `narrow<T>()` member of any op that
has one, as `ScalarBound` and `WriteAddressedOp` do.

### `functor_map/update_binding.hpp`

`bind_updates` declares the tensors a functor reads and writes in place: `update_as_element(t)`
names one as an array of the operation's element type and `update_as<U>(t)` one as an array of
`U`. Both take a tensor that outlives the call. A write alone is not enough for such a tensor:
SushiRuntime's distributed layer pins a write-only buffer on the worker without pulling its
contents (its worker buffer cache allocates an output and pulls only inputs), so a kernel that reads it there sees
stale or uninitialised bytes. An update reaches the task through `OperandSet::updates`, as one
region read and one written.

The call order is `bind_writes(bind_updates(bind_reads(fn, reads...), updates...), writes...)`,
and the functor takes `fn(i, reads..., updates..., writes...)`: inputs, then the tensors read and
written, then the outputs. Each layer appends its pointers after those of the layer it wraps, so
this order needs no new mechanism. `bind_updates` refuses to wrap a `bind_writes` or another
`bind_updates` bundle at compile time.

- `UpdateBound::require` applies the checks of a read under the operand name `update k`.
- `UpdateBound::declare_into` runs after `declare_reads` and before `declare_writes`. It refuses an
  update that overlaps any region the task reads or writes, or another update of the bundle,
  even when the region is the same: a tensor read and updated would reach the functor through two
  pointers.
- The task keeps a `WriteAddressedOp` for the updates, inside the reads' `AddressedOp` and around
  the writes' `WriteAddressedOp`.

`Detail::IsWriteBound` is true for an update bundle, so the elementwise, nonlinear and logic seams
refuse it as they refuse a write bundle. A seam that takes updates calls
`require_declared_updates` and `declare_updates` between the read and the write calls.

## `functor_map/broadcast_task.hpp`

`BroadcastTask` runs `out[o, n] = op(a[o, n], v0, ..., vN-1)` for one to four vectors, each
selected by the outer index `o` or the inner index `n`. `BroadcastIndex` names which; the
`BroadcastOperands` struct holds the two extents, the base addresses and one `BroadcastIndex` per
vector. A `BroadcastBinding` holds the same, with a `MapOperand` in place of each address, and
`resolve` turns it into `BroadcastOperands` at each run from the table the run is given, as
`MapTask` does; a task built from `BroadcastOperands` records addresses and binds nothing. Under `ForceReference` the body runs two nested loops over `o` and `n`; under any other
mode it submits one `Launch::strided_map<CoordinateLaunch::Flat2D>` kernel over rank-2 views: `out`
and `a` with strides `(inner, 1)`, and each vector with stride 0 along the index that does not
select from it. It launches through `Launch::flat_indexed_2d(outer, inner)`, a flat
`sycl::range<2>`, so no work-item divides. The host loops call
`BroadcastElement` and the kernel calls the same functor `kernel_op` returns, so the host path is
not a second implementation of the operation. Each element of `a` is read before the element of `out` at the same index is
written, which is what lets `out` be `a`. There is no `sycl::vec` path. `make_broadcast_task`
builds the body from recorded addresses and `make_operand_broadcast_task` from a `BroadcastBinding`; `execute_broadcast` in
[`broadcast`](../../operations/broadcast/README.md) is its only caller.

## `functor_map/index_task.hpp`

`IndexTask` runs `op(i)` for each `i` below a fixed count, in order on the host under
`ForceReference` and as one kernel through `Launch::indexed` otherwise. The functor is the one
`kernel_op` builds, so a bundle with reads and writes is called as `fn(i, reads..., writes...)`.

`TypedIndexTask` is the same body for a functor that is already typed, with no dtype branch.
`ElementwiseOps::convert`, whose source and destination types differ, and `ElementwiseOps::ordered_sum`,
whose input count is known only at run time, record through it.

A late count does not go through `IndexTask`. `record_index_task` takes the dtype branch at record
time and hands `TaskRecorder::record_late_pair` two things built from the same functor: the kernel
the runtime's dynamic node runs on the device, and `LateIndexHostRun`, the `ForceReference` body.
The host body reads the width from the count tensor when it runs, which is after the node that
wrote it. It reads the width as the unsigned 32-bit word the runtime reads and refuses a width
above the capacity, a negative `INT32` included, as the runtime fails a run for the same.
`IndexOps` in [`index`](../../operations/index/README.md) records both.

## `functor_map/scalar.hpp`

### `ElementScalar`

A scalar parameter of an elementwise or non-linear op (`pow`'s exponent, `clamp`'s bounds, the
`leaky_relu` and `elu` alpha) is a `double` in the public signature. `ElementScalar` narrows it on
the host, once, to `sycl::half`, `float`, `double`, `int32_t` and `int64_t`, and the kernel reads
the member for its element type through `as<T>()`. A HALF or FLOAT32 kernel therefore does no
double arithmetic. The HALF member is the `double` rounded to binary32, then to binary16. Narrowing to an integer type saturates to the type's range, truncates toward
zero and maps NaN to 0. The task metadata records the `double` as given.
