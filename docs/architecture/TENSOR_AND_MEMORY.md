# 4. `Tensor`, `Storage` and memory

A `Tensor` (`tensor/tensor.hpp`) is metadata: `shape`, `strides`, `rank`, `dtype`, `layout`,
`num_elements`, a `storage` pointer and a `storage_offset`. `transpose()`, `reshape()` and
`slice()` return a new `Tensor` over the same `SushiRuntime::sushi_ptr<Storage>` and move no
data. `K_MAX_TENSOR_RANK` is 6.

`Tensor::make_shape_only(dims, dtype, layout)` builds a tensor with dims, strides, dtype and layout
and no storage, with `shape_only` set. The record-time checks that read only shape and dtype run on
it without a runtime; `data()` and `device()` throw on it, and `Dispatch::require_storage` refuses
it with a message that says it is shape-only. The views taken from it stay shape-only.

`Core::DataType` is `Half`, `Float32`, `Float64`, `Complex32`, `Complex64`, `Int32`, `Int64`,
`UInt32`, with the values 0 to 7 written out in `core/common.hpp`; `Core::K_DATA_TYPE_COUNT` is 8.
`UInt32` is a count type: a tensor of it holds and moves values, the late count of
`IndexOps::for_each` reads it, and an operation that computes refuses it. The values are a file-format contract: none
changes, and a new type is appended. `Core::bytes_per_element()` is the one mapping from a dtype
to its width.

**The integer types are index and mask types.** `iamax`, `argmax`, `argmin` and
`count_nonfinite` answer with an `INT64` because an index or a count stored in a float is exact
only up to the mantissa. Beyond those results the integer dtypes are served by `copy`,
`constant`, the comparison and logic family, `io`, the moves that do no arithmetic (`gthr`,
`gthrz`, `sctr`, `concat_channels`, `slice_channels`, `take_rows`, `take_along`, `put_along`), and
the elementwise operations that have an integer meaning (`add`, `sub`, `mul`, `neg`, `abs`, `min`,
`max`, `clamp`, and `ordered_sum` with weights of 1), whose arithmetic wraps. `argmax` and `argmin`
read integer tensors, and `IndexOps::for_each` and the functor seams serve the domain their caller
states. Every other operation rejects them by name at record time, through `Dispatch::Domain`
([section 6](DISPATCH_SEAMS.md)).

**Layout and the batch axis.** `Core::Layout` (`RowMajor`, `ColumnMajor`) is fixed at
construction and describes the order inside one matrix. `Tensor::layout_strides()` is the single
definition: the constructor lays a tensor out with it and `is_contiguous()` compares against it.
For rank 3 and above the trailing two axes are the matrix and take the layout's order, and every
leading batch axis is outermost in either layout, so a rank-3 `{b, m, n}` tensor has batch stride
`m * n` under both. That matches how `Dispatch::batch_stride` takes the element count of one
matrix as the distance between matrices.

**Offsets count elements.** `storage_offset` is in elements, and `data()` scales it by the
element width, so a view is aligned for its own element type. A view that is not contiguous, such
as a slice along an inner axis, keeps its parent's strides and is built through the
stride-explicit constructor. `Tensor::element_span()` gives the distance from its first element
to its last, `1 + sum((shape[i] - 1) * strides[i])`, which is what the capacity check and
`region()` measure.

An operation addresses a tensor through three accessors and never through the allocation base.
`Storage::allocation_base()` is public, and the identity of an allocation is
`Storage::global_handle()`:

| Accessor | Gives | Used for |
| --- | --- | --- |
| `data()` / `data_as<T>()` | The view's first element | Every kernel pointer |
| `data_or_null()` | The same, or `nullptr` without storage | A source that tolerates an empty operand |
| `region()` | The view's byte interval, keyed on the handle of its allocation | Every declared read and write |

`region()` is what lets a memory planner pack an arena. Two disjoint views of one allocation give
regions that do not overlap, so the tracker does not order them, and two overlapping views are
ordered.

## Storage and alignment

`Storage` (`tensor/storage.hpp`) is a reference-counted object that holds one `StorageBlock`. A
`RuntimeBlock` owns one reference-counted USM allocation with a `SushiRuntime::Residency` (`Shared`,
`Device` or `Host`) on one device queue of a `SushiRuntime::Runtime`; `Residency::Planned` belongs
to `PlannedBlock`, which has no address and no device. The allocation is a `SushiRuntime::Buffer<std::byte>` from
`Runtime::buffer`, which takes the alignment as an argument. Every allocation base is aligned to
`K_STORAGE_ALIGNMENT`, 128 bytes, and the allocated size is the requested size rounded up to
that. An address off that boundary fails an `SB_ASSERT`. The buffer shares ownership of the runtime's state, so a `Storage` may outlive the `Runtime`
object it was allocated from. The allocation is freed when the last reference to the `Storage`
goes. A failed allocation throws `std::runtime_error` with the runtime's message, and so do a
size of zero and a device index the runtime does not drive. `Storage::queue()` returns the
`sycl::queue` of the device that owns the allocation.

A `Storage` holds its bytes through the `StorageBlock` port (`tensor/storage_block.hpp`) and
forwards to it: `data`, `size_bytes`, `residency`, `device_index`, an optional queue, the observer of
a borrowed owner, and the copies of bytes out to host memory and in from it. `RuntimeBlock`
(`tensor/runtime_block.hpp`) is the adapter over a `SushiRuntime::Buffer`; it and `PlannedBlock`
(`tensor/planned_block.hpp`) are the two tensor headers that include `<SushiRuntime/api/runtime/runtime.hpp>`; `HostBlock` (`tensor/host_block.hpp`) is the adapter
over host memory. `Storage::queue()` throws `UnsupportedExecution` when the block has no queue.

A host `Storage`, built by `make_host_storage(n_bytes)`, owns aligned host memory that no `Runtime`
allocated. It rounds and aligns its size as a runtime
storage does, and frees the memory with itself. `allocation_base()` and `size_bytes()` and a
tensor's `data()` work on it, `residency()` reports `Residency::Host` and `device_index()` returns `std::optional` holding 0, and its block has no queue,
as no device owns the memory.

A borrowed `Storage`, built by `borrow_runtime_storage(runtime, buffer)` over a `Buffer<std::byte>` another
owner keeps alive, owns nothing and allocates nothing. The buffer comes from SushiRuntime's
`Interop::borrow` for foreign memory, or from `Buffer::as_bytes()` for a buffer a runtime allocated,
which keeps that buffer's handle. Its size is the buffer's, and its base is aligned to `alignof(std::max_align_t)` at
least, so `Tensor::is_aligned()` may be false for it. An empty or misaligned buffer, one that states
no device (a planned buffer) or one on a device the runtime does not drive throws `std::runtime_error`.

`TensorFactory` (`tensor/tensor_factory.hpp`) allocates dense tensors of one default layout through
a `BlockMaker` it owns (`HostBlockMaker` or `RuntimeBlockMaker`); the runtime of the second must outlive the factory. `create(dims, dtype, residency, device_index)` checks the rank, the sign of each
dimension, the byte count for overflow and the device index, and returns a tensor without storage
when a dimension is 0. `Engine::create_tensor` forwards to it.

`TensorFactory(TensorFactory::Host{}, layout)` makes a factory with no runtime. Its `create` returns
tensors over host storages and accepts only device index 0. It ignores the residency, except that
`Residency::Planned` throws `std::runtime_error`, as `planned` and `from_file` do.

## Retention

A recorded task keeps its operands' storage alive, and watches the owner of a borrowed one.
`OperandSet` takes one reference to the `Storage` of every tensor declared on it, in an
`Internal::StorageKeepAlive` (six references inline, the rest on the heap), and a record call copies
that list into the task. The storage of a tensor the caller drops between the record call and
`Graph::run()` is therefore still referenced when the task runs. `OperandSet` also collects one
liveness observer per borrowed storage and the task declares it, so a run after the owner let go is
refused as `DanglingResource`. A pointer hidden inside a bare functor is not a declared operand: nothing retains it,
orders against it, or checks it under `ForceReference`.

## The scratch pool

An operation that needs device scratch (the staged partials of a fold, the panels of a packed
product, the wide solution of a substitution, the partial sums of a sparse scatter) takes a
`ScratchLender` (`engine/scratch_lender.hpp`) at record time. The task holds the lender by value,
and its body leases the scratch when the graph submits the task.

- `ScratchPool` (`engine/scratch_pool.hpp`) owns a reference-counted `Detail::ScratchShelf`
  (`engine/scratch_shelf.hpp`) of idle blocks per device queue. The shelf takes new blocks from a
  `ScratchBlockSource` (`engine/scratch_block_source.hpp`): `RuntimeScratchSource` allocates device
  memory, `HostScratchSource` serves host memory for a host engine. The engine owns one pool
  and the recorder hands it out through `scratch_pool()`.
- `ScratchBuffer` (`engine/scratch.hpp`) is the lease. The body hands it the events of the
  kernels that use it through `return_after`. The block goes back to the shelf when the last copy
  of the handle is destroyed, and is lent again after those events complete. While a command graph
  records the body, the task keeps the block instead until the graph drops it
  ([Bodies a command graph records](ENGINE_AND_RECORDER.md#bodies-a-command-graph-records)).
- Blocks are pooled in six size classes from 128 to 4096 bytes, at most 64 idle blocks per class
  and device. A larger block is kept idle after its lease while the device's idle large blocks
  stay within 256 MiB and 32 blocks, and lent to a request it holds without being twice as big.
  `ScratchPool::trim()` frees the idle blocks.
- `OperandSet::scratch(buffer)` declares the lease as a written region of the task and retains
  its storage.

Under `ForceReference` the reduction seams and `Internal::lease_blas_scratch` lease nothing:
a host fold stages no partials.
