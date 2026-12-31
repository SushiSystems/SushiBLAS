# Tests of engine

The tests of the `engine` module, built into `sushiblas_engine_test_objects` and linked
into `sushiblas_engine_tests` by `sushiblas_add_test_program()` in `cmake/SushiBLASTests.cmake`. The source comments state
what a test checks; a section below holds why a test is written the way it is.
[`tests/README.md`](../../README.md) holds the reasoning the tests share, and
`modules/engine/engine_fixture/README.md` describes the fixture.

| File | Tests |
| --- | --- |
| `test_dispatch.cpp` | Tests the element domains, the dtype switch and the task parameters of the dispatch seam |
| `test_engine/test_engine_contract.cpp` | Tests that a host engine and an engine on a runtime keep the Engine contract, and what only a host engine refuses |
| `test_engine/test_product_precision.cpp` | Tests that an Engine keeps every bit of a factor until it is told that it may round |
| `test_engine/test_reduce_plans.cpp` | Tests the plan-taking forms of Reduce::reduce and Reduce::reduce_indexed |
| `test_engine/test_runtime_shapes.cpp` | Tests create_tensor and reshape with dimensions held in a std::vector |
| `test_engine/test_tensor_const_access.cpp` | Tests that Tensor's const and non-const data accessors return matching pointers |
| `test_engine/test_tensor_factory.cpp` | Tests TensorFactory and Engine::create_tensor: the shape and strides each overload gives and the device-index refusal |
| `test_engine/test_tensor_view.cpp` | Tests that a tensor view's offset and strides lead to the elements it occupies, on a host engine |
| `test_late_count_hold.cpp` | Tests that a late count's token holds every storage and dies at release |
| `test_kernel_pair_dispatcher.cpp` | Tests that the dispatcher picks the reference body under ForceReference only |
| `test_operand_check.cpp` | Tests the operand checks as rows on host tensors, the size of a narrowed functor, the Tensor constructor and transpose guards, the device dtype rows and the storage rule of an operation that binds its operands |
| `test_operand_binding.cpp` | Tests that `operand_address()` finds the address of a bound operand from its slot and offset through the runtime's `BoundOperands`, reads an absent operand as null and refuses a slot, offset or element type the view refuses |
| `test_operand_set.cpp` | Tests the regions an OperandSet declares, the bytes of an operand touched in part, the storages it keeps alive, its merge and the operands it binds |
| `test_part_binding.cpp` | Tests that an operand's slot and element offset read back at the widths they were packed in, and that an operand between two elements or a slot wider than its field marks the pack unfit |
| `test_part_kernel.cpp` | Tests that `part_operation` names one operation per kernel of an operation and one per operation of a kernel |
| `test_part_kernel_table.cpp` | Tests that `PartKernelTable` keeps the first kernel added under an operation, runs a part through it on the queue it is given, and refuses a part of an operation with none |
| `test_operand_part.cpp` | Tests that an operand part reads back its element type, operands and arguments, that an operand past slot 255 does not fit, and that the split keeps its brick and names the body's kernel |
| `test_part_parameters.cpp` | Tests that packed fields read back in order and that a value wider than its field, a negative count or a 513th bit marks the pack unfit |
| `test_operation_options.cpp` | Tests that OperationOptions names a node and states no determinism class unless told to, and the record-time check every family shares |
| `test_profile_hooks.cpp` | Tests that the profiling hooks, the recording and the three scratch shelf zones, run their body once, under their lock, and let an exception out |
| `test_scratch.cpp` | Tests the lease a ScratchBuffer holds: its bytes, its region, its copies and its return |
| `test_host_scratch_source.cpp` | Tests what HostScratchSource counts served and released, and the memory it serves |
| `test_engine_log_category.cpp` | Checks at compile time that the log category names its module and the SushiBLAS project; no test runner lists it |
| `test_graph_task_sink.cpp` | Tests that GraphTaskSink adds one node to its recorder for each task, and that a task that bound operands reads the pointers the runtime bound; a graph sink states splits only with a table, a split task recorded through a sink with a part kernel table adds its kernel to the table, a Fold split adds its fold kernel too, and a Fold split without one adds nothing. A body that promises fixed work is replayed; one that promises nothing, or runs under `ForceReference`, is called at each run |
| `test_host_task_sink.cpp` | Tests the parts of HostTaskSink that the TaskSink contract leaves out, among them the bound operands its runs receive and that it states no split |
| `test_host_graph_sink.cpp` | Tests that HostGraphSink admits every mode, states no split and keeps the name, cost and origin of a late-count node without calling its record |
| `test_host_late_count_keeper.cpp` | Tests that HostLateCountKeeper lends an empty late count and counts the owners it keeps |
| `test_task_cost.cpp` | Tests the access and the cost a recorded node states for an operation, a shape and its operands, including the bytes read and written and the kind of work |
| `test_task_sink.cpp` | Tests that the host and graph adapters of TaskSink keep the TaskSink contract |
| `test_tensor_profile.cpp` | Tests that profile_of() gives a host tensor the host Profile and refuses a tensor with no storage |
| `test_mode_admission.cpp` | Tests that both ModeAdmission adapters keep its contract |
| `test_host_mode_admission.cpp` | Tests that the host adapter admits no mode that needs a SYCL queue |
| `test_runtime_mode_admission.cpp` | Tests that the runtime adapter admits the modes that run the SYCL kernel |
| `compile_late_count_keeper.cpp` | Checks at compile time that the runtime hold and the host keeper are adapters of LateCountKeeper; no test runner lists it |
| `compile_pair_run.cpp` | Checks at compile time that a TaskSink body takes a PairRun; no test runner lists it |
| `compile_kernel_run.cpp` | Checks at compile time that a KernelSink body takes a KernelRun; no test runner lists it |
| `compile_execution_mode.cpp` | Checks at compile time that `execution_mode.hpp` alone declares the three execution modes; no test runner lists it |
| `compile_rng_stream.cpp` | Checks at compile time that `rng_stream.hpp` alone declares the stream and its position, and that a stream is neither copied nor moved; no test runner lists it |
| `compile_task_handle.cpp` | Checks at compile time that `task_handle.hpp` alone builds the handle of no task as a constant; no test runner lists it |
| `compile_task_recorder.cpp` | Checks at compile time that `task_recorder.hpp` alone declares the recorder and that it is not copied; no test runner lists it |
| `test_kernel_sink.cpp` | Tests KernelSink on the graph adapter: one node per kernel, a body built with the profile and the operand address of the device it runs on, and an operand kept allocated until the node goes |
| `test_late_count_sink.cpp` | Tests the LateCountSink contract on the graph adapter: one node per late record, and a refused record names the task |
| `test_runtime_scratch_source.cpp` | Tests what RuntimeScratchSource serves beyond the BlockSource contract |
| `test_scratch_block_source.cpp` | Tests that the host and runtime adapters of ScratchBlockSource keep the BlockSource contract, and what the host adapter counts |
| `test_scratch_block.cpp` | Tests the state a scratch block starts in |
| `test_scratch_large_idle.cpp` | Tests the idle scratch blocks above the size classes: which block a request is lent, and the ceilings of bytes and blocks |
| `test_scratch_pool.cpp` | Tests that a ScratchPool keeps returned blocks idle, reuses them and trims them |
| `test_host_node_buffer_source.cpp` | Tests that HostNodeBufferSource allocates host buffers that hold the request and refuses zero bytes |
| `test_runtime_node_buffer_source.cpp` | Tests that RuntimeNodeBufferSource allocates shared memory that holds the request |
| `compile_node_buffer_source.cpp` | Checks at compile time that `node_buffer_source.hpp` alone declares an abstract port that is not copied; no test runner lists it |
| `test_scratch_shelf.cpp` | Tests the shelf of idle device scratch blocks and its size classes |
| `test_recorded_scratch.cpp` | Tests that the recordings of one body share their blocks, give them back at its end and stop at the device's ceiling |
| `test_scratch_recorded_hold.cpp` | Tests the count of scratch the recordings of one device keep and its ceiling |
| `test_shelf_scratch_lending.cpp` | Tests that `ShelfScratchLending` leases from its pool's shelf and that the lease of a recorded body stays with its task |
| `test_task.cpp` | Tests that a typed task records for an admitted dtype, runs its arm and refuses the rest |
| `test_task_description.cpp` | Tests the defaults of a TaskDescription and the round trip of its parameter slots |
| `test_engine/test_work_sharing.cpp` | Tests that an Engine's work sharing starts Off and keeps what it is set to |
| `test_host_work_sharing_switch.cpp` | Tests that HostWorkSharingSwitch keeps the sharing it is given |
| `test_node_stamp.cpp` | Tests that a default NodeStamp names no origin and no placement |
| `test_placement_label.cpp` | Tests that a PlacementLabel keeps its name and compares by it |
| `test_profile_plans.cpp` | Tests that ProfilePlans keeps one plan per device Profile |
| `test_scratch_block_return.cpp` | Tests that a lent scratch block returns through ScratchBlockReturn alone |
| `test_scratch_event_state.cpp` | Tests how the scratch shelf reads and waits on the work on a block |
| `test_scratch_lease_counters.cpp` | Tests that ScratchLeaseCounters counts each kind of lease on its own |
| `test_scratch_lender.cpp` | Tests that a lease a task body takes returns to the pool once its event completes |
| `test_scratch_lending.cpp` | Tests that a ScratchLending adapter leases through the port |
| `test_scratch_pending_returns.cpp` | Tests that ScratchPendingReturns holds, recovers and drains returned scratch blocks |
| `test_scratch_work_watcher.cpp` | Tests that a ScratchWorkWatcher is used through its port |
| `test_sycl_work_watcher.cpp` | Tests that SyclWorkWatcher reads and waits on SYCL events |
| `test_task_recorder.cpp` | Tests the placed scopes of TaskRecorder, its kernels without a kernel sink, whether it expects a command graph and its identity |
| `test_work_sharing.cpp` | Tests that a value-initialised WorkSharing is Off |
| `test_work_sharing_switch.cpp` | Tests that a sharing applied through the WorkSharingSwitch port reaches its adapter |

## test_engine/test_tensor_view.cpp

The file asks whether a view's metadata describes the memory it occupies. The question it asks
of `slice` is not "are the values right": a slice does not move anything, so there is nothing
to get right in that sense. It is "do the strides the view reports lead to its elements".
`slice` once answered no for every `dim > 0`, because it rebuilt the view through the
shape-derived Tensor constructor, which lays contiguous strides out afresh from the new shape.
For `dim == 0` that coincides with the truth; for an inner axis it describes a compacted tensor
that does not exist. Nothing in the tree called it that way, so nothing caught it.

Each test therefore addresses the view's elements through its own reported strides and checks
what it finds against the value the parent put there. That is the only formulation that fails
when the strides are wrong, and it is what a downstream kernel would do.

`Small_TensorViewSlice` has one row per axis of a row-major matrix, a column-major matrix and a
rank-3 tensor, all on a host engine. Each row asserts the parent's strides against the literal
values its layout gives ({4, 1}, {1, 4}, {20, 5, 1}) before it checks the view, so the oracle
is not the code under test. dim 0 always worked; dim 1 is the case that reported contiguous
strides for non-contiguous memory. In column-major the strides run the other way and a dim-0
slice is the non-contiguous one. The rank-3 rows add an axis that is neither the outermost nor
the innermost, which a two-dimensional test cannot distinguish.

`ReshapeRefusesAnInnerAxisSlice`: a slice keeps its parent's strides, so it reports
non-contiguous whenever narrowing an inner axis leaves gaps. `reshape`, which requires
contiguity, refuses it and does not produce a second wrong view. That an outer-axis slice stays
contiguous is held by `tests/data/tensor/test_tensor/test_tensor.cpp`.

`Small_TensorViewIdentity`: a whole-axis slice changes nothing, so it must leave a tensor
that compares equal to its parent in offset, strides and shape, one row per axis.

`Small_TensorViewRegion`: `region()` is what SushiRuntime's dependency tracker orders on, so it
has to cover every byte the view can reach, not merely as many bytes as the view has elements.
For the inner-axis slice those are different numbers (8 elements over a span of 14, a region of
56 bytes from byte 4), and the smaller one would leave the tail of the view unguarded. The
contiguous row is the control: `element_span` and `num_elements` agree there, which is why the
distinction went unnoticed for so long.

`TransposeSpansItsWholeMatrix`: a transpose swaps strides without moving data, so it spans its
whole matrix, and it always did, which makes it a useful control on `element_span`.

The stride-explicit constructor tests: the stride-explicit constructor is the seam `slice` now
goes through, so its guards are the last thing between a mis-described view and a kernel
reading past the end of an allocation. A coherent set of strides is kept, a negative stride is
refused, and so is a span past the capacity: 4 rows at a stride of 64 reach element 195 of a
16-element allocation. The element count alone (16) would have fitted, which is why the
capacity check has to be asked in terms of the span.
