# 3. Execution modes

`ExecutionMode` (`engine/execution_mode.hpp`) has three enumerators, and `TaskRecorder::set_mode` sets
the mode of every operation it records from then on. `Engine::set_mode` sets the mode a recorder
built from the engine afterwards starts with.

| Mode | What a task recorded under it runs |
| --- | --- |
| `Auto` | The library's choice, which is the SYCL kernel. The default. |
| `ForceSYCL` | The SYCL kernel. |
| `ForceReference` | The reference path, on the host thread that executes the task. |

`set_mode` throws `UnsupportedExecution` for a mode it refuses, and the mode stays. An engine on a
runtime and its recorders accept all three; a host engine, and a recorder on a host sink, accept
`ForceReference` only. No thread may be recording on the recorder while
`TaskRecorder::set_mode` is called.

**The mode belongs to the task.** `TaskRecorder::record_pair` stores the recorder's mode in the task
at the moment of the call, and the task builds its `KernelPairDispatcher` from that mode when it
runs. `record_kernel` chooses at the same moment: a pair under `ForceReference`, and the SYCL kernel
as a command group under any other mode. Changing the mode afterwards changes later record calls
only, so one graph can hold tasks of different modes:

```cpp
set_mode(ExecutionMode::ForceSYCL);
SushiBLAS::BLASOps(recorder()).gemm(A, B, C_actual, c.trans_a, c.trans_b,
                                    c.alpha, c.beta);
recording->run().value();

set_mode(ExecutionMode::ForceReference);
SushiBLAS::BLASOps(recorder()).gemm(A, B, C_expected, c.trans_a, c.trans_b,
                                    c.alpha, c.beta);
recording->run().value();
```

Source: `tests/operations/blas/test_blas/test_gemm.cpp`

`set_mode()` is the test fixture's: it sets the mode of the engine and of the fixture's recorder, and `recording` is the fixture's graph. This is how the tests compare the two paths of an operation: the same call under each mode into
two tensors, then a comparison of the tensors. The test runs the graph between the two calls; the
two tasks could also wait in one graph.

`KernelPairDispatcher::run(deps, reference_fn, sycl_fn)` is the single mode switch. Under
`ForceReference` it waits on the dependency events, calls `reference_fn` on the calling thread
and returns an empty event. Otherwise it returns `sycl_fn(q, deps)` on the queue the dispatcher
holds.

**Every family has a reference path**, and what that path is differs by family:

| Family | The reference path | Shared with the SYCL path |
| --- | --- | --- |
| Dense BLAS, sparse, spatial, row index, signal, blend | A reference kernel in the `reference/` folder of the family's kernel module, written separately from the SYCL kernel | The record-time checks; for the last three also the index functions of the module, such as `is_in_range` |
| Elementwise, non-linear, logic | `Serial::map` or `Serial::zip_inplace` (`reference/serial_1d.hpp`): one loop in index order over the operation's functor | The functor, its narrowed scalars, its declared read pointers, the record-time checks |
| Broadcast, per-index tasks | Two nested loops over the matrix, or `Serial::indexed` over the indices, that call the operation's functor | The functor, its narrowed scalars, its declared read pointers, the record-time checks |
| Reductions | `Serial::reduce`, `reduce_indexed` or `reduce_axis` (`reference/serial_reduce.hpp`): one fold in index order | The transform and finalize functors, and the accumulator class of every fold that is not a sum |
| Random | The same counter and transform in a loop over the blocks (`Kernels::Reference::Random::fill`), through `Dispatch::RandomFill` | Philox, the mapping from words to draws, the `{seed, offset}` reservation |

For every row after the first the two paths differ in the loop and, where the functor calls a math
builtin, in the math library. A disagreement between the modes there points at a launch, indexing
or chunking error, a race between work-items, a dropped dependency, or two math libraries rounding
differently. It does not point at the formula: if the functor of `silu_backward` is wrong, both
paths compute the same wrong number and agree. For those families the reference path is a second
execution of one formula, and only the kernel pairs of the first row are two derivations.

A sum is the one fold whose accumulator also differs: the host folds it in
`Kernels::ReferenceSum` (`double`, compensated for FLOAT64), the device in `Reduce::CompensatedSum`
over the element's accumulation type. The two therefore add in different orders and types and are
not expected to agree to the bit.

**`ForceReference` needs host-reachable operands.** A reference path dereferences its operands
on the host, which `Residency::Device` storage does not allow. `OperandSet` notes a device-only
operand as it is declared, and `TaskRecorder::require_host_reachable` throws
`UnsupportedExecution` at record time, before any task or scratch exists. A tensor an epilogue or
a functor declares through `reads` is part of the same operand set and is refused the same way.
