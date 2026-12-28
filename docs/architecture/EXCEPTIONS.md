# 11. Exceptions and statuses

SushiBLAS reports a failure through one of four channels, and which one depends on when the
failure is found:

| When | Channel | What reports through it |
| --- | --- | --- |
| Record time and creation | An exception | A wrong operand, flag or scalar; a mode or a device that cannot run the operation; a tensor, storage or scratch block that cannot be made; a recording the runtime refuses |
| Run time | `SushiRuntime::Result<SushiRuntime::RunReport>` | `Graph::run()` of the caller's graph: a graph that does not compile, a task that fails, a device fault, a run refused because another is in flight |
| A graph primitive | `SushiRuntime::Result<void>` | `reduce`, `segmented_reduce`, `prefix_scan`, `counting_sort`: a broken recording precondition as `ErrorCode::InvalidGraph`, a scratch block that cannot be allocated as `AllocationFailed`, or the recorder's first refusal since its `clear()` |
| A file operation | `IOStatus` | `IO::save`, `load`, `save_bin`, `load_bin`, `save_npy`, `load_npy`: a file defect or a mismatch |

No exception leaves `Graph::run()`, a graph primitive or the SushiRuntime calls below them.
`SB_ASSERT` is none of the four: it logs and aborts in a build without `NDEBUG`, and is for a
defect inside the library, such as an allocation the runtime returned off the storage alignment.

## Record time throws

A record call throws before any task reaches the graph, so the failure names the line that asked
for the operation. Three types cover the library:

| Type | Base | Thrown when |
| --- | --- | --- |
| `std::invalid_argument` | `std::logic_error` | An operand, flag, scalar or parameter is wrong: missing storage, a dtype, rank, shape, layout, stride or length mismatch, a dtype outside the operation's domain, a flag outside its enumeration, a complex scalar for a real tensor, a bad window geometry |
| `SushiBLAS::UnsupportedExecution` | `std::invalid_argument` | The operands are right and the operation cannot run under this mode or on this device: a device-only operand under `ForceReference`, FLOAT64 or COMPLEX64 storage on a device without `fp64`, HALF storage on a device without `fp16`, `poisson` on a device without `fp64`, `Storage::queue()` on a host storage |
| `std::runtime_error` | `std::exception` | Creation: a `Tensor` or `Storage` rule (rank above 6, a negative dimension, an overflowing size, a failed allocation, an empty or misaligned borrowed buffer, a view past its storage), `TensorFactory::create`, `SparseBuilder` and `Sparse::assemble_csr`, a scratch allocation. A recording the runtime's recorder refuses |

`UnsupportedExecution` (`core/errors.hpp`) derives from `std::invalid_argument`, so a handler
written for the base still catches it, and a caller that wants the two apart lists it first:

```cpp
template<typename Call>
[[nodiscard]] Outcome outcome_of(const Call& call)
{
    try
    {
        call();
    }
    catch (const UnsupportedExecution&)
    {
        return Outcome::UnsupportedExecution;
    }
    catch (const std::invalid_argument&)
    {
        return Outcome::InvalidArgument;
    }

    return Outcome::Returned;
}
```

Source: `tests/library/umbrella/test_SushiBLAS/test_unsupported_execution.cpp`

`Outcome` is an enumeration of the test. The first handler takes a refusal by mode or device, the second a wrong
operand, flag or scalar.

Where each type comes from:

- The operand checks of `engine/operand_check.hpp` (`require_storage`, `require_dtype`,
  `require_same_shape`, `require_same_layout`, `require_same_element_count`,
  `require_min_elements`, `require_contiguous`, `require_rank`, `require_scalar`,
  `require_extent`, `require_operand`) throw `std::invalid_argument` with a message of the form
  `<op>: operand '<name>' <rule>`. `require_device_dtype` throws `UnsupportedExecution`.
- `Dispatch::require_domain` and `set_task_params` throw `std::invalid_argument`.
- `TaskRecorder::require_host_reachable`, which every record call makes under `ForceReference`,
  throws `UnsupportedExecution`.
- `TaskRecorder::record_pair` and `record_kernel` throw `std::runtime_error` when the runtime's
  recorder refuses the task, with the message
  `<name>: the runtime refused the recording: <the runtime's message>`.
  The refusal stays in the recorder, so the next `Graph::run()` of that graph returns it unless
  the graph is cleared first.
- `Storage` throws `std::runtime_error` when `Runtime::buffer` returns an error, with the message
  `Allocation failed for <n> bytes: <the runtime's message>`.
- `SB_THROW_IF` (`core/logger.hpp`) throws `std::runtime_error`. It ends every dtype switch, so a
  dtype that slipped past the record-time check cannot fall through to nothing.
- `IO` throws `std::invalid_argument` for an operand rule (a strided tensor, a dtype or byte-count
  mismatch). A file does not throw: the six file operations return an `IOStatus`. `IO` runs no graph:
  it reads and writes what the storage holds when it is called, so the caller runs the graph that
  writes a tensor before reading it.

The checks of `engine/operand_check.hpp` and `require_domain` log at error level before they throw.
`SB_THROW_IF`, a `set_mode` the sink refuses and a recording the runtime refuses leave the record to
the code that catches. A record call that throws leaves the tasks recorded before it on the caller's
graph; `graph.clear()` drops them.

## A run returns a `Result`

The operations record into a graph the caller owns, and the caller runs it. `Graph::run()`
returns a `SushiRuntime::Result<SushiRuntime::RunReport>`: the report, or a
`SushiRuntime::Error` with an `ErrorCode` and a message. A caller with no way to go on writes
`graph.run().value();`, which stops the process on an error. A caller that goes on tests the
result, as the example of a run that fails does:

```cpp
    const SushiRuntime::Result<SushiRuntime::RunReport> failed = graph.run();
    if (failed)
    {
        std::cerr << "run: the run succeeded, and the task was meant to fail it\n";
        return 1;
    }

    const SushiRuntime::Error& error = failed.error();
    std::cout << "run: " << SushiRuntime::to_string(error.code) << ": " << error.message
              << "\n";
```

Source: `applications/examples/run_failure_demo.cpp`

The task that program records throws from its body, and the run returns `KernelFailed` with the
body's sentence. A failed run leaves its nodes on the graph; the caller clears it with
`graph.clear()`, and the next operation records and runs.

The code says which kind of failure it was. SushiRuntime makes the mapping, in
`task_scheduler.cpp`, `chain_run.cpp` and its two `error_translation.hpp` headers:

| What failed | `ErrorCode` |
| --- | --- |
| A task body threw, on the host or while it submitted its kernels. A reference kernel that throws under `ForceReference` is one of these | `KernelFailed`; `AllocationFailed` when the object is a `std::bad_alloc` |
| The device reported an error as a `sycl::exception`, at submission, while the scheduler polled the task's event, or at the final wait | `KernelFailed`; `AllocationFailed` when its `sycl::errc` is `memory_allocation` |
| A worker's result went only partly into a buffer the task also reads, on a runtime with a cluster | `DeviceLost`, which no other failure of a run gives |
| The scheduler could not place a node on a device when it dispatched it | `InvalidGraph` |
| The graph did not compile | `CompileFailed`, or `InvalidGraph` for a graph the compiler names as unrunnable |
| Another run was in flight on the runtime | `InvalidState` |
| The owner of a borrowed buffer let it go before the run | `DanglingResource` |
| A recording the runtime refused earlier | The code of that refusal, which the recorder kept |

For a failure of one task the message starts with the task: `node '<name>' (registration index
<n>) failed: `, followed by the text of what was thrown. The name is the `name` of the task's
`TaskDescription`.

## A graph primitive returns a `Result`

The four primitives of `graph_primitives` record nodes on a `SushiRuntime::Recorder` and return
`SushiRuntime::Result<void>`. An argument that breaks a recording precondition, such as an
operand window that does not fit its buffer or options that name nothing, returns `ErrorCode::InvalidGraph`, names the operand
and records nothing, and a scratch block the recorder cannot allocate
returns `ErrorCode::AllocationFailed`. Otherwise the primitive returns what the recorder holds
once its nodes are recorded: success, or the first recording the recorder refused since its
`clear()`, which may be older than the call.

## File operations return a status

`IO::save`, `load`, `save_bin`, `load_bin`, `save_npy` and `load_npy` are `[[nodiscard]]` and
return an `IOStatus` (`io/io_status.hpp`). A missing or damaged file is a failure outside the
program, so the caller is handed a value to branch on. The reason is logged once, at error
level, where the failure is found.

| Status | Returned when |
| --- | --- |
| `Ok` | The file was written or loaded whole |
| `FileUnreadable` | The file could not be opened, measured or read; after a failed read the tensor holds a partial load |
| `FileUnwritable` | The file could not be opened, written or closed; the partial file is removed |
| `MalformedFile` | The magic, the format version or the header breaks the format |
| `Truncated` | The file ends before the bytes its header or the tensor calls for; the tensor is unchanged |
| `ShapeMismatch` | The file's rank or a dimension differs from the tensor's |
| `DtypeMismatch` | The file's element type differs from the tensor's |
| `LayoutMismatch` | The file's memory order differs from the tensor's layout |
