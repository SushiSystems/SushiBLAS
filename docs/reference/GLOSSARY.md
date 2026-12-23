# Glossary

The words this repository's documents use. Symbols are spelled as the code spells them.

| Word | Meaning |
| --- | --- |
| Engine | The composition root a caller holds. It owns the scratch pool, tensor factory and random stream of a process and holds the execution mode; it holds no graph and names no operation family (`modules/engine/engine/include/SushiBLAS/engine/engine.hpp`) |
| View | A class that holds one operation family, such as `BLASOps`, `SparseOps` or `ReductionOps`. A caller builds it from a `TaskRecorder` and calls the operations on it |
| Runtime | `SushiRuntime::Runtime`, the object a program creates first. An `Engine`, a `TensorFactory` and a `Storage` are each built on one, and it must outlive the engine |
| Result | `SushiRuntime::Result<T>`: a value, or a `SushiRuntime::Error` with an `ErrorCode` and a message. `Graph::run()` returns a `Result<RunReport>` and the graph primitives return `Result<void>` |
| Task recorder | `TaskRecorder`, through which every tensor operation records its task. It records on the `SushiRuntime::Recorder` it was given, under the execution mode it holds, one call at a time, and returns a task handle (`engine/task_recorder.hpp`) |
| Task description | `TaskDescription`, the name, the `SushiRuntime::OperationID` and the eight parameter slots of one recorded task (`engine/task_description.hpp`) |
| Task handle | `TaskHandle`, the value a record call returns: it identifies the task by its recorder and sequence number, or names no task (`engine/task_handle.hpp`) |
| Operand set | `OperandSet`, the tensors one task reads and writes. It gives the graph their regions and keeps their storage allocated for as long as the recorded task lives (`engine/operand_set.hpp`) |
| Tensor factory | `TensorFactory`, which allocates the storage of a new tensor; `Engine::create_tensor` forwards to it (`tensor/tensor_factory.hpp`) |
| Scratch pool | `ScratchPool`, the engine's pool of device blocks: small ones in six size classes up to 4 KiB, and larger ones kept idle within a bound; a `ScratchBuffer` leases one for a task (`engine/scratch_pool.hpp`) |
| Tensor | Shape, stride, rank, dtype and layout metadata over a `Storage`. `transpose()`, `reshape()` and `slice()` return new views over the same storage |
| Storage | A ref-counted SushiRuntime USM allocation, aligned to 128 bytes, that one or more tensors view |
| Task graph | A `SushiRuntime::Graph`. An operation call records one task on it through the task recorder; the program that owns the graph runs it with `graph.run()` |
| Record time | The moment an operation call adds its task to the graph, before anything runs. Input checks throw here |
| Dtype | A member of `Core::DataType`: `Half`, `Float32`, `Float64`, `Complex32`, `Complex64`, `Int32`, `Int64`, `UInt32`, numbered 0 to 7. The numbers are a file-format contract and a new type is appended |
| Domain | `Dispatch::Domain`, the dtype families an operation admits: `Real`, `Complex`, `Integral` and their unions |
| Layout | `Core::Layout`, `RowMajor` or `ColumnMajor`; how a matrix operand is addressed |
| Reference kernel | The plain C++ implementation of an operation, in the `reference/` folder of its family's kernel module under `modules/kernels/`. The BLAS, sparse, spatial, row index, signal and blend families have one per operation |
| Reference path | What runs on the host under `ForceReference`: the reference kernel where an operation has one, and for the elementwise, nonlinear, logic, broadcast, reduction and random families and the per-index tasks a serial loop over the same functor, fold or Philox counters as the SYCL kernel |
| SYCL kernel | The device implementation of an operation, in the `sycl/` folder of its family's kernel module under `modules/kernels/` |
| Execution mode | `ExecutionMode`: `Auto` and `ForceSYCL` run the SYCL kernel, `ForceReference` runs the reference path on the host. A task keeps the mode its recorder held when it was recorded |
| Dispatch helper | `Internal::execute_typed_task` in `engine/task.hpp` records a task through the recorder and switches on the dtype; `KernelPairDispatcher` runs the reference or the SYCL kernel of a pair by the recorded mode |
| Dispatch seam | The public `SushiBLAS::Dispatch` functions that take a recorder and a caller-written functor and record it as one task, such as `execute_binary` and `execute_gemm` |
| Declared read | A tensor a caller's functor reads at execution time, named through `Dispatch::bind_reads` so the graph orders the task after its writers and keeps the storage (`functor_map/read_binding.hpp`) |
| Epilogue | A functor GEMM applies to each output element just before the store; it receives the value, the row and the column |
| Launch shape | How a kernel maps work onto the device: per element (`launch_1d.hpp`), a whole-tensor fold (`reduce_1d.hpp`) or a segmented fold (`reduce_axis.hpp`) |
| Segment | The run of elements an axis reduction folds into one output element |
| Accumulation policy | A type such as `Reduce::CompensatedSum` or `Reduce::NaNPropagatingMax` that states how a fold combines values |
| Conjugation policy | `Kernels::Unconjugated` or `Kernels::Conjugated`, the template argument that makes one kernel serve a symmetric routine and its Hermitian sibling (`modules/kernels/blas_seam_kernels/include/SushiBLAS/blas_seam_kernels/conjugation.hpp`) |
| Operand access | `Kernels::OperandAccess`: the row step, the column step and the conjugation with which a kernel reads element (row, col) of op(X), resolved on the host from the layout and the `Transpose` flag |
| BLAS flag | `Transpose`, `Uplo`, `Diag` or `Side`, the enumerations a BLAS call takes in place of a bool; they carry the CBLAS numbers, so a value-initialised flag is invalid (`core/blas_types.hpp`) |
| `BLASScalar` | The type of alpha and beta in a BLAS call: a real or a complex value, built from `double` or `std::complex<double>` |
| Band storage | The CBLAS layout of a band matrix: only the `kl` sub-diagonals and `ku` super-diagonals, in a rank-2 tensor whose leading dimension is at least `kl + ku + 1`; `gbmv`, `sbmv`, `hbmv`, `tbmv` and `tbsv` read it |
| Packed storage | One triangle of a matrix of order n in a rank-1 tensor of `n * (n + 1) / 2` elements; `spmv`, `hpmv`, `tpmv`, `tpsv` and the `spr` and `hpr` updates read it. Not the packed panels below |
| Packed product | The CPU path of GEMM, SYRK and SYMM: it blocks over the three dimensions, copies the A and B panels into contiguous scratch and runs a fixed register-block micro-kernel |
| CSR | Compressed sparse row: row offsets, column indices and values, the three tensors a `SparseMatrix` holds |
| Windowed product | `window_dot`: for each output position, the sum over a window of input times weight, one group per channel over NHWC; a depthwise convolution |
| Device profile | `Device::Profile`, the facts about a device that a kernel dispatches on, probed once per device (`launch/device_policy.hpp`) |
| Register block | The block of accumulators one GEMM work-item keeps in registers. Its edges are powers of two, at most 8, and it is the largest that fits the byte budget of the tile the kernel runs: for `float`, 8x8 in the balanced tile and 4x4 in the dense one |
| Tile | The block of an operand a GEMM work-group stages in local memory |
| AOT target | A device target compiled ahead of time through `SB_SYCL_TARGETS`, as opposed to SPIR-V compiled by the runtime |
| Adapter | The one module of a consumer that includes SushiBLAS headers and hands the rest of the program its own types; see [the stability section of the integration guide](../guides/INTEGRATION.md#stability) |
| Quarantine | The methods of `LinalgOps` that are declared and not defined: `inv`, `qr`, `svd`, `eigh`, `eig`, `det` and `solve` |
| Size | The one CTest label of a test, `small`, `medium` or `large`, which sets its timeout and the CI stages that run it; `sb test` runs `small` and `medium` |
| Package test | `sb test --package`: installs the package and builds and runs `tests/package/` against it |
| Sibling checkout | A SushiRuntime checkout in the folder beside this repository, `../sushiruntime` |
| Workspace | A SushiStack folder that holds several module checkouts and one `dependencies/` tree |
| `hub` | SushiStack's CLI; it provisions the toolchains and libraries of a workspace |
| `sb` | This repository's CLI, also installed as `sushiblas`; see `cli/README.md` |
| Dependency fragment | `cli/sushistack.deps.toml`, where this module declares what `sb setup` and `hub install` provision for it |
| D1 | The decision that moved `LinalgOps` and `TransformsOps` out of the `Engine` facade into the quarantine. It is recorded in `sushiai/docs/design/ROADMAP.md` |
| D3 | The resolution of the SushiRuntime dependency in `cmake/Runtime.cmake`: `find_package(SushiRuntime CONFIG REQUIRED)` on the package the CLI built or reused |
| SB-0 to SB-12 | Numbered slices of the SushiBLAS build-out, used in commit subjects and in older documents. SB-6 is the packaging slice. The numbering comes from `sushiai/docs/design/ROADMAP.md` |
| Cost | `Cost`, what a recorded task states about its work: floating-point operations, bytes and the dtype class they are judged in, or the reason it states none (`cost/cost.hpp`) |
| Cost table | One row for every operation id the library records, and `cost_of`, which applies the rule of a shape family to a row (`cost/cost_table.hpp`) |
| Cost shape | The extents an operation states for its cost, as one of seven structs: GEMM, convolution, elementwise, reduction, window, transform and copy (`cost/cost_shape.hpp`) |
| Ceilings file | `<device>.ceilings.json`, what one device reached when it was measured: compute per dtype, bandwidth and launch floor. [The format](CEILINGS_FORMAT.md) |
| Submitted events | `Device::SubmittedEvents`, the events of every kernel a task body submitted; the recorder hands them to the runtime so the span covers the whole body (`launch/submitted_events.hpp`) |
| Origin | A label `TaskRecorder::origin` keeps open: every node recorded while its scope lives carries it, and the spans of those nodes name it |

## Design topics

A topic is a module or a subject that spans modules, and it has one design document.
The list is generated in `docs/design/README.md`.

**GPU_VALIDATION**: Several changes in this repository and in SushiAI were made for a GPU, justified by argument and by arithmetic, and checked only as far as a CPU can check them. See [the design](../design/GPU_VALIDATION/README.md).

**KERNEL_THROUGHPUT**: How the shared kernel bricks fill the device, so that a routine built on one runs near the bound its memory traffic sets. See [the design](../design/KERNEL_THROUGHPUT/README.md).

**LAYERED_EXECUTION**: SushiBLAS's share of the stack's layered execution: the library becomes the one door to computation for SushiAI and SushiEngine, records only into the graph its caller owns, offers a.... See [the design](../design/LAYERED_EXECUTION/README.md).

**MODULE_SPLIT**: SushiBLAS was laid out as one module: include/SushiBLAS/ and source/ under the root, one CMake target, one test program. See [the design](../design/MODULE_SPLIT/README.md).

**PROFILING**: What SushiBLAS tells SushiProfiler about its work, and where it logs a decision it took. See [the design](../design/PROFILING/README.md).

**PUBLIC_SEAM**: Three properties of the public interface depart from the house C++ style: SYCL types in the interface, exceptions where the style asks for statuses, and kernel headers that are installed. See [the design](../design/PUBLIC_SEAM/README.md).

**BUILD_THROUGHPUT**: Compile-once kernel instantiation, private shared-library device links, SushiBuild adoption, shared PCH and host test unity batching. See [the design](../design/BUILD_THROUGHPUT/README.md).
