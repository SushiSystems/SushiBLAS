# benchmark_harness

The helpers every benchmark program shares: the size arguments, the environment lines, the fill
of an input, the timing loop and the table a program prints. The module is internal and
benchmark-only: its headers are not installed, and it is added only when `SB_BUILD_BENCHMARKS`
is on.

It depends on `core`, `launch`, `tensor`, `engine`, `io`, `recording_graph`, `blas`, `profile` and `profiling`. Its header is included as
`<SushiBLAS/benchmark_harness/benchmark_harness.hpp>`.

| File | Declares |
| --- | --- |
| `benchmark_harness.hpp` | The argument, environment, fill, timing and table helpers the benchmarks share |
| `build_configuration.hpp` | `build_configuration_name`, `release` or `debug` |
| `device_array.hpp` | `DeviceArray`, one device USM array on a 128-byte boundary, filled with a value and freed with the object |
| `device_identity.hpp` | `DeviceIdentity`, a device's name, selector and facts, and `identify_devices`, those of the machine |
| `device_span_recorder.hpp` | `DeviceSpanRecorder`, the run observer that sums each run's device span, and `run_device_nanoseconds`, the span of one run |
| `device_warmer.hpp` | `DeviceWarmer`, which works a device until it is at its full speed |
| `device_warmth.hpp` | `DeviceWarmth`, the warmer of a program's device while it lives |
| `environment_value.hpp` | `environment_value` and the names of the variables the harness reads |
| `launch_limit.hpp` | `LaunchLimit`, the longest kernel launch a row may be estimated to take |
| `kernel_variant_log.hpp` | `KernelVariantLog`, the variants the kernels of a row chose |
| `kernel_work.hpp` | `state_kernel_work` and `state_product_work`, the work of a row whose body launches a kernel itself |
| `iteration_budget.hpp` | `IterationBudget`, how often a row runs before and while it is timed |
| `product_load.hpp` | `ProductLoad`, the matrix products a device is worked with |
| `profile_session.hpp` | `ProfileSession`, which records a benchmark program under SushiProfiler when `SB_BENCH_PROFILE` names a folder |
| `property_row.hpp` | `PropertyRow`, one measured property of a device |
| `result_row.hpp` | `ResultRow`, one timed row, and `RowWork`, what an iteration of it ran on the device |
| `result_session.hpp` | `ResultSession`, which records a program into a result stream when `SUSHI_BENCH_RESULTS` names a file |
| `result_stream.hpp` | `ResultStream`, the writer of that file, one JSON object to a line |
| `row_filter.hpp` | `RowFilter`, the rows the command line asks for |
| `run_work_recorder.hpp` | `RunWorkRecorder`, the run observer that sums the stated costs and the dispatches of a row |
| `steady_clock.hpp` | `SteadyClock`, the clock the benchmarks time with |

A benchmark program records on a `RecordingGraph` of its own, from
`modules/engine/recording_graph/README.md`: the operation views of the program record through
`graph.recorder()` and `graph.run()` runs what they recorded and leaves the graph empty. The
module has no graph class of its own, because `RecordingGraph` includes no test framework.

## benchmark_harness.hpp

`print_environment` prints the device name, the build configuration (`release` when `NDEBUG` is
defined, `debug` otherwise), the compute units, cache bytes and cache blocking of the device
profile, the default recording mode and the engine's layout. `time_iterations` repeats an operation as
often as an `IterationBudget` says, by the steady clock or another a caller passes, and returns the median and the minimum.
A row runs twice untimed and is then timed 10 times, or fewer, down to 3, once 3 s are spent.
`RowFilter` (`row_filter.hpp`) holds the texts of the `--only=<text>` arguments, which `take_row_filter` takes out of `argv`; a `ResultTable` built with one answers `wants(label)`, which a program asks before it times a row.
`ResultTable` writes to a `std::ostream` (standard output by default) and `run_guarded` reports a thrown
exception to a sink callable (a line on standard error by default). `environment_value` and
`ProfileSession::start_from_environment` take an `EnvironmentLookup` (the process environment by default),
and `ProfileSession::mark` takes the session to mark and returns whether it was given one.
`dtype_name`, `dtype_bytes`, `create_tensor`, `create_host_tensor` and `fill_tensor` cover HALF, FLOAT32, FLOAT64, COMPLEX32 and COMPLEX64; `create_tensor` allocates `Residency::Device` memory so benchmarks run on devices without shared USM, `create_host_tensor` allocates `Residency::Host` for host-written inputs such as RNG positions, and `fill_tensor` writes the value into the real part of a complex element. `skip_rows(op, dtype, reason)` prints a skipped row and writes it to the result stream, and `skip_unsupported(engine, dtype, op)` does so for a dtype the device lacks. `RowTimer` owns the graph of one section and its `time(op, dtype, size, work, work_per_unit, record)` is `measure` and one table row; `prepare(record)` runs a recording once, untimed. `measure(graph, record)` is `time_iterations` over one record call and one `graph.run()`. Each
iteration records on an empty graph, runs it and clears it, so recording, plan compilation and the
run are all inside the time. It does not replay one compiled plan: a graph keeps its nodes and its
plan after a run, and the runtime rebuilds a plan only when the recording changed, so replaying one
recording would time the run alone. The number is the cost of recording and running an operation
once. The environment block prints `record mode:`, the mode a `RecordingGraph` records under unless
a program sets another (`K_DEFAULT_RECORDING_MODE`). The benchmark
section of `tests/README.md` describes the programs that use it.

## A launch that would take too long

Windows resets a GPU whose launch runs past its watchdog, two seconds unless the machine sets another. A program that times a kernel which puts the whole order into one launch asks a `LaunchLimit` first. `estimate_over` launches the kernel at a small order, then at doubling orders, and scales each time by the work of the row. The estimate is returned as soon as it is over the limit, and no larger order is launched. The limit is 500 ms on a GPU and none on a CPU; `--max-launch-ms=<ms>` sets another, and 0 keeps every row.

The estimate is not a bound. Time per unit of work jumps when a matrix leaves a cache: the single-block solve of one vector took 1.2 ms at order 1024 and 165 ms at order 1536 on a Radeon 760M (2026-12-30). The estimate sees such a jump only once an order past it has been launched, which the doubling from 512 does before a row of order 4096.

## A device at full speed

A GPU lowers its clock when a program gives it little to do, and most rows do: they record, wait and run a kernel of some microseconds. On an RTX 3080 Ti the core fell from 1.9 GHz to 780 MHz and the memory clock to about half within seconds, the driver reported over 90 % use there, and about 2 s of steady work passed before the clock rose again. A row timed in that state reads up to twice as slow as its kernel is.

`start_benchmark(runtime, engine, scenario)` prints the environment, starts the sessions below and returns a `DeviceWarmth`, which the program keeps while it times rows. Before each row `time_iterations` asks its `DeviceWarmer` to run a burst of FLOAT32 products of about 20 ms and compares the time with the shortest burst of the program. At 75 % of the best speed or more the row starts: the card's own boost moves between 1.9 GHz when cool and 1665 MHz when warm, which is 88 %, and the low state reaches 65 % at most. Below it the bursts go on until the speed is back. After 6 s the warmer gives up, warns and from then on waits for the present speed alone, which a laptop that has grown hot needs. One more burst follows the row, since another program may take the device in the middle of it. A row that began at full speed and did not keep it is timed once more, and `full_speed` in the result stream says whether the kept try had it. The first row waits 3 s, longer than the low state lasts, so the best speed is a real one. Two equal bursts in a row would not show it, since the low state is steady too. `device_ceilings` checks its measurements the same way, with `is_still_warm()`.

The best speed is the best one this program saw. A program that starts while another one uses the device, a browser that plays a video for example, takes the shared speed for the full one and marks nothing. So the last property of a stream is `product_rate`, the best speed as the rate of the products, and the hardware report leaves out a program whose device was far slower than in the others.

Under a profile session nothing warms the device, because the session keeps every run.

## Under the profiler

`label_graph(graph, scenario)` names the graph a program owns after the scenario it measures, so the spans of its runs carry the name and `roofline` separates graphs. `start_benchmark(runtime, engine, scenario)` starts a `ProfileSession` when the environment variable `SB_BENCH_PROFILE` names a folder. The session records the runtime's device spans and the library's cost and ceilings facts, marks one period of the timeline `bench.iteration` for each iteration of `time_iterations`, and writes `<scenario>.sprec.json` into the folder when the process ends. Each iteration is also the zone `bench.iteration`. With the variable set, `start_benchmark` also adds a `DeviceSpanRecorder` to the runtime with `Runtime::add_run_observer()`. The runtime then times every run, and the recorder adds each run's device span: on each device, the earliest record's start to the latest record's end, the widest device's, host records left out. `time_iterations` reads the recorder before and after each timed iteration (or the recorder it is given), and `Timing::device_median_seconds` holds the median when every timed iteration reported a run. A `ResultTable` built while the recorder runs, or with `DeviceColumn::Shown`, prints it as `device ms` before the rate, and `-` for a row with none. Device timing adds the profiling of each kernel's events to the wall time. Without the variable the program times exactly what it timed before: a null check and a zone with no collector open.

## The result stream

A program writes its results for a machine as well as for a reader. With `SUSHI_BENCH_RESULTS` set to a file, `start_benchmark(runtime, engine, scenario)` starts a `ResultSession`, and from there every row that reaches a `ResultTable`, every skipped row and every exception `run_guarded` catches leaves a line in the file. [HARDWARE_REPORT.md](https://github.com/SushiSystems/SushiCore/blob/main/docs/reference/HARDWARE_REPORT.md) of SushiCore holds the format, and `sb report` reads it. Each line is flushed when it is written, and `RowTimer::time` writes the row's name before it runs, so a program that dies names the row that killed it.

A row holds each of its samples on both clocks, not their medians, and what one iteration ran:

- The cost is the sum of what the nodes of the runs state (`modules/foundation/cost/README.md`), counted once for each dispatch. One dispatch that states none leaves the row's cost null, because a sum with a hole would read as a fast kernel.
- `dispatches` counts node dispatches on a device. The runtime leaves one record for a node whose body submits several kernels.
- `variants` names each `KernelVariant` noted while the row ran. An `Engine` sets the observer of its own when it is built, so `start_benchmark` puts the log back over it, and the log passes every note on. `matrix_unit` says whether one of them runs on the device's matrix units, so the report judges the row against their rate.

A program that prints a table of its own calls `record_row` with its `Timing`; `benchmark_matrix_blocks` and the tile tuner of `benchmark_gemm_tiles` do. Their kernels run on a plain queue, so no node states their cost and the program states it itself through `kernel_work.hpp`; so do `benchmark_gemm_epilogue` and the kernel rows of `benchmark_triangular`. Their rows hold host time. A program that times the same operations in both layouts calls `start_benchmark` for each, and the rows of the ColumnMajor engine carry ` ColumnMajor` after the operation.

`device_facts` states what the kernels choose by, the fields of `Device::Profile`, and what the driver answers to SYCL's queries. It asks for no serial number and no UUID, since a report leaves the machine it was made on.
