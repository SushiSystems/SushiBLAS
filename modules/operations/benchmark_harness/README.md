# benchmark_harness

The helpers every benchmark program shares: the size arguments, the environment lines, the fill
of an input, the timing loop and the table a program prints. The module is internal and
benchmark-only: its headers are not installed, and it is added only when `SB_BUILD_BENCHMARKS`
is on.

It depends on `core`, `launch`, `tensor`, `engine`, `io`, `recording_graph`, `profile` and `profiling`. Its header is included as
`<SushiBLAS/benchmark_harness/benchmark_harness.hpp>`.

| File | Declares |
| --- | --- |
| `benchmark_harness.hpp` | The argument, environment, fill, timing and table helpers the benchmarks share |
| `device_array.hpp` | `DeviceArray`, one device USM array on a 128-byte boundary, filled with a value and freed with the object |
| `device_span_recorder.hpp` | `DeviceSpanRecorder`, the run observer that sums each run's device span, and `run_device_nanoseconds`, the span of one run |
| `profile_session.hpp` | `ProfileSession`, which records a benchmark program under SushiProfiler when `SB_BENCH_PROFILE` names a folder |

A benchmark program records on a `RecordingGraph` of its own, from
`modules/engine/recording_graph/README.md`: the operation views of the program record through
`graph.recorder()` and `graph.run()` runs what they recorded and leaves the graph empty. The
module has no graph class of its own, because `RecordingGraph` includes no test framework.

## benchmark_harness.hpp

`print_environment` prints the device name, the build configuration (`release` when `NDEBUG` is
defined, `debug` otherwise), the compute units, cache bytes and cache blocking of the device
profile, the default recording mode and the engine's layout. `time_iterations` runs 2 warm-up
iterations, then times 10 with `SteadyClock` (a callable returning seconds, which a caller may replace) and returns the median and the minimum.
`RowFilter` (`row_filter.hpp`) holds the texts of the `--only=<text>` arguments, which `take_row_filter` takes out of `argv`; a `ResultTable` built with one answers `wants(label)`, which a program asks before it times a row.
`ResultTable` writes to a `std::ostream` (standard output by default) and `run_guarded` reports a thrown
exception to a sink callable (a line on standard error by default). `environment_value` and
`ProfileSession::start_from_environment` take an `EnvironmentLookup` (the process environment by default),
and `ProfileSession::mark` takes the session to mark and returns whether it was given one.
`dtype_name`, `dtype_bytes`, `create_tensor`, `create_host_tensor` and `fill_tensor` cover HALF, FLOAT32, FLOAT64, COMPLEX32 and COMPLEX64; `create_tensor` allocates `Residency::Device` memory so benchmarks run on devices without shared USM, `create_host_tensor` allocates `Residency::Host` for host-written inputs such as RNG positions, and `fill_tensor` writes the value into the real part of a complex element. `skip_unsupported(engine, dtype, op)` prints a skipped row for a dtype the device lacks. `RowTimer` owns the graph of one section and its `time(op, dtype, size, work, work_per_unit, record)` is `measure` and one table row; `prepare(record)` runs a recording once, untimed. `measure(graph, record)` is `time_iterations` over one record call and one `graph.run()`. Each
iteration records on an empty graph, runs it and clears it, so recording, plan compilation and the
run are all inside the time. It does not replay one compiled plan: a graph keeps its nodes and its
plan after a run, and the runtime rebuilds a plan only when the recording changed, so replaying one
recording would time the run alone. The number is the cost of recording and running an operation
once. The environment block prints `record mode:`, the mode a `RecordingGraph` records under unless
a program sets another (`K_DEFAULT_RECORDING_MODE`). The benchmark
section of `tests/README.md` describes the programs that use it.

## Under the profiler

`label_graph(graph, scenario)` names the graph a program owns after the scenario it measures, so the spans of its runs carry the name and `roofline` separates graphs. `print_environment(runtime, engine, scenario)` starts a `ProfileSession` when the environment variable `SB_BENCH_PROFILE` names a folder. The session records the runtime's device spans and the library's cost and ceilings facts, marks one period of the timeline `bench.iteration` for each iteration of `time_iterations`, and writes `<scenario>.sprec.json` into the folder when the process ends. Each iteration is also the zone `bench.iteration`. With the variable set, `print_environment` also adds a `DeviceSpanRecorder` to the runtime with `Runtime::add_run_observer()`. The runtime then times every run, and the recorder adds each run's device span: on each device, the earliest record's start to the latest record's end, the widest device's, host records left out. `time_iterations` reads the recorder before and after each timed iteration (or the recorder it is given), and `Timing::device_median_seconds` holds the median when every timed iteration reported a run. A `ResultTable` built while the recorder runs, or with `DeviceColumn::Shown`, prints it as `device ms` before the rate, and `-` for a row with none. Device timing adds the profiling of each kernel's events to the wall time. Without the variable the program times exactly what it timed before: a null check and a zone with no collector open.
