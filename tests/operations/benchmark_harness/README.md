# Tests of benchmark_harness

The tests of the `benchmark_harness` module, built into `sushiblas_benchmark_harness_test_objects` and linked
into `sushiblas_operations_tests` by `sushiblas_add_test_program()` in `cmake/SushiBLASTests.cmake`. The source comments state
what a test checks; a section below holds why a test is written the way it is.
[`tests/README.md`](../../README.md) holds the reasoning the tests share, and
`modules/operations/benchmark_harness/README.md` describes the harness.

| File | Tests |
| --- | --- |
| `test_benchmark_harness.cpp` | Tests the size parsing, the refusal of an unbenchmarked dtype, the names, byte counts and fill of the two complex dtypes, the device support including COMPLEX64's need of fp64, `skip_unsupported`, the timing on a scripted clock, measure over a RecordingGraph, `RowTimer`, the guard and the result table the benchmarks share |
| `test_device_array.cpp` | Tests that a device array starts on its alignment and holds its fill value in every element |
| `test_device_identity.cpp` | Tests how a backend is named to SYCL's selector, and that the facts hold the vendor id and the kind the driver states |
| `test_device_span_recorder.cpp` | Tests, over runs written by hand, that a run's device span runs from its first start to its last end, leaves host records out and takes the wider of two devices, and that a recorder counts and sums the runs it sees |
| `test_environment_value.cpp` | Tests, over an injected lookup, that environment_value returns a set value and returns empty for an unset or empty variable |
| `test_kernel_variant_log.cpp` | Tests that a variant is named once a row and that a note still reaches the observer set before the log |
| `test_kernel_work.cpp` | Tests the operations and bytes a product states for a kernel launched on a plain queue, and that an operation with no rule states its name alone |
| `test_launch_limit.cpp` | Tests, over launch times written by hand, that `LaunchLimit` skips a launch estimated over the limit, launches no larger order after that, scales the largest launch timed by its work, and that `take_launch_limit` takes `--max-launch-ms=` out of argv and refuses a value that is no number |
| `test_result_session.cpp` | Tests that a printed row, a section and the end of a program reach the stream, and that a timed `add` states 1024 operations, 8192 bytes read and 4096 written |
| `test_result_stream.cpp` | Tests the text of each kind of line, and that a row with a joint-matrix variant says it ran on matrix units |
| `test_run_work_recorder.cpp` | Tests, over runs written by hand, that a cost counts once a dispatch, that one dispatch without a cost leaves the row without, and that host records are left out |
| `compile_property_row.cpp`, `compile_result_row.cpp`, `compile_build_configuration.cpp` | Checks compiled and never run |
| `test_row_filter.cpp` | Tests that RowFilter keeps a row whose label contains one of its texts and every row when it has none, and that take_row_filter takes `--only=` arguments out of argv |
| `test_profile_session.cpp` | Tests that a benchmark program records nothing unless `SB_BENCH_PROFILE` names a folder, and that marking no session does nothing |
