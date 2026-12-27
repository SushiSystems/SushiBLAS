# Tests of device_ceilings

The tests of the `device_ceilings` program, built into `sushiblas_device_ceilings_tests` by
`sushiblas_add_application_test_program()` in `cmake/SushiBLASTests.cmake`. The source comments state
what a test checks; a section below holds why a test is written the way it is.
[`tests/README.md`](../../../README.md) holds the reasoning the tests share.

| File | Tests |
| --- | --- |
| `test_ceilings_options.cpp` | Tests the defaults, every option and every refusal of the command line |
| `test_ceilings_statistics.cpp` | Tests the median and the spread of the timed runs |
| `test_span_observer.cpp` | Tests that the span of a run is the first start to the last end |
| `test_device_meter.cpp` | Tests that the meter gives positive finite rates on the device the tests run on |
| `test_rate_protocol.cpp` | Tests the scale, the rate and the retries on scripted times |
| `test_slowest_part.cpp` | Tests that a part behind its best time counts, whatever the other part does |
| `test_mixed_load.cpp` | Tests that a burst runs on the device and takes time |
| `test_span_meter.cpp` | Tests that a kernel has a span on the device clock |
| `test_working_set_sizes.cpp` | Tests the sizes a sweep visits |
| `test_working_set_walk.cpp` | Tests that the runs of a walk visit each part of a set once and that a launch fits its set |
| `test_host_clock.cpp` | Tests, on a scripted clock, that the time is what passed while the work ran |
| `test_characteristic_probe.cpp` | Tests how a measurement becomes a row of a rate or of a time |
| `test_device_survey.cpp` | Tests which probes a survey runs, that one that fails does not stop the next, and that one that does not apply leaves no line |
| `test_compute_probe.cpp`, `test_copy_bandwidth_probe.cpp`, `test_read_bandwidth_probe.cpp`, `test_access_latency_probe.cpp`, `test_launch_probe.cpp`, `test_round_trip_probe.cpp`, `test_transfer_probe.cpp` | Test that each probe gives rows with positive values on the device the tests run on |
| `test_copy_rate.cpp` | Tests that a pass of the copy kernel moves every row and that a set below one row a compute unit has no rate |
| `test_multiply_add_chains.cpp` | Tests the sums and the operation count of the chains, against values worked out by hand |
| `test_matrix_unit_probe.cpp` | Tests that the probe gives one positive HALF rate on a device with matrix units it serves, and does not apply to a device without |

The tests of the probes, the meters, the rate protocol and the working-set walk are built only with `SB_BUILD_BENCHMARKS`, since those parts use the `benchmark_harness` module. The probe tests share the short protocol of `quick_protocol.hpp`. No test checks a measured number: a virtual machine or a busy one would fail it.

The program itself decides nothing and is not a test. These tests cover the parts that can be wrong without a GPU; the numbers that count come from running `device_ceilings` on the device.
