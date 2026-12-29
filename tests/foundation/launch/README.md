# Tests of launch

The tests of the `launch` module, built into `sushiblas_launch_test_objects` and linked
into `sushiblas_foundation_tests` by `sushiblas_add_test_program()` in `cmake/SushiBLASTests.cmake`. The source comments state
what a test checks; a section below holds why a test is written the way it is.
[`tests/README.md`](../../README.md) holds the reasoning the tests share, and
`modules/engine/engine_fixture/README.md` describes the fixture.

| File | Tests |
| --- | --- |
| `compile_launch_log_category.cpp` | Checks at compile time that the log category names its module and project; compiled, never run |
| `test_coordinate_split.cpp` | Tests `split_flat` against the coordinates of a row-major listing |
| `test_device_architecture.cpp` | Tests the name, family, matrix unit, local memory and two-product instruction of each architecture, the compute capabilities, the register budgets and the strip widths |
| `test_device_policy.cpp` | Tests the cache blocking, the group sizes, the 1D grid, the vector width, the local tile fit check, the vendor and the architecture of a profile, the architecture of each toolchain target and the tiled sub-group width |
| `test_double_rate.cpp` | Tests that a compute card is told from a consumer one and an unknown one by its FLOAT64 rate |
| `test_element_view.cpp` | Tests the offset and count of an element view, a zero-stride axis and a contiguous view |
| `test_fast_divisor.cpp` | Tests `FastDivisor32` and `FastDivisor64` against hardware division, the zero divisor refusal, the width `CoordinateSplit` selects, the inner stride kinds and the wide inner loop eligibility |
| `test_force_inline.cpp` | Tests that the forced-inline macros expand to code that compiles and runs |
| `test_gemm_tile_pin.cpp` | Tests the read of the GEMM tile pin from a variable's value |
| `test_group_tickets.cpp` | Tests on the device that each ticket's group sees the work of the ticket before it, that the last group leaves every cell zero, that a second launch draws from ticket zero, that a flag is ready only once it is published and that a queue that records refuses a launch of resident groups |
| `test_grid_barrier.cpp` | Tests that the groups of a launch see every group's writes after a GridBarrier |
| `test_kernel_group_limit.cpp` | Tests that `most_group_items` names a group size the device launches the kernel at |
| `test_indexed_view.cpp` | Tests the reads of an indexed view along both axes, an index outside the axis, the rank-1 read of an axis 1 view and an index match view |
| `test_split_maps.cpp` | Tests the rows, columns, whole and element maps against the bytes a hand-worked part touches |
| `test_strided_map_split.cpp` | Tests `strided_map_split_of` on a hand-worked map: the axis, one band per operand and the cost of an element |
| `test_kernel_variant.cpp` | Tests that a kernel variant note reaches the observer that is set, and only that one, and which variants run on matrix units |
| `test_launch_1d.cpp` | Tests the shape-taking launch primitives, and that the queue form of `map` matches the shape form and each profile form the queue form |
| `recorded_queue_test.hpp` | `RecordedQueueTest`, the fixture whose queue records a command graph and that replays it, skipped where a queue does not say that it records |
| `test_recording_queue.cpp` | Tests, on stand-in queue states, that a queue records only when the SYCL implementation says so |
| `test_outer_groups.cpp` | Tests the fold of an outer extent against hand-worked rows, and that a batch past the limit is submitted in runs that wait for one another |
| `test_strided_map.cpp` | Tests `strided_map` through output strides, over a zero-stride source, in the flat 2D launch and over contiguous views, and `strided_zip_inplace` through each operand's strides and over contiguous views; and that the profile form of each, and of `for_each_coordinate`, matches its queue form |
| `test_submit_nothing.cpp` | Tests that the event of `submit_nothing` waits for its dependencies, is complete with none, and belongs to the graph of a queue that records |
| `test_submitted_events.cpp` | Tests that `SubmittedEvents` keeps every event of a body in order and converts to the last |
| `test_ticketed_launch.cpp` | Tests that a ticketed launch runs one group a ticket where progress is promised, at most the resident groups root-synchronised elsewhere, and none when neither holds |
