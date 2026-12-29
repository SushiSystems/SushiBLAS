# Tests of graph_primitives

The tests of the `graph_primitives` module, built into `sushiblas_graph_primitives_test_objects` and linked
into `sushiblas_foundation_tests` by `sushiblas_add_test_program()` in `cmake/SushiBLASTests.cmake`. The source comments state
what a test checks; a section below holds why a test is written the way it is.
[`tests/README.md`](../../README.md) holds the reasoning the tests share, and
`modules/engine/engine_fixture/README.md` describes the fixture.

| File | Tests |
| --- | --- |
| `compile_combiners.cpp` | Checks at compile time that every combiner is trivially copyable; compiled, never run |
| `test_combiners.cpp` | Tests what each combiner returns and its identity |
| `test_counting_sort.cpp` | Tests counting_sort(): stability, digit boundaries, late-bound replay and node widths |
| `test_fixed_order_fold.cpp` | Tests the two host folds against the fixed tile order, without a device |
| `test_fixed_order_reduce.cpp` | Tests the level plan and the tile folds of the fixed-order reduction, without a device |
| `test_fixed_order_scan.cpp` | Tests the tiled level plan and the live level widths of the fixed-order scan |
| `test_host_buffer.cpp` | Tests the size, zeroed memory, region and indexing of `HostBuffer` |
| `test_scratch_region.cpp` | Tests the windows of a scratch block and the handle `name_scratch` gets for it, on the host recorder |
| `test_host_primitive_recorder.cpp` | Runs the `PrimitiveRecorderContract` suite small on `HostPrimitiveRecorder` and tests the record it keeps of each node |
| `test_primitive_recorder.cpp` | Tests which types declare themselves an adapter of the `PrimitiveRecorder` port |
| `test_runtime_primitive_recorder.cpp` | Runs the `PrimitiveRecorderContract` suite medium on `RuntimePrimitiveRecorder` |
| `test_invalid_graph.cpp` | Tests the InvalidGraph error a primitive returns and the outcome of a recording |
| `test_argument_checks.cpp` | Tests the four argument checks of the recording primitives on plain sizes, windows, devices and options, without a device |
| `test_node_stamper.cpp` | Tests the options a node stamper builds for a named and an unnamed call, without a device |
| `test_prefix_scan.cpp` | Tests prefix_scan() against a host scan, across live counts, replays and node widths |
| `test_primitive_options.cpp` | Tests the check that refuses options naming no node or holding no class of the runtime, without a device |
| `test_radix_plan.cpp` | Tests the digit count, the digit of a key and the per-digit plan, without a device |
| `test_reduce/test_device_sized_reduce.cpp` | Tests that reduce() with a device count gives one result on every layer of the runtime |
| `test_reduce/test_reduce.cpp` | Tests reduce(): its fixed combination order, its late-bound count and its node widths |
| `test_reduce_close.cpp` | Tests the identity an empty reduction writes, without a device |
| `test_reduce_levels.cpp` | Tests which memory each level of a reduction reads and writes, on the host recorder |
| `test_scan_passes.cpp` | Tests the arithmetic of the passes a prefix scan records, without a device |
| `test_segment_fold.cpp` | Tests the fold of one segment of a ragged array, without a device |
| `test_sort_resolution.cpp` | Tests what a counting sort decides from its live sizes, without a device |
| `test_segmented_reduce.cpp` | Tests segmented_reduce(): its per-segment fold, its late-bound count and its widths |
| `host_nodes.hpp` | Declares the readers the naming, width and window tests use on a `HostPrimitiveRecorder` |
| `runtime_port_calls.hpp` | Declares the four primitives called with a `Recorder`, each through a `RuntimePrimitiveRecorder` built around it |
| `plan_labels.hpp` | Declares the probe the naming tests use to read the names and determinism classes of a graph's nodes |
| `window_probe.hpp` | Declares the probe the window tests use to read whether a node over a buffer window is ordered |
| `test_element_window.cpp` | Tests the window check and the narrowed access of element_window.hpp |

## The recorder a test uses

A primitive records through the `PrimitiveRecorder` port. The rows that only record a call and read
its nodes (names, classes, widths, rules and the window dependencies) run `Small_` on a
`HostPrimitiveRecorder` and read `nodes()`; the rows that run a graph, replay it or provoke a
runtime refusal keep `Medium_` and call the primitive through `runtime_port_calls.hpp`. The
operands of a host row are `HostBuffer`s from `HostPrimitiveRecorder::buffer<T>()`, so a `Small_`
row makes no runtime and submits no node to a device.

## The runtime a test uses

A primitive records through a `SushiRuntime::Recorder`, which a `Graph` or a `Region`
hands out. A test takes the runtime of the test program, `TestEnvironment::runtime()`, and takes
buffers and graphs from it; each graph is the test's own, so a refusal one test provokes stays in
its graph. No test builds a `SushiRuntime::Runtime`, except the scheduler half of
`expect_every_layer_matches_scheduler` in `device_sized_harness.hpp`, which needs a second runtime with
`force_scheduler` set, a setting the shared runtime does not have.

Eight files (`test_combiners.cpp`, `test_fixed_order_fold.cpp`, `test_fixed_order_reduce.cpp`,
`test_radix_plan.cpp`, `test_reduce_close.cpp`, `test_scan_passes.cpp`,
`test_segment_fold.cpp`, `test_sort_resolution.cpp`) include
no SushiRuntime header and submit nothing to a device.

`test_node_stamper.cpp` and `test_primitive_options.cpp` include SushiRuntime's option and error
headers and submit nothing to a device.

## Exact comparisons

The module promises bit-identical results, so a floating-point result is compared by its bit
pattern (`bit_equal`) against a host fold that combines in the same order, and never within a
tolerance. Where a test compares a sum with `EXPECT_EQ`, the sum is of small integers and is
exact in the element type.

Every expected tile count, level count and bin count is written in terms of `K_REDUCE_TILE` or
`K_RADIX_DIGIT_BINS`. A test that repeated the number would keep passing against itself if the
constant changed in one place only.

## test_reduce/test_reduce.cpp

`SumMatchesTheFixedOrderReferenceExactly`: the input is one value of 1e8 followed by ones. In
`float`, adding a one to 1e8 is lost, and adding a tile's worth of ones first is not, so the
fixed-order sum and the naive left-to-right sum differ. The test asserts that they differ; if
they did not, it could not tell a fixed order from a schedule-dependent one.

`RepeatedRunsAgreeBitForBit`: 32 runs of one graph. `RebalancedRunMatchesTheFixedOrderReference`:
one run on a runtime with the thermal rebalancer on, which migrates tasks between workers during
a run.

`EachTileAddsInIndexOrder`: the same input over one, two and three tiles. A compiler that adds the
ones of a tile to each other before it adds them to 1e8 gives a larger sum, which is what the
OpenCL CPU compiler did for some launches. `ALoneSegmentAddsInIndexOrder` in
`test_segmented_reduce.cpp` holds the same for one segment.

`DeviceCountIsReadAfterItsProducer`: a kernel of the same graph writes the count. The reduce has
to fold the count written in its own run, not the one the previous run left.

## test_segmented_reduce.cpp

`FixedCountWidthIsTheSegmentCount` and `LateBoundWidthsAreOneAndTheCapacity`: the offsets buffer
is padded by nine entries and the output by eight, so a width taken from either buffer's size
shows up as a wrong number and cannot be mistaken for the segment count.

`LateBoundCountFoldsOnlyTheLiveSegments` fills the output with a value no segment folds to before
each run, so an entry past the live count that was written shows.

## test_prefix_scan.cpp

`AgreesWithTheHostScanAtTileEdges`: the offsets buffer has one element past the sentinel, filled
with a canary, so a write past `offsets[n]` shows.

`SharesOneNodeIndexAcrossStepsAndPasses` and `NodeWidthsMatchTheLevelPlan` use a capacity of two
levels, `2 * K_REDUCE_TILE + 88`. The call records five nodes in this order: the resolver, the
up pass of level 0, the down pass of the top level, the down pass of level 0 and the closing
write. Their widths are 1, 3, 1, 3 and 1.

## test_counting_sort.cpp

The stability cases first sort the same keys with `std::sort` and assert that its order differs
from the stable one. Keys whose ties `std::sort` happened to keep in place would let an unstable
sort pass.

`StableAcrossDigitsWhenTheLowDigitTies`: every key has a low byte of zero, so the first digit
pass ties on every element and the second has to keep the order the first left.

`DigitsAboveTheLiveKeyRangeDoNotRun`: the capacity needs two digits and the live key range one.
The key `0x0101` is outside the live range on purpose. One digit pass places it by its low byte,
between 0 and 2; a second pass would move it last. The order therefore says how many passes ran.

`NodeWidthsMatchThePlan`: 300 elements and 50 buckets record seven nodes: the resolver (1), the
histogram (2 tiles), the column scan (one per bin), the bin base (1), the placement (2), the
offsets (51) and the counts (50).

`LargeRandomCaseAgainstHostReference` sorts 2^17 keys over a range of 2^20, which is 512 tiles and
three digit passes, and `LiveKeyRangeBelowCapacityLandsInIndices` allocates 2^17 + 1 offsets.
They stay the largest cases of the module.

## The device-sized cases

Each case builds the same graph three times, on a runtime with `force_scheduler`, on the default
runtime and there again with `allow_replay(true)`, runs 48 steps and compares one digest per step. A
producer kernel writes the live count from a schedule of eleven values that includes zero and the
capacity. The case also asserts the layer each run reports: the scheduler, the chain, and the replay
on a CUDA device. Another driver may refuse the recording, and the third run is then a chain too. The digest must change on more than a quarter of the steps, so that runs
which all ignored the count would not pass.

The counting sort case also reads its key range from the device. A second kernel writes one of four
ranges each step, so one, two and three digit passes all run. A key range from a host provider would
keep the graph on the chain, since a recorded command graph asks no host code.

## Not carried over from SushiRuntime

The cases that pinned a mechanism of the runtime itself stayed there, on a test-local kernel:
the resolution of a bare `LateCount`, a `sized_from_device` launch, and the refusal of a device
count slot that is not host-resident, which `LateCount::from_device` stops the process on
before a primitive is called.

## Helpers

The headers below are shared by tests of this module only, so they sit in this folder.

| Header | What it does |
| --- | --- |
| `device_sized_harness.hpp` | Runs a primitive with a device count on every layer of the runtime and compares each with the scheduler. |

## Window tests

Each primitive's file holds the window tests below, and a test that the elements around an output window stay untouched. `WindowMatchesACompactBufferExactly` records the
primitive over windows that start past element 0 and again over buffers that hold only those
windows, in one graph, and compares the two results bit for bit; the elements around an output
window hold a canary. `WindowOrdersOnlyOverlappingWriters` adds a node that writes a part of an
operand's buffer and reads its `predecessor_count` from `Graph::plan()`: zero for a part outside
the window, at least one for a part inside it.
