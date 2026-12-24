# graph_primitives

Four numeric primitives that record their work on a SushiRuntime task graph: a fixed-order
reduction, a segmented reduction, an exclusive prefix scan and a stable counting sort. Each is a
free function whose first parameter is a `PrimitiveRecorder`, the port described below, so it
records on a `Graph` or a `Region` of a `DynamicGraph` through `RuntimePrimitiveRecorder`, and
in memory through `HostPrimitiveRecorder`. They work on
`SushiRuntime::Buffer<T>`, not on tensors.

`reduce` and `segmented_reduce` are templates defined in their headers. `prefix_scan` and
`counting_sort` are declared in their headers and defined in `source/prefix_scan.cpp` and
`source/counting_sort.cpp`, which the library compiles once for the device, so a unit that only
includes them, compiled without `-fsycl`, instantiates no kernel. The headers are included as
`<SushiBLAS/graph_primitives/<name>.hpp>`, and everything is in namespace `SushiBLAS::GraphPrimitives`; what a caller of a primitive does not
name is in `SushiBLAS::GraphPrimitives::Detail`.

```cpp
auto graph = runtime.graph();
SushiBLAS::GraphPrimitives::RuntimePrimitiveRecorder port(graph.recorder());
const SushiRuntime::Result<void> recorded = SushiBLAS::GraphPrimitives::reduce(
    port, values, total, count, SushiBLAS::GraphPrimitives::Sum<float>{});
if (!recorded)
    return SushiRuntime::make_error(recorded.error());

auto report = graph.run();
if (!report)
    return SushiRuntime::make_error(std::move(report.error()));
```

## What it depends on

| Header | Includes |
| --- | --- |
| `combiners.hpp`, `fixed_order_fold.hpp`, `fixed_order_reduce.hpp`, `fixed_order_scan.hpp`, `radix_plan.hpp`, `scan_passes.hpp`, `sort_resolution.hpp`, `reduce_close.hpp`, `segment_fold.hpp`, `ordered_step.hpp` | The standard library and each other |
| `invalid_graph.hpp` | `<SushiRuntime/core/error.hpp>` and `<SushiRuntime/core/result.hpp>` |
| `primitive_recorder.hpp` | `PrimitiveNodeKind`, `PrimitiveNodeRecord`, `K_IS_PRIMITIVE_RECORDER`; SushiRuntime's `Determinism`, `OperationID` and `BufferRegion` |
| `runtime_primitive_recorder.hpp` | `primitive_recorder.hpp`, core's `export.hpp` and SushiRuntime's `Recorder`, `Access`, `DeviceSized`, `NodeOptions`, `LateCount`, `Buffer` and `Result` |
| `host_buffer.hpp` | core's `export.hpp` and SushiRuntime's `DeviceIndex`, `Residency`, `GlobalHandle` and `BufferRegion` |
| `scratch_region.hpp` | SushiRuntime's `DeviceIndex`, `BufferRegion` and `Result` |
| `host_primitive_recorder.hpp` | `host_buffer.hpp`, `primitive_recorder.hpp`, core's `export.hpp` and SushiRuntime's `Access`, `DeviceSized`, `NodeOptions`, `LateCount` and `Result` |
| `primitive_options.hpp` | `invalid_graph.hpp`, core's `export.hpp` and SushiRuntime's `Determinism` and `Result` |
| `node_stamper.hpp` | `primitive_options.hpp` and SushiRuntime's `NodeOptions` and `K_WIDTH_UNKNOWN` |
| `argument_checks.hpp` | `Detail::validate_counting_sort`, `validate_prefix_scan`, `validate_reduce` and `validate_segmented_reduce`: each takes the sizes, windows, devices and options of one call as plain values and returns nothing or the `InvalidGraph` error; every recording function calls its check before it records |
| `element_window.hpp` | `invalid_graph.hpp` and SushiRuntime's `Buffer`, `Reads`, `Writes`, `BufferRegion` and `Result` |
| `reduce.hpp`, `segmented_reduce.hpp` | The headers above and SushiRuntime's public graph headers: `Access`, `DeviceSized`, `NodeOptions`, `Reads`, `Writes`, `LateCount`, `Buffer`, `BufferRegion`, `Result` |
| `prefix_scan.hpp`, `counting_sort.hpp` | `primitive_options.hpp`, both adapter headers, `<SushiBLAS/core/export.hpp>` for the `SB_API` that exports their instantiations from the shared library, and SushiRuntime's `Buffer`, `LateCount` and `Result`; their sources include the rest |

No header includes another SushiBLAS module except core's `export.hpp`, which `prefix_scan.hpp`,
`counting_sort.hpp`, both adapter headers, `host_buffer.hpp` and `primitive_options.hpp` include
for `SB_API` and `SB_TYPE_API`. On Linux an instantiation is only as visible as its template
arguments, so every type an exported instantiation names is `SB_TYPE_API`, and none names `SushiRuntime::Detail`.

`combiners.hpp`, `fixed_order_fold.hpp`, `fixed_order_reduce.hpp` and `fixed_order_scan.hpp` compile
with a plain C++17 compiler that has neither SYCL nor SushiRuntime on its include path. A consumer
with a build lane of that kind takes the tile size, the host folds and the combiners from them, so
both of its lanes fold in the one order `fixed_order_fold.hpp` defines. `K_REDUCE_TILE` is the only
place the tile size is written.

## Entry points

| Header | Declares |
| --- | --- |
| `reduce.hpp` | `reduce(recorder, input, output, n, op[, identity][, window][, options])`, with `n` a `std::size_t` or a `LateCount`; `ReduceWindow` |
| `segmented_reduce.hpp` | `segmented_reduce(recorder, values, segment_offsets, output, segment_count, op[, identity][, window][, options])`, with the count a `std::size_t` or a `LateCount`; `SegmentedReduceWindow` |
| `prefix_scan.hpp` | `prefix_scan(recorder, counts, offsets, total, n[, window][, options])`, with `n` a `LateCount`; `PrefixScanWindow` |
| `counting_sort.hpp` | `counting_sort(recorder, keys, indices, offsets, total, n, key_range[, counts][, window][, options])`, with both counts a `LateCount`; `CountingSortWindow` |
| `element_window.hpp` | `Detail::ElementSpan`, `Detail::elements`, `Detail::require_window`, `Detail::access_of`, `Detail::region_of` |
| `combiners.hpp` | `Sum`, `Product`, `Minimum`, `Maximum`: binary functors with a static `identity()` |
| `fixed_order_fold.hpp` | `K_REDUCE_TILE`, `fold_tile`, `fold_indexed_tile`, `fold_fixed_order` (a host fold, level by level) and `fold_fixed_order_streamed` (the same order on the stack, reading each element once) |
| `fixed_order_reduce.hpp` | `Detail::ReduceLevel`, `Detail::plan_reduction`, `Detail::reduce_scratch_count` |
| `fixed_order_scan.hpp` | `Detail::LiveTileLevel`, `Detail::plan_tiled_levels`, `Detail::next_live_tile_count`, `Detail::fill_live_tile_levels`, `Detail::fill_live_level_words`, `Detail::live_tile_levels` |
| `radix_plan.hpp` | `Detail::K_RADIX_*`, `Detail::radix_digit_count`, `Detail::radix_digit`, `Detail::fill_radix_plan` |
| `scan_passes.hpp` | `Detail::publish_empty_scan`, `Detail::scan_top_pass`, `Detail::scan_tile`, `Detail::close_scan` |
| `sort_resolution.hpp` | `Detail::publish_sort_state`, `Detail::clear_empty_bucket`, `Detail::bucket_start` |
| `reduce_close.hpp` | `Detail::store_identity`, `Detail::close_empty_reduction` |
| `segment_fold.hpp` | `Detail::fold_segment` |
| `ordered_step.hpp` | `Detail::OrderedStep`: the combiner as a device kernel calls it, in an order no compiler can change |
| `invalid_graph.hpp` | `Detail::invalid_graph`, `Detail::recording_outcome` |
| `primitive_recorder.hpp` | `PrimitiveNodeKind`, `PrimitiveNodeRecord`, `K_IS_PRIMITIVE_RECORDER` |
| `runtime_primitive_recorder.hpp` | `RuntimePrimitiveRecorder`: the adapter over a `SushiRuntime::Recorder` |
| `host_buffer.hpp` | `HostBuffer`: the operand type of `HostPrimitiveRecorder`, host memory with no runtime; `Detail::host_double_space`, defined in `source/host_double_space.cpp`, and `Detail::mint_double_handle` |
| `scratch_region.hpp` | `Detail::ScratchRegion`, `Detail::name_scratch`: the windows of one scratch block, named by the handle the recorder gives it |
| `host_primitive_recorder.hpp` | `HostPrimitiveRecorder`: the in-memory adapter that keeps a `PrimitiveNodeRecord` per node and runs the host forms |
| `primitive_options.hpp` | `PrimitiveOptions`, `Detail::require_options` |
| `node_stamper.hpp` | `Detail::NodeStamper` |

## The PrimitiveRecorder port

The four primitives record through `PrimitiveRecorder`, a compile-time port, not a base class: a
kernel body has to stay a device-copyable type, which a virtual call would erase. An adapter
declares `static constexpr bool K_PRIMITIVE_RECORDER = true` and provides what the primitives use
and nothing more: a member template `Buffer<T>`, the operand type the primitives take; `rule()`,
which returns a guard; `scratch<T>(count, device, residency)`;
`borrowed_region(address, bytes, device)`, which names a scratch block as a `BufferRegion`;
`resolve(counts, device, access, fill, options)`; `kernel(count, access, body, options)` and
`kernel(DeviceSized, access, body, options)`; and `refusal()`.

`RuntimePrimitiveRecorder` forwards each call to one `SushiRuntime::Recorder`; its `Buffer<T>` is
`SushiRuntime::Buffer<T>`, which a `Runtime` allocates; its `borrowed_region` is the recorder's, so the
handle of a scratch block is the runtime's `Borrowed` handle. `HostPrimitiveRecorder`'s `Buffer<T>` is
`HostBuffer<T>`, which `HostPrimitiveRecorder::buffer<T>(count)` allocates with no runtime. It
owns its scratch, names each block by a handle of its own, keeps a `PrimitiveNodeRecord` of every call (kind, rule, name, class, width,
capacity, late-count capacities, read and write regions), answers `nodes_touching(region)`, and
`run()` executes the recorded host forms in record order. Both pass one `PrimitiveRecorderContract`
suite, small on the host adapter and medium on the runtime adapter.

A `LateCount` carries a capacity, which the primitive plans for when it records, and the source
of the live count, which the runtime resolves once per run: `LateCount::fixed`,
`LateCount::from_host` or `LateCount::from_device`.

## Regions of scratch and of host buffers

A `BufferRegion` names a buffer by its `GlobalHandle`, so a primitive cannot key a scratch block by its
address. `scratch<T>()` still returns the block as a pointer, because the node bodies capture it. The
primitive then calls `Detail::name_scratch(recorder, block, count, device)`, which asks the recorder
for the block's handle once through `borrowed_region()`, and cuts every window of the block out of
that one handle with `ScratchRegion::window(offset, count)`. A null block or a count of zero names
nothing and every window is an empty region, which overlaps nothing. `reduce`, `prefix_scan` and
`counting_sort` name their scratch this way.

`HostPrimitiveRecorder` and `HostBuffer` hold memory no runtime owns, so no runtime mints their
handles. `Detail::host_double_space()` is one `SushiRuntime::LocalHandleSpace` of the process, with
space id `K_HOST_DOUBLE_SPACE_ID` (2), and `Detail::mint_double_handle()` returns its next handle,
or throws `std::runtime_error` once the space is exhausted. The `tensor` module's host blocks use
id 1, so a handle of one space never equals a handle of the other. These handles are test
identities: they carry the local universe, so no runtime directory reads them and no runtime graph
is given one.

## Errors

Every primitive returns `SushiRuntime::Result<void>`, and nothing in this module throws. The
result is `[[nodiscard]]`; a caller with no way to go on writes `reduce(...).value();`, which
stops the process on an error.

| Error | When |
| --- | --- |
| `ErrorCode::InvalidGraph` | A size or device rule is broken, a window does not fit its buffer, or `options` has a null or empty name or a determinism class outside the runtime's; that message names the operand (`'options'` for the last). The call returns before any node or scratch is added, and the message starts with the name of the primitive. |
| `ErrorCode::AllocationFailed` | `Recorder::scratch()` could not allocate. The nodes recorded before it stay on the recorder; `Recorder::clear()` drops them. |
| The recorder's refusal | The recorder holds a refusal. The primitive returns the first recording the recorder refused since its last `clear()`, which may be older than the call: a refusal an earlier call left on the recorder is returned by every primitive recorded after it, until `clear()`. It is the error the next run returns as well. |

`Detail::invalid_graph` builds the first and `Detail::recording_outcome` returns the third or
success. A live count above its capacity fails the run, not the recording: `Graph::run()` returns
that error.

Nothing in this module logs: a primitive records nodes and returns its result.

## Windows

Every primitive takes a last argument, a window struct with one element offset per `Buffer`
operand: `ReduceWindow`, `SegmentedReduceWindow`, `PrefixScanWindow`, `CountingSortWindow`. The
primitive reads and writes its operand from that element on, as it would a buffer that started
there, so a result over a window is bit-identical to the result over a buffer holding only the
window. A default window has every offset at zero and is the call without a window.

The length of each operand's window is what the primitive touches: `n` or its capacity for an
input, one element for `output` and `total`, the segment count (plus one for the offsets) and the
key range (plus one for the offsets). `segment_offsets` index the values window, whose length is
not fixed by the call, so `SegmentedReduceWindow::values_count` states it; its default,
`K_TO_END`, runs the window to the end of `values`. The indices `counting_sort` writes are
positions in the keys window.

Each node declares its access as the byte interval of its windows in the whole buffer, keyed as
`Reads` keys that buffer, so the runtime orders it against a node over an overlapping part of the
same buffer and not against one over a disjoint part. A borrowed buffer over the sub-range would
carry another key, which no node over the parent overlaps. A window that does not fit its buffer
returns `ErrorCode::InvalidGraph` before anything is recorded. Scratch does not depend on the
windows.

## Names and determinism

Every primitive takes a trailing `std::optional<PrimitiveOptions>` after its window. Every node a primitive records carries an operation id, the hash of its label: the name the call stated, or `graph.reduce`, `graph.segmented_reduce`, `graph.counting_sort` or `graph.prefix_scan`, each with its stage. A call
without options records nodes the runtime reports as unnamed, with
`Determinism::Unstated`. With it, every node the call records carries `PrimitiveOptions::determinism`
and a name built from `PrimitiveOptions::name`: `<name>` for a primitive that records one node,
`<name>.<stage>` for one that records several. A stage name is fixed per primitive, and every node
of a stage carries it: the levels of a reduction are all `<name>.level`. A null or empty name, or a
class outside `SushiRuntime::Determinism`, returns `ErrorCode::InvalidGraph` naming `'options'`
before anything is recorded. The module does not use the engine's `OperationOptions`: a foundation
module includes no engine header, so `PrimitiveOptions` holds the same two fields.

| Primitive | Stages, in recording order |
| --- | --- |
| `reduce`, fixed count | `level` (one node per level; a count of zero records one `level` node) |
| `reduce`, `LateCount` | `resolve`, `level` (one per level), `close` (a capacity of zero records only `close`) |
| `segmented_reduce`, fixed count | None: the one node is `<name>` |
| `segmented_reduce`, `LateCount` | `resolve`, `segment` |
| `prefix_scan` | `resolve`, `up_sweep` (one per level but the top), `down_sweep` (the top pass, then one per lower level), `close` (absent for a plan of one level) |
| `counting_sort` | `resolve`, then per digit `histogram`, `column_scan`, `bin_base`, `placement`, then `offsets` and, when `counts` is given, `counts` (a capacity of zero elements records `resolve` and `offsets`) |

## What stays fixed

The results are bit-identical across runs, worker counts, devices and steal patterns. The tests
pin the node count of each call, the rule it forms, the width each node launches at and the
order values are combined in.

Every node one call records sits in one rule, so the nodes share one registration index. Scratch
comes from `Recorder::scratch()`, on the device and with the residency of the input
buffer, and lives as long as the recorder.

## `fixed_order_reduce.hpp`

### `K_REDUCE_TILE`

One work-item folds a contiguous run of at most `K_REDUCE_TILE` values left to right. The level
plan, the live level widths, the scan and the tiles of the counting sort all derive from this one
constant; no other number in the module repeats its value.

### `plan_reduction`

A reduction over `n` values is a tree of levels. Level 0 folds the input into
`ceil(n / K_REDUCE_TILE)` partials, the next level folds those, and the last level produces one
value. Which values meet which depends on `n` and the tile size alone, never on how the work was
scheduled. That is the property a replayable simulation needs from every accumulation that feeds
its state, and a schedule-driven parallel reduce cannot give it.

Each level but the last writes its partials to its own window of one scratch block; the last
writes the output. A reduction of one level takes no scratch.

### `fold_tile`

The fold is seeded with the first element of the tile, so the identity never enters the
arithmetic of a non-empty reduction.

## `ordered_step.hpp`

### `OrderedStep`

`reduce` and `segmented_reduce` give their kernels the combiner inside an `OrderedStep`. A step
returns what the combiner returns after an exclusive or of its words with a zero that the kernel
receives as an argument. The zero changes no bit, and the compiler of the kernel cannot know that,
so it has to take the steps one after another. An integer result needs no such step, because a
compiler may regroup integer operations only where the result stays the same.

The OpenCL CPU compiler makes the step necessary. It adds a loop of floating-point sums in lanes
where the kernel forbids it, as the section on
[`multiply_add.hpp`](../arithmetic/README.md#multiply_addhpp) says. Whether it does depends on the
launch: on a Ryzen 7600X the 391 tiles of 100,000 values kept their order without the step, and the
274 tiles of 70,000 values did not.

## `fixed_order_scan.hpp`

A late-bound primitive plans its levels for the capacity and runs them at the live count. The
live width of a level follows the same recurrence as the plan, so the fold order for a live count
is the order `plan_reduction` gives that count. Every level past the one where the live chain
reaches one value passes that single value through, which is why a late-bound result is
byte-identical to the fixed-count result for the same count.

`fill_live_level_words` writes those widths as `2 * level_count` words that the level kernels
read on the device: the live `in_count` of level `i` at `i`, its `out_count` at
`level_count + i`.

## `reduce.hpp`

### `reduce(recorder, input, output, n, op, identity)`

Reduces the first `n` elements of `input` into `output[0]`. It records one node per level, each
launched over the `out_count` of its level. `identity` is the result when `n` is zero. In that
case the call still records one node that writes it, so a reader of `output` orders after that
node as it would after any other writer.

`Combine` is a binary functor and must be trivially copyable, because a device kernel captures
it.

### `reduce(recorder, input, output, n, op)`

Takes the identity from `Combine::identity()`. The combiners of `combiners.hpp` have one; a
lambda does not and uses the overload above.

### `reduce(recorder, input, output, LateCount, op, identity)`

Plans the tree for `n.capacity()` and records a resolver node, one node per level and a closing
node. The resolver writes the live widths. Each level launches at the capacity of its level and
reads its live width on the device, so a live count below the capacity runs fewer work-items and
the graph does not recompile when the count changes. A live count of zero folds no level; the
closing node is then the one writer of `identity`.

## `segmented_reduce.hpp`

### `segmented_reduce(recorder, values, segment_offsets, output, segment_count, op, identity)`

`segment_offsets` is a CSR-style boundary array of `segment_count + 1` entries: segment `s`
covers `values[offsets[s], offsets[s + 1])` and `output[s]` receives its fold. This is the
scatter-accumulate shape of per-body contact impulses or per-vertex contributions.

One work-item folds one segment left to right, so there are no atomics and no combining across
work-items. The cost is load balance: a segment of ten thousand values and a segment of one take
one work-item each. The caller owns the layout and determinism is the contract, so the imbalance
stays visible; a split that evened it out would break the order.

| Argument | Rule |
| --- | --- |
| `Combine` | A binary functor; trivially copyable |
| `segment_offsets` | `segment_count + 1` non-decreasing entries, the last no larger than the length of the values window |
| `output` | `segment_count` entries |
| `identity` | The result of an empty segment |

### `segmented_reduce(recorder, values, segment_offsets, output, LateCount, op, identity)`

Records a resolver and one node launched at `segment_count.capacity()`. A live count below the
capacity runs fewer work-items; the fold of each live segment is the one the fixed-count overload
produces, and an output entry at or past the live count keeps its value.

## `prefix_scan.hpp`

`prefix_scan` plans the tree of `reduce` over `n.capacity()` and sweeps it twice.

The up-sweep is the tile fold of `reduce` over every level but the top, and it keeps the tile sums
of each level in scratch.

The down-sweep runs from the top level to level 0. The top level has no level above it, so one
work-item scans its tile, at most `K_REDUCE_TILE` values, from a base of zero. That scan yields
the grand sum, so it always runs: a live count of zero still has to publish `total = 0`. Below
the top, each tile starts from the exclusive prefix the level above wrote for it and walks its
values left to right. Level 0 writes `offsets` directly.

Level 0 stops at `offsets[live n - 1]`. A closing node copies the settled `total` into
`offsets[live n]`, so a CSR consumer reads the sentinel from `offsets` and needs no second
buffer. When the plan has one level, the top pass writes the sentinel itself and no closing node
is recorded. No host step runs between the sweeps.

| Argument | Rule |
| --- | --- |
| `counts` | At least `n.capacity()` elements |
| `offsets` | At least `n.capacity() + 1` elements, on the device of `counts` |
| `total` | At least one element; receives the grand sum |

A plan of one level (a capacity of 1 to `K_REDUCE_TILE`) allocates no sweep scratch. A zero-size
USM allocation returns null and the allocator treats null as a failure, so the allocation is
skipped, as `reduce` skips its own.

## `counting_sort.hpp`

`counting_sort` is a stable least-significant-digit radix argsort of `uint32` keys. It writes the
order to `indices`, the exclusive start of each bucket to `offsets`, the live element count to
`total` and, when `counts` is given, the size of each bucket.

| Argument | Rule |
| --- | --- |
| `keys` | At least `n.capacity()` elements; each live key is below the live key range |
| `indices` | At least `n.capacity()` elements; receives positions in the keys window |
| `offsets` | At least `key_range.capacity() + 1` elements |
| `total` | At least one element |
| `n` | The element capacity and the source of the live element count |
| `key_range` | The bucket capacity, not zero, and the source of the live bucket count |
| `counts` | Null, or at least `key_range.capacity()` elements |

`keys`, `indices`, `offsets` and `counts` sit on one device.

One resolver node resolves both counts, publishes `total` and fills the radix plan. Each digit
then records four nodes:

1. Histogram. One work-item per tile of `K_REDUCE_TILE` elements counts its digits into its own
   row, so no run has to clear the histogram.
2. Column scan. One work-item per bin replaces the counts of its column with their exclusive
   prefix over the tiles, in place, and writes the bin total.
3. Bin base. One work-item turns the bin totals into the start of each bin.
4. Placement. One work-item per tile writes its elements at the bin start plus its column
   prefix. Tiles cover ascending index ranges, so equal digits keep their order.

The offsets node runs one work-item per bucket plus the sentinel, each a lower bound over the
sorted keys. It reads no live bucket count: a search for a key past the live range lands on the
live element count, which is the sentinel. A count is the difference of two settled offsets, so
the counts node reads no live scalar either; past the live range both neighbours are the live
element count and the difference is zero.

With a capacity of zero elements the call records the resolver and one node that zeroes the
offsets and the counts.

## `scan_passes.hpp`, `sort_resolution.hpp` and `reduce_close.hpp`

These hold the arithmetic the recorded nodes of `prefix_scan`, `counting_sort` and `reduce` run,
as plain functions over pointers and values. The node lambdas only call them, so a host test
checks every zero-count case, every closing step and every node's sums without a runtime.

The refusal of a live count or key range above its capacity is not decided here. The runtime
resolves each `LateCount` and fails the run; the primitives only hand it `capacity()`. That
contract is tested once per primitive on a device, in the primitive's own test file.

## `radix_plan.hpp`

The digit count is fixed by `key_range.capacity()` when the call records, so the nodes of every
digit are in the graph. `fill_radix_plan` decides per run which of them do work. A digit above
the live key range gets a live width of zero for its four nodes and is skipped.

Placement alternates between `indices` and one scratch buffer. The plan gives each digit the flag
that says which way it writes, counted back from the last live digit, so the last digit that
runs always lands in `indices` whatever the live key range is. A sort planned for one digit never
needs the scratch buffer and does not allocate it.
