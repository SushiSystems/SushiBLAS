# Profiling and logging

**Status:** Open — written, not built; phases 1 to 6 and 8 building, phase 7 planned

**About:** What SushiBLAS tells SushiProfiler about its work, and where it logs a decision it took.

**Modules:** modules/foundation/profile, modules/foundation/cost, modules/engine/profiling, modules/operations/benchmark_harness, applications/benchmarks/device_ceilings

## Problem

SushiBLAS measured nothing. The benchmark harness timed record, plan and run together on the host. No operation knew its FLOP count, and the library could not say how close a kernel ran to its device's limits. A profile of SushiAI's inference run could show where time went on the device and not whether the time was well spent.

The logs had the opposite fault. Twenty-eight per-launch `DEBUG` records and fifteen task-body `TRACE` records restated what a profiler measures, while a device that fell back to an assumed cache size, a tile pin that was accepted and a failed cleanup of a partial file were silent.

## Solution

The decisions were taken by the orchestrator on the owner's delegation, and a later review amended them.

- A task states its cost where it is recorded. `TaskRecorder::insert` applies one rule from a table in the `cost` module to the shape facts the call site states, adds the bytes the operands declared, and passes the result to SushiRuntime as `NodeOptions::cost`. The runtime copies it and its device source writes `flops`, `bytes` and `dtype` on the span.
- A task with no cost states none. Absent means the source omits the attributes; zero is a stated zero.
- `roofline` is a generic analysis in SushiProfiler. It reads span attributes and ceiling facts and knows no kernel. SushiBLAS states the costs and the ceilings and implements no analysis.
- A body that submits several kernels hands every event to the runtime, so the span covers the whole body. The last stage alone would make FLOPs over time a wrong rate.
- The ceilings are measured, per dtype, through the path the spans come from, and stated in the record as facts keyed by the runtime's track name.
- The profiling front, the cost table and the registration live in three modules: `profile` and `cost` in the foundation tier, `profiling` in the engine tier. `profiling` does not depend on `engine`.
- Logging follows the rules of the `logging` skill: a fallback is stated once per device, an accepted pin once per process, a record per launch is removed.

## Literature review

None.

## Design

### Cost

`CostShape` is a `std::variant` of one struct per family: GEMM, convolution, elementwise, reduction, window, transform, matrix-vector, triangle, factorisation and copy. `cost_of` visits it once. A new family adds a struct and a rule; no call site changes. The conventions, the weights of each row and the audit of the bodies that submit more than once are in [`modules/foundation/cost/README.md`](../../../modules/foundation/cost/README.md).

### From a span to an IR node

A record call adds exactly one runtime rule. SushiAI reads `graph.node_count()` around a lowering and maps the range through `Graph::rule_registration`, so the join to an IR node needs no field on `TaskHandle`. `TaskRecorder::origin` labels the nodes recorded while a scope is open, and spans carry the label.

### Ceilings

`device_ceilings` times an FMA loop per dtype, a streaming copy and an empty kernel with each run at least 10 ms, warm-up runs discarded and the median of five. It works the device for three seconds first and takes a measurement again when the device slowed down in it. A CPU device's numbers are marked smoke-only. [`docs/reference/CEILINGS_FORMAT.md`](../../reference/CEILINGS_FORMAT.md) holds the file; the `profiling` module reads it and states the facts.

### Hardware reports

A kernel is tuned on the card its author owns. The hardware report brings back what it does on the cards of others. SushiCore owns the file, the collector, the rules and the page, and names no library and no maker; SushiBLAS supplies the programs and what they write.

- A benchmark program writes each row to a result stream beside its table, with raw samples on both clocks and the cost the nodes of the row stated. The report computes the share later, so a better rule judges an old file.
- `device_ceilings --survey` adds to the ceilings what tells a cache from a memory and a launch from a transfer: the read bandwidth, the copy bandwidth and the load latency at each working-set size, the rate of the matrix units, the round trip and the transfers. The ceilings file keeps its format.
- One process runs on one device, which `ONEAPI_DEVICE_SELECTOR` names. A driver that dies takes one program with it, and no program chooses a device. SushiSYCL has a variable of its own, `SY_DEVICE_FILTER`, which the device list does not state yet, so a report of a SushiSYCL build holds the first device of a machine alone.
- A device is at full speed while a row is timed, or the row says that it was not. A graphics card lowers its core and memory clock within seconds when a program gives it little to do, as recording and waiting between short kernels does, and a row then reads up to twice as slow as its kernel is. The harness therefore works the device before each row with matrix products, whose speed it knows, checks it after the row, and repeats the row once. The load has to compute and to move memory: multiply-adds alone leave the memory clock low.
- A program ends its stream with the best speed its device reached on that load. A program that another one shared the device with from its first row on has no better speed to compare with, and only the other programs of the report show it.
- `sb report kit` packs the built programs, because the person with the other card has no compiler. A kit carries an image for each architecture its tree was built for, and the HIP adapter and runtime when the tree's environment names them, since the loader does not look for that adapter on Windows.

The commands are described in [the guide](../../guides/HARDWARE_REPORTS.md) and the C++ side in [the harness README](../../../modules/operations/benchmark_harness/README.md).

### Alternatives set aside

A SushiBLAS source that annotates the runtime's spans needs a way for one source to read another's spans, which SushiProfiler does not have. Putting the cost in the eight task parameters leaves no free slot in GEMM. A `roofline` analysis in SushiBLAS cannot reach `sp record show` without `sp` linking every client.

## Phases

| Id | Phase | State |
| --- | --- | --- |
| 1 | The `profile` front and the options that compile it in or out | building |
| 2 | The `cost` module, the rules and their seams | building |
| 3 | The cost, the origin and the multi-event bodies reach the runtime | building |
| 4 | A test observer for the launch-width tests | building |
| 5 | The `profiling` module and `device_ceilings` | building |
| 6 | Zones, counters and the benchmark programs under a session | building |
| 7 | The kernel variant as a span attribute | planned |
| 8 | The logs of the launch probe, the tile pin, the fallback and the cleanup | building |
| 9 | A benchmark program's rows and a device's survey as a hardware report, and the `sb report` commands | built |

### Work

<!-- work:begin -->
- [2026_10_26_PROFILER_AND_LOG_ADOPTION](../../agent/2026_10_26_PROFILER_AND_LOG_ADOPTION/SPEC.md): 1, 2, 3, 4, 5, 6, 8
<!-- work:end -->

## Open questions

- The variant a GEMM ran as is an instant per launch. A fact written from inside a task body, joined to the node, needs a design on both sides: SushiProfiler's sources cannot read another source's spans.
- The ceilings file holds the HALF rate of the ordinary units, so `roofline` in SushiProfiler shows a GEMM on a matrix unit above its ceiling. The survey of a hardware report measures the matrix units; the file needs a version 2 to hold that rate.
- The overhead of the zones is not measured.
- On an RTX 3080 Ti a part of the samples of a kernel shorter than about 150 µs carries some 16 µs more on the device clock. The cause is unknown, and the median of such a row can jump between two runs. Neither the minimum nor more samples was better on every device.
