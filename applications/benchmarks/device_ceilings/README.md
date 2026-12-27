# device_ceilings

Measures what one device of the runtime can do, and writes it as `<device>.ceilings.json` or, with `--survey`, as the device's part of a [hardware report](../../../docs/guides/HARDWARE_REPORTS.md). A SushiProfiler record then states the numbers as facts, and the `roofline` analysis judges each kernel's achieved rate against them. The file's format is [`docs/reference/CEILINGS_FORMAT.md`](../../../docs/reference/CEILINGS_FORMAT.md).

```
sb bench device_ceilings -- --device 0 --out build/ceilings
```

Source: not compiled

| Option | Default | Holds |
| --- | --- | --- |
| `--device` | 0 | Index of the runtime device |
| `--out` | `.` | Folder the file is written into |
| `--runs` | 5 | Timed runs per ceiling; the ceiling is their median |
| `--warmup-ms` | 3000 | How long multiply-adds and a copy work the device before the first measurement. Each later one starts with a burst of about 20 ms, and with more until both the multiply-adds and the copy run at 85 % of their best speed, for twice this time at most. A card's own boost moves by 12 %. A burst after it checks the speed again, and a measurement the device slowed down in is taken again, three times in all at most |
| `--warmup` | 2 | Runs made and discarded right before the timed ones |
| `--min-span-ms` | 10 | The shortest device span a timed run may have; the work is scaled until it lasts this long |
| `--spread-limit` | 0.05 | The spread above which a measurement is repeated, up to three times |
| `--stream-mib` | 256 | Size of each buffer of the bandwidth kernel, and the least size a sweep of the memory ends at |
| `--list` | | Writes one line for each device of the machine and measures nothing |
| `--survey` | | `full` writes every property below, `drift` the FLOAT32 rate and the copy bandwidth; neither writes a ceilings file |

## What it measures

| Ceiling | Kernel | Work counted |
| --- | --- | --- |
| Compute, per dtype the device supports (`f32`, `f64`, `f16`) | Eight independent multiply-add chains per work-item, `4096` work-items per compute unit. HALF is measured with one half a step and with a pair of halves a step, and the higher rate counts: a unit that packs two halves into a word doubles only with the pair | 16 operations per work-item per iteration, 32 with pairs |
| Bandwidth | A copy between two buffers larger than every cache, back and forth, as many passes as the span needs: once inside one kernel and once with a kernel a pass, and the faster counts. On an RTX 3080 Ti one kernel stays near 700 GB/s, and the library's own copies reach 800 | The bytes read plus the bytes written |
| Launch floor | An empty kernel | The device time of one |

Each kernel runs as one node of a runtime graph on the chosen device, and the span comes from a `RunObserver` on the device clock, the path SushiProfiler's spans come from. The program prints the device, the driver, the build and the protocol, then one line `<name> <value> <unit>` per result.

The FLOAT64 rate of an RTX 3080 Ti reads low: 0.45 to 0.48 TFLOP/s on 2026-12-27, where `gemm` FLOAT64 4096 reached 0.60. The cause is not measured. The report names a kernel above its ceiling, so such a row shows it.

A CPU device's file is marked `smoke_only`: its numbers show that the program runs and are not a ceiling. The numbers that count come from the GPU.

## The survey

`--list` and `--survey` write a result stream (`modules/operations/benchmark_harness/README.md`) to the file `SUSHI_BENCH_RESULTS` names, or to standard output. `sb report collect` runs `--list` once, then on each device `--survey full` before the benchmarks and `--survey drift` after them, which shows a device that slowed down from heat.

`--list` refuses to run while `ONEAPI_DEVICE_SELECTOR` is set: it gives each device the selector that names it, and that counts the devices of a backend over the whole machine.

| Property | How it is measured |
| --- | --- |
| `compute` | The compute ceiling above, for each dtype the device supports |
| `matrix_compute` | The HALF rate of the device's matrix units: each work-group sums one block of C over and over through the matrix kernels of the library. The first policy the device, its image and its local memory serve, and whose sums come out right, is the one measured. A device without such units has no row |
| `copy_bandwidth` | The copy above at each working-set size, both buffers counted in the size; a set that fits the cache is copied inside one kernel alone, since launches would take most of the time; `drift` measures the largest |
| `read_bandwidth` | Every work-group reads the same set from a place of its own and wraps, at each power of two from 16 KiB to past the caches. A set that fits a cache is read from it by every compute unit at once |
| `access_latency` | One work-item follows a random cycle of 128-byte nodes through the set, at the same sizes. Each run goes on where the one before stopped, so a large set is never read from the lines the last run left in a cache. Address translation is in the number |
| `launch` | The launch floor above, in seconds |
| `round_trip` | An empty kernel submitted and waited for, on the host clock |
| `upload`, `download` | A copy between pinned host memory and the device, waited for, from 4 KiB to 64 MiB, on the host clock |

The copy and the read walk memory the same way (`working_set_walk.hpp`). A GPU moves four 32-bit words a work-item in groups of 256, a CPU one word a work-item in groups of its sub-group width. A copy shares its rows out, so it launches no more groups than the device runs at once; with more, a part of the set would be copied over and over while the rest waited. Neighbouring rows belong to neighbouring groups on a GPU and to one group on a CPU. The sweeps end at the largest of `--stream-mib` and four times the cache the driver reports, within a quarter of the device's memory.

One type measures one property behind `CharacteristicProbe`, and `probes_of` lists them; a new property is a new header and a line there. A probe that does not apply to the device is left out, and one that throws leaves an error line; the next one runs in both cases.

## Files

| File | Holds |
| --- | --- |
| `main.cpp` | The three modes, the orchestration and the file |
| `ceilings_options.hpp` | `Options` and `parse_options` |
| `ceilings_statistics.hpp` | `summarize`, the median and the spread |
| `span_observer.hpp` | `SpanObserver`, the span of the last run |
| `rate_protocol.hpp` | `measure_rate`, the measurement protocol, on any clock |
| `span_meter.hpp` | `SpanMeter`, one node timed on the device clock |
| `slowest_part.hpp` | `SlowestPart`, which compares each part of a burst with its own best time. In their sum the copy hid the core of an RTX 3080 Ti at 1,275 MHz of 1,900 |
| `mixed_load.hpp` | `MixedLoad`, the multiply-adds and the copy that bring the device to full speed; under multiply-adds alone an RTX 3080 Ti kept its memory at 5001 MHz of 9251 |
| `device_meter.hpp` | `DeviceMeter`, the measurements of the ceilings |
| `multiply_add_chains.hpp` | The compute kernel, and its element of one value and of a pair of halves |
| `working_set_walk.hpp` | `Walk` and `visit_walk`, how a memory kernel's launch covers a working set on a GPU and on a CPU |
| `copy_rate.hpp` | The copy kernel, its two ways to repeat and the rate over one working set |
| `characteristic_probe.hpp` | `CharacteristicProbe`, one property of a survey |
| `matrix_unit_probe.hpp`, `matrix_unit_probe.cpp` | `MatrixUnitProbe`, compiled apart because it includes the matrix kernels |
| `compute_probe.hpp`, `copy_bandwidth_probe.hpp`, `read_bandwidth_probe.hpp`, `access_latency_probe.hpp`, `launch_probe.hpp`, `round_trip_probe.hpp`, `transfer_probe.hpp` | The probe of each property |
| `working_set_sizes.hpp` | The sizes a sweep visits |
| `host_clock.hpp` | `host_nanoseconds`, a piece of work timed on the host |
| `device_survey.hpp` | `probes_of` and `run_survey` |
