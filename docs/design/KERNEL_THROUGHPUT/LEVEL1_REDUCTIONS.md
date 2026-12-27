# Level 1 reductions

A page of [kernel throughput](README.md). It holds phases 10 and 11 and the comparison of phase 3:
the Level 1 BLAS reductions, which reached 727 to 743 GB/s on `dot` but 221 to 542 GB/s on `asum`,
`nrm2` and `iamax` before them.

## Measured before these phases (RTX 3080 Ti)

16M elements, Release, from [the benchmarks](../../reference/BENCHMARKS.md). The device column is
the kernel span from a SushiProfiler record of 2026-12-15; the floor is the bytes read at 816 GB/s.

| Call | Wall | Device | cuBLAS | Floor |
| --- | --- | --- | --- | --- |
| `asum` FLOAT64 | 0.318 ms | 0.311 ms | 0.175 ms | 0.165 ms |
| `iamax` FLOAT64 | 0.345 ms | 0.340 ms | 0.184 ms | 0.165 ms |
| `nrm2` FLOAT64 | 0.607 ms | 0.600 ms | 0.334 ms | 0.165 ms |
| `nrm2` FLOAT32 | 0.125 ms | 0.116 ms | 0.102 ms | 0.082 ms |
| `iamax` FLOAT32 | 0.124 ms | 0.114 ms | 0.094 ms | 0.082 ms |

The family `sum` of the same FLOAT64 tensor takes 0.203 ms with the same compensated fold, so the
fold is not what holds `asum` at 0.318 ms. The difference is the reader:

- `reduce` reads a contiguous input through `ContiguousBlockReader`, 128-bit loads
  (`reduce_1d.hpp:1552`).
- The Level 1 calls go through `reduce_indexed` with a `StridedRead` per element
  (`leaf_term_reads.hpp`): a scalar load and a 64-bit `i * incx` for each term, even at
  `incx = 1`.

`nrm2` takes `ScaledSumOfSquares` (`reduce_1d.hpp`), which scales by a power of two that climbs
with the largest magnitude seen: per element a `fabs`, two comparisons, two multiplies and the
blocked compensated add, all on the FP64 pipe, which runs at 1/64 of the FLOAT32 rate. At about
6 such instructions an element it needs 0.43 ms of that pipe alone.

`iamax` compares magnitudes as floating-point values with a NaN test per element, also on the FP64
pipe for FLOAT64, and carries a 64-bit index beside each value.

## A contiguous reader (phase 10)

`reduce_indexed` takes the term read as a type, and `group_fold` lets a read that marks
`K_FOLDS_LANES` fold its own lane. At `incx = 1`, and `incy = 1` for `dot`, with every input
aligned to 16 bytes on a device that takes 128-bit loads, the real Level 1 calls pass a
`WideTermRead` (`wide_term_read.hpp`). A lane loads V elements of each input at wide index `v`,
from its global id by the launch's lane count, and folds component `c` into accumulator `c % 4`;
the last `n % V` elements go one at a time to accumulator 0 of lanes 0, 1 and on. `nrm2` reads a
complex input as `2n` contiguous reals; complex `asum`, `dot` and `iamax` keep `StridedRead`, as
every other stride does.

The strided walk gives element `i` to lane `i % lanes`, so a wide read changes which terms a lane
adds and in what order. The device bits of a launch move once, within the bound of its sum, as the
topic's Solution allows. The one-task shape folds in index order through the same element term,
so a CPU device keeps its bits.

## Magnitudes as integer keys (phase 3)

For a finite or infinite IEEE value, the bits with the sign cleared, read as an unsigned integer,
order the magnitudes as the values do. `iamax` compares those keys (`magnitude_key.hpp`):

- a NaN takes the key that never wins, except at index 0, where it takes the key that always wins,
  which is the rule of the reference BLAS: a NaN is chosen only when it is the first element;
- ties go to the lowest index, as now.

The answer is the one the present rule gives on every input, so the exact tests stand, and the
comparison runs on the integer pipe. A partial carries the key and the index, and the result is the
index.

## `nrm2` by Blue's algorithm (phase 11)

Blue's three accumulators (Blue 1978; the form LAPACK 3.10 adopted, Anderson 2017, ACM TOMS
Algorithm 978) keep small, middle and large terms apart with fixed scale factors, so no running
scale is updated. The range test reads the exponent bits as an integer against two constants, so
only the one multiply-add of the middle range reaches the FP64 pipe, and the blocked compensation
of phase 4 applies to the middle accumulator.

It changes the rounding of every `nrm2` result: the scaled update and Blue's sums do not round
alike. That is a change to what the library promises about `nrm2`, decided on 2026-12-15 as the
topic's Solution records.

The two range tests are one test since 2026-12-27, with the scaled sums behind one branch. A GPU
gains from it in FLOAT64, and a processor loses a little in FLOAT32 on long vectors. The owner ruled
that day that every device keeps the one fold, since a second one would hold the same sum twice.

## The shape on a processor

**Ruling: a processor takes the single pass below 16,384 elements and the two-stage fold from there
on.** Best of seven runs of 200 recorded and executed `sum` launches, 2026-08-03, on an OpenCL CPU
device with 12 compute units; lower is better:

| Elements | Single pass | Two stages |
| ---: | ---: | ---: |
| 1,024 | 7.2 ms | 10.7 ms |
| 4,096 | 8.3 ms | 10.3 ms |
| 16,384 | 10.1 ms | 10.4 ms |
| 32,768 | 13.4 ms | 10.4 ms |
| 65,536 | 19.7 ms | 9.9 ms |
| 262,144 | 53.6 ms | 11.8 ms |
| 1,048,576 | 195.7 ms | 16.6 ms |

The two are level at 16,384 elements, where `K_CPU_TWO_STAGE_MIN_ELEMENTS` stands.

## Targets

`asum` FLOAT64 ≤ 0.20 ms, `iamax` FLOAT64 ≤ 0.20 ms and FLOAT32 ≤ 0.100 ms, `nrm2` FLOAT64
≤ 0.22 ms and FLOAT32 ≤ 0.105 ms, 16M elements on the RTX 3080 Ti.
