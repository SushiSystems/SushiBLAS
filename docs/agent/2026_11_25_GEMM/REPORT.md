# GEMM speed: report

**Status:** Open — phase 3 built in debug and tested on 2026-12-05; its release build passed only after `GemmStore` was inlined, and the `Large` role is 1.9 times slower than in phase 2 until it takes `GemmInlinedFetch`; phase 4 written, built and timed in part; B-168 open

## Task 12: the candidate shapes on the YOLOv4 products

`sb run --type release benchmark_gemm_tiles -- --candidates`, five runs, on the RTX 3080 Ti
(`NvidiaSm86`, 80 compute units) at a power limit of 332.5 W, with no other build or GPU work on
the machine. Each run prints the harness's median of ten timed iterations after two warm-up
iterations; a cell below is the median of the five run medians in ms, with the lowest and the
highest of them in brackets. Every product is FLOAT32, RowMajor, in the transposes SushiAI gives
it, and runs `gemm_local_tiled` alone, without depth slices. The run predates the `Large` role:
its `Large` column is the 128 x 128 shape with the `Staged` pipeline, now `GemmStagedTile` of
`Large`, and its `Large Prefetched` column is what the `Large` role compiles to.

| Product | Balanced | Balanced Prefetched | Wide | Wide Prefetched | Large | Large Prefetched |
| --- | --- | --- | --- | --- | --- | --- |
| dW 256 x 1152 x 11552 | 3.720 (3.272–3.774) | 3.801 (3.679–4.270) | 3.530 (3.422–3.662) | 3.381 (3.113–3.535) | 2.836 (2.764–3.372) | 2.223 (2.157–2.452) |
| dW 64 x 288 x 184832 | 101.875 (100.991–102.934) | 102.744 (101.700–103.712) | 109.953 (109.265–113.408) | 103.617 (102.652–105.130) | 41.229 (40.952–41.588) | 42.049 (41.518–42.958) |
| dW 256 x 2304 x 2888 | 0.871 (0.846–0.929) | 0.880 (0.852–0.891) | 0.843 (0.825–0.869) | 0.851 (0.824–0.862) | 0.737 (0.711–0.744) | 0.586 (0.562–0.596) |
| dW 512 x 2304 x 2888 | 0.996 (0.969–1.014) | 1.011 (0.985–1.026) | 1.208 (1.193–1.257) | 1.285 (1.276–1.309) | 0.751 (0.735–0.780) | 0.604 (0.587–0.612) |
| dW 128 x 1152 x 11552 | 3.324 (3.280–3.469) | 3.337 (3.327–3.426) | 3.136 (3.085–3.171) | 3.130 (3.101–3.174) | 2.847 (2.824–2.872) | 2.225 (2.214–2.305) |
| dW 1024 x 4608 x 722 | 1.171 (1.165–1.243) | 1.217 (1.200–1.253) | 1.281 (1.272–1.626) | 1.367 (1.335–1.670) | 0.835 (0.804–0.910) | 0.696 (0.685–0.840) |
| dW 64 x 64 x 184832 | 51.260 (51.063–53.074) | 51.841 (51.645–52.421) | 107.935 (107.793–120.182) | 103.359 (102.129–113.011) | 38.210 (37.938–41.327) | 41.888 (41.639–46.493) |
| dW 32 x 64 x 184832 | 100.812 (99.490–101.867) | 100.225 (99.909–106.648) | 107.244 (106.223–123.532) | 102.136 (102.034–103.674) | 38.722 (38.065–39.143) | 41.584 (41.330–42.192) |
| dW 27 x 32 x 739328 | 613.379 (612.481–620.378) | 619.025 (615.668–620.976) | 550.043 (548.428–553.028) | 532.626 (530.378–539.608) | 156.033 (155.480–160.860) | 173.043 (172.128–178.276) |
| F 722 x 1024 x 4608 | 1.884 (1.842–1.915) | 1.880 (1.857–1.912) | 2.500 (2.492–2.538) | 2.503 (2.491–2.546) | 1.123 (1.115–1.132) | 0.973 (0.954–1.004) |
| F 2888 x 512 x 2304 | 1.730 (1.705–1.781) | 1.752 (1.732–1.796) | 2.137 (2.127–2.198) | 2.281 (2.192–2.341) | 1.188 (1.172–1.203) | 0.994 (0.979–1.042) |
| F 2888 x 256 x 2304 | 0.797 (0.776–0.808) | 0.797 (0.781–0.861) | 1.272 (1.248–1.281) | 1.285 (1.270–1.422) | 0.610 (0.591–0.622) | 0.518 (0.497–0.574) |
| dX 4608 x 722 x 1024 | 2.003 (1.952–2.402) | 2.056 (2.016–2.319) | 1.942 (1.886–2.332) | 1.981 (1.959–2.391) | 0.772 (0.723–0.864) | 0.775 (0.744–0.866) |
| dX 2888 x 2304 x 512 | 1.316 (1.284–1.709) | 1.357 (1.319–1.914) | 1.581 (1.542–1.814) | 1.638 (1.613–1.655) | 0.840 (0.833–0.896) | 0.757 (0.742–0.789) |
| dX 11552 x 1152 x 128 | 0.790 (0.756–0.800) | 0.795 (0.771–0.850) | 0.895 (0.883–0.945) | 0.920 (0.895–0.933) | 0.517 (0.498–0.527) | 0.507 (0.485–0.539) |

The four products with K of 184 832 or more run through depth slices in a training step, so
their rows here time a kernel the step does not launch for them. Over the other eleven:

| Shape | Sum, ms |
| --- | --- |
| Balanced | 18.602 |
| Balanced Prefetched | 18.883 |
| Wide | 20.325 |
| Wide Prefetched | 20.622 |
| Large | 13.056 |
| Large Prefetched | 10.858 |

## What the numbers show

- The 128 x 128 shape with the `Prefetched` pipeline is the fastest shape on every product with
  K ≤ 11 552, 1.49 to 2.58 times as fast as `Balanced`, and 1.71 times over their sum.
- The `Prefetched` pipeline moves `Large` (13.056 ms to 10.858 ms over the eleven) and does not
  move `Balanced` (18.602 ms to 18.883 ms) or `Wide`. A `Balanced` group has 64 work-items, so
  more groups share a unit and hide the load latency without it; the 256-item `Large` group
  does not.
- `Wide` is slower than `Balanced` on seven of the eleven products and at most 1.06 times as
  fast on the other four.
- On the four deep products (K of 184 832 or more) a single 256-item group, the `Large` column, is 1.34 to 3.93 times as
  fast as a 64-item one: 1.34 on dW 64 x 64 x 184 832, 2.47 on dW 64 x 288 x 184 832, 2.60 on
  dW 32 x 64 x 184 832 and 3.93 on dW 27 x 32 x 739 328. The row dW 64 x 64 x 184 832 is the
  low end, so the depth-sliced path gains from the `Large` shape unevenly; that path still
  slices `Balanced` only.

## Kept and reverted

The pipeline parameter is kept: it moves the number of the shape that would ship. The fetch and
deposit split, the vector deposit and the 32-bit vector fetch are kept, since every shape runs
through them; they were not measured apart from the pipeline, so their own share of the gain is
not known.

## The owner's ruling

On 2026-11-30 the owner made the 128 x 128 `Prefetched` shape the `Large` role (PLAN.md,
decision 12).

## Binary size

`benchmark_gemm.exe`, Release, which launches every role of every dtype through the engine:
10 623 488 bytes before the `Large` role and 13 075 968 after it, 2 452 480 bytes or 23 % more.

## Task 14: the tuner on sm_86

`sb run --type release benchmark_gemm_tiles`, three runs, square products, ColumnMajor. The GPU
showed 44 % to 54 % use from desktop programs at the start of two of the runs, so the spread is
wide; the winner of each FLOAT32 class was the same in all three. Median ms, with the three runs'
range:

| Order | Balanced | Wide | Compact | Large |
| --- | --- | --- | --- | --- |
| 128 | 0.078 (0.050–0.085) | 0.068 (0.061–0.083) | 0.031 (0.031–0.039) | 0.072 (0.059–0.078) |
| 256 | 0.087 (0.075–0.106) | 0.119 (0.091–0.132) | 0.047 (0.038–0.056) | 0.084 (0.083–0.090) |
| 512 | 0.175 (0.139–0.274) | 0.187 (0.149–0.190) | 0.083 (0.082–0.092) | 0.134 (0.117–0.143) |
| 1024 | 0.428 (0.383–0.440) | 0.470 (0.405–0.500) | 0.582 (0.498–0.587) | 0.288 (0.249–0.290) |
| 2048 | 4.337 (3.749–6.009) | 4.294 (3.780–4.384) | 4.929 (4.163–4.985) | 2.063 (1.778–2.191) |
| 4096 | 25.657 (20.812–31.000) | 25.329 (22.198–28.549) | 33.508 (28.875–36.316) | 13.087 (11.129–17.339) |

The tuner printed `Small Compact` and `Large Large` for `NvidiaSm86` FLOAT32 in every run, and
those two entries are now `K_GEMM_TILE_TABLE`. The small class was timed on squares only; the
deep YOLOv4 products of that class were not timed under `Compact`.

The tuner printed `Core::DataType::FLOAT32`, the dtype's display name, where an entry needs the
enumerator `Float32`, so no line it printed compiled; it now prints the enumerator.

## The role and the table on `benchmark_gemm`

`sb run --type release benchmark_gemm`, five runs with `SB_GEMM_TILE=Balanced` interleaved with
five without a pin, one binary. The GPU showed 21 % to 53 % use from desktop programs at the
start of the pairs. Median ms of the five, with their range:

| Product | Balanced pin, ms | Chooser, ms | Ratio |
| --- | --- | --- | --- |
| dW 256x1152x11552 | 1.981 (1.929–2.327) | 1.917 (1.910–2.188) | 1.03 |
| dW 64x288x184832 | 2.568 (2.471–3.288) | 2.515 (2.458–2.828) | 1.02 |
| dW 256x2304x2888 | 1.127 (1.115–1.132) | 1.135 (1.107–1.138) | 0.99 |
| dW 512x2304x2888 | 1.554 (1.538–1.598) | 1.552 (1.540–1.732) | 1.00 |
| dW 128x1152x11552 | 1.263 (1.236–1.318) | 1.303 (1.255–1.394) | 0.97 |
| dW 1024x4608x722 | 1.169 (1.160–1.209) | 0.698 (0.683–0.712) | 1.67 |
| dW 64x64x184832 | 0.713 (0.703–0.821) | 0.727 (0.696–0.754) | 0.98 |
| dW 32x64x184832 | 0.798 (0.788–0.826) | 0.796 (0.769–0.835) | 1.00 |
| dW 27x32x739328 | 2.625 (2.553–3.132) | 2.749 (2.565–2.989) | 0.95 |
| F 722x1024x4608 | 2.125 (2.031–2.498) | 2.148 (2.085–2.201) | 0.99 |
| F 2888x512x2304 | 1.733 (1.720–2.046) | 1.017 (0.995–1.079) | 1.70 |
| F 2888x256x2304 | 1.306 (1.276–1.441) | 1.291 (1.281–1.368) | 1.01 |
| dX 4608x722x1024 | 2.078 (1.972–3.919) | 0.771 (0.759–0.783) | 2.70 |
| dX 2888x2304x512 | 1.307 (1.292–1.464) | 0.765 (0.754–0.780) | 1.71 |
| dX 11552x1152x128 | 0.773 (0.767–0.802) | 0.516 (0.494–0.583) | 1.50 |
| Sum | 23.120 | 19.900 | 1.16 |

The sum fell 1.16 times. The rows that moved run the tiled kernel unsliced, `Large` from the
table; the rest go through depth slices, which still summed on `Balanced` (decision 14).

## Slices on `Large`

The same ten runs after `plan_gemm_depth_slices` cut its slices for the densest admitted shape,
`Large` on sm_86. The GPU showed 0 % to 46 % use from desktop programs at the start of the pairs.
The middle column is the previous section's chooser column.

| Product | Balanced pin, ms | Role and table, ms | Slices on `Large`, ms | Ratio to the pin |
| --- | --- | --- | --- | --- |
| dW 256x1152x11552 | 1.926 (1.908–1.957) | 1.917 | 1.521 (1.508–1.577) | 1.27 |
| dW 64x288x184832 | 2.479 (2.447–2.551) | 2.515 | 2.354 (2.340–2.516) | 1.05 |
| dW 256x2304x2888 | 1.139 (1.119–1.154) | 1.135 | 1.247 (1.244–1.341) | 0.91 |
| dW 512x2304x2888 | 1.556 (1.536–1.643) | 1.552 | 1.598 (1.579–1.813) | 0.97 |
| dW 128x1152x11552 | 1.295 (1.226–1.364) | 1.303 | 1.181 (1.159–1.263) | 1.10 |
| dW 1024x4608x722 | 1.163 (1.150–1.169) | 0.698 | 2.065 (2.061–2.261) | 0.56 |
| dW 64x64x184832 | 0.758 (0.696–0.845) | 0.727 | 1.011 (0.984–1.032) | 0.75 |
| dW 32x64x184832 | 0.808 (0.786–0.842) | 0.796 | 0.954 (0.935–0.982) | 0.85 |
| dW 27x32x739328 | 2.595 (2.536–2.705) | 2.749 | 2.548 (2.518–2.596) | 1.02 |
| F 722x1024x4608 | 2.144 (2.060–2.169) | 2.148 | 1.572 (1.529–1.828) | 1.36 |
| F 2888x512x2304 | 1.707 (1.687–1.710) | 1.017 | 1.631 (1.613–1.669) | 1.05 |
| F 2888x256x2304 | 1.282 (1.257–1.337) | 1.291 | 1.270 (1.246–1.331) | 1.01 |
| dX 4608x722x1024 | 1.971 (1.954–1.986) | 0.771 | 1.822 (1.798–2.025) | 1.08 |
| dX 2888x2304x512 | 1.301 (1.283–1.313) | 0.765 | 0.752 (0.743–0.771) | 1.73 |
| dX 11552x1152x128 | 0.768 (0.759–0.780) | 0.516 | 0.495 (0.493–0.506) | 1.55 |
| Sum | 22.892 | 19.900 | 22.021 | 1.04 |

The products sliced on `Balanced` before gained up to 1.36 times (F 722 x 1024 x 4608, 2.144 ms
to 1.572 ms), but `Large`'s fewer tiles left three products that ran unsliced below the
`compute_units * 4` groups the plan aims for, so they were sliced too and lost: dW
1024 x 4608 x 722 went from 0.698 ms to 2.065 ms, dX 4608 x 722 x 1024 from 0.771 ms to
1.822 ms, F 2888 x 512 x 2304 from 1.017 ms to 1.631 ms. The plan counts four groups per unit
from local memory, while a 256-item `Large` group holds more registers than four fit; that count
was not measured. The densest default was reverted to `Balanced`; the pin still picks the
sliced shape.

The four products with K of 184 832 or more take 6.9 ms of the 22 ms. Their outputs are 27 x 32
to 64 x 288, so a 64 x 64 or 128 x 128 tile wastes most of its lanes, and dW 27 x 32 x 739328
moves its 175 MB of operands at about 70 GB/s.

## Slices on `Compact`

Five runs of `benchmark_gemm` with `SB_GEMM_TILE=Compact` on the same build, so the sliced path
summed its slices in 32 x 32 tiles. Medians, with the range of the five runs; one run in five
was slowed by desktop load, which the wide ranges of four rows show.

| Product | Balanced pin, ms | `Compact` pin, ms |
| --- | --- | --- |
| dW 256x1152x11552 | 1.926 | 2.063 (1.859–5.413) |
| dW 64x288x184832 | 2.479 | 3.373 (2.995–19.228) |
| dW 256x2304x2888 | 1.139 | 0.836 (0.801–0.951) |
| dW 512x2304x2888 | 1.556 | 1.627 (1.563–1.843) |
| dW 128x1152x11552 | 1.295 | 1.417 (1.332–1.696) |
| dW 1024x4608x722 | 1.163 | 1.614 (1.535–1.781) |
| dW 64x64x184832 | 0.758 | 0.818 (0.753–1.228) |
| dW 32x64x184832 | 0.808 | 0.663 (0.533–5.738) |
| dW 27x32x739328 | 2.595 | 0.763 (0.704–3.477) |
| F 722x1024x4608 | 2.144 | 2.068 (2.002–2.194) |
| F 2888x512x2304 | 1.707 | 1.838 (1.646–1.925) |
| F 2888x256x2304 | 1.282 | 1.094 (0.981–1.181) |
| dX 4608x722x1024 | 1.971 | 1.300 (1.150–1.373) |
| dX 2888x2304x512 | 1.301 | 1.446 (1.408–1.579) |
| dX 11552x1152x128 | 0.768 | 0.807 (0.801–0.831) |
| Sum | 22.892 | 21.727 |

dW 27 x 32 x 739328 fell from 2.595 ms to 0.763 ms with nothing changed but the tile: 27 x 32
fills one 32 x 32 tile and a third of one 64 x 64 tile, so the loss on these products is idle
cells, not K. That is the case for decision 15's streamed kernel, which keeps every cell of a
thin C busy without a tile.

## The streamed kernel

Five interleaved runs of `benchmark_gemm` on 2026-12-01: unpinned, where slicing was decided on
`Balanced`, thin products were summed by a kernel that streamed each slice from global memory
and the rest by `Large`; then pinned to `Balanced` and to `Compact`. Medians with the range of
five runs; desktop programs used 4 % to 53 % of the GPU between runs.

| Product | Unpinned, ms | Balanced pin, ms | Compact pin, ms |
| --- | --- | --- | --- |
| dW 256x1152x11552 | 1.520 (1.513–1.536) | 1.917 (1.900–1.960) | 1.801 (1.785–1.834) |
| dW 64x288x184832 | 8.701 (8.451–8.846) | 2.426 (2.413–2.443) | 2.778 (2.769–2.834) |
| dW 256x2304x2888 | 1.240 (1.226–1.267) | 1.113 (1.086–1.182) | 0.771 (0.768–0.773) |
| dW 512x2304x2888 | 1.585 (1.574–1.619) | 1.510 (1.499–1.762) | 1.519 (1.517–1.526) |
| dW 128x1152x11552 | 1.177 (1.168–1.237) | 1.243 (1.233–1.289) | 1.240 (1.233–1.302) |
| dW 1024x4608x722 | 0.678 (0.674–0.718) | 1.142 (1.141–1.182) | 1.474 (1.464–1.519) |
| dW 64x64x184832 | 2.110 (2.081–2.154) | 0.684 (0.670–0.774) | 0.609 (0.583–0.638) |
| dW 32x64x184832 | 1.194 (1.188–1.211) | 0.784 (0.759–0.867) | 0.470 (0.435–0.494) |
| dW 27x32x739328 | 1.454 (1.438–1.497) | 2.572 (2.555–2.661) | 0.614 (0.603–0.634) |
| F 722x1024x4608 | 1.541 (1.538–1.566) | 2.034 (1.991–2.185) | 1.816 (1.801–1.821) |
| F 2888x512x2304 | 0.991 (0.981–1.007) | 1.696 (1.685–1.728) | 1.568 (1.556–1.574) |
| F 2888x256x2304 | 1.234 (1.222–1.265) | 1.278 (1.237–1.379) | 0.938 (0.931–0.941) |
| dX 4608x722x1024 | 0.756 (0.748–0.791) | 1.948 (1.941–2.043) | 1.053 (1.045–1.063) |
| dX 2888x2304x512 | 0.747 (0.739–0.785) | 1.286 (1.275–1.311) | 1.258 (1.237–1.283) |
| dX 11552x1152x128 | 0.493 (0.490–0.510) | 0.762 (0.757–0.798) | 0.683 (0.680–0.686) |
| Sum | 25.421 | 22.395 | 18.592 |

The streamed kernel lost every thin row, 64 x 288 by 3.6 times against `Balanced`: with no tile,
no element of A or B is reused across the cells of C, so each work-item reads its own operands
from global memory. It was removed (`PLAN.md`, decision 15). Deciding on `Balanced` held: the
eleven other rows took 11.96 ms unpinned against 15.93 ms pinned to `Balanced`.

The best shape of each row among the three columns sums to 15.24 ms. Unpinned with `Compact` on
the three C within one `Balanced` block, the rows are expected near 16.0 ms; that is not yet
measured. Neither reaches RW-168's 11.56 ms: the best row, dX 2888 x 2304 x 512, moves 9.1 TFLOP/s,
about a quarter of the card's 34 TFLOP/s FLOAT32 peak, so the next gain is inside the tiled kernel, not in the
choice of shape.

## Open

- Task 17: build, run the GEMM tests and measure the 15 rows unpinned, five runs.
- Task 15: the YOLOv4 step.
- Task 32: build, test and measure the 15 rows after phase 3.

## Phase 3, built on 2026-12-05

One `sb build`, one `sb test -j 7` and five runs of `sb run --type release benchmark_gemm` on the
RTX 3080 Ti, no pin set. The build passed. The test run had no failure in its 70 programs; two
kernel-tier cases, `Medium_SYCLGemm.FloatAndAZeroBetaMatchTheReference` and
`Medium_SYCLGemmPackedEntry.TheEntryPointWithScratchMatchesTheReference`, took 7.7 s and 7.6 s
alone against the medium limit of 5 s and are exempt under B-192. Whether phase 3 made them slower
is not known: no earlier timing of the two was kept.

The five runs did not measure phase 3. `sb run` runs the program that is built and builds nothing,
and the release `benchmark_gemm.exe` of that day was the one built on 2026-12-01, from the phase 2
source. Their sums, 17.740, 17.535, 17.674, 17.615 and 17.670 ms, median 17.67 ms, are the phase 2
kernel with the `Compact` slice shape of decision 14: 1.13 times as fast as the 19.900 ms of the
unsliced phase 2 run, and 1.53 times the 11.56 ms B-168 asks for.

The phase 3 source did not compile in release. The store of C had moved from the kernel loop into
`GemmStore::operator()`, the compiler did not inline that call, and the two `#pragma unroll` of the
store loop failed under `-Werror` (`loop not unrolled`, 16 times in `symm.cpp`). With the two
pragmas removed it compiled and the fifteen rows summed to about 206 ms, one run, with the GPU at a
75 percent power limit. `GemmStore::operator()` is now `[[gnu::always_inline]]` and the pragmas are
back. On that build, at a 100 percent power limit, the eleven rows with K at most 11 552 sum to
18.06 ms on `Balanced`, 19.84 ms on `Wide` and 13.03 ms on `Large Staged`, medians of five runs, against
18.60, 20.33 and 13.06 ms in the phase 2 table above. The `Large` role, which is `Large Prefetched`,
sums to 20.47 ms against 10.86 ms: phase 3 made it 1.9 times slower, and the fifteen rows of
`benchmark_gemm` sum to 29.08 ms in one run. `Large Inlined` of phase 4 sums to 8.99 ms.
Task 23 has a Small test of the rule, `Small_GemmSplitRule`, and none of the recorded description:
`HostGraphProbe::recorded_tasks()` does not expose a task's split, and `prepare_gemm` takes no
profile, so a host test cannot lease slice scratch.

## Phase 4: where the cycles go, read from the source

Read on 2026-12-05 from the source and from the code DPC++ generates for sm_86. Nothing here was
run on the GPU, so no line below is a speed.

### Per K tile and work-item, FLOAT32

Counted from the shape constants, and for the five rows marked with a register count, from the
SASS of one scratch translation unit (below). "Global" is the 128-bit loads the source asks for;
the SASS of each row reads every one of them as four 32-bit loads behind a call. "Local stores" is
the vector deposit, with the element deposit in brackets for an operand whose contiguous axis is
not the tile's.

| Kernel | Items | Block | K | FMA | Local loads (128-bit) | Floats read per 64 FMA | Global A + B | Local stores A + B | Barriers | Registers, stack |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Balanced` | 64 | 64 x 64 | 16 | 1024 | 64 | 16 | 4 + 4 | 4 + 4 (16 + 16) | 2 | 239, 264 B |
| `Wide` | 128 | 128 x 64 | 32 | 2048 | 128 | 16 | 8 + 4 | 8 + 4 (32 + 16) | 2 | 255, 480 B, spills |
| `Compact` | 64 | 32 x 32 | 16 | 256 | 32 | 32 | 2 + 2 | 2 + 2 (8 + 8) | 2 | 254 |
| `Large` | 256 | 128 x 128 | 16 | 1024 | 64 | 16 | 2 + 2 | 2 + 2 (8 + 8) | 2 | 125, 488 B |
| `Large` with `GemmInlinedFetch` | 256 | 128 x 128 | 16 | 1024 | 64 | 16 | 2 + 2 | 2 + 2 (8 + 8) | 2 | 199, 264 B |
| Boehm, kernel 6, two BK = 8 tiles | 256 | 128 x 128 | 16 | 1024 | 64 | 16 | 2 + 2 | 8 scalar + 2 | 4 | not read |
| salykova, two BK = 8 tiles | 256 | 128 x 128 | 16 | 1024 | 64 | 16 | 2 + 2 | double-buffered | 2 | not read |

The compute loop is not the defect. The SASS of every row holds 1024 FFMA (256 in `Compact`) and
64 LDS.128 (32) per K tile, in the ratio of Boehm's and salykova's kernels, with one to seven
loads between runs of three to a hundred FMAs. Every `kk` and fragment offset is an immediate on one base register, so
`Indexing::fragment_coord` and the 64-bit indexing cost nothing inside the loop. The A and B
fragment reads of a 32-lane sub-group touch two and sixteen neighbouring 16-byte vectors at
`Large` (four and eight at `Balanced`), with no bank conflict. At `Large` the element deposit of
a RowMajor NoTrans A or Trans B lands a sub-group on four tile rows 4 x 132 elements apart, which
puts two lanes on one bank; it is eight or sixteen scalar stores per K tile, small beside the
1024 FMAs.

What the source does not show is in the generated code:

1. **The fetch of `Large` is a function call and its share lives on the stack.** The
   `fetch_tiles` lambda is not inlined: it has two call sites under `GemmPrefetchedPipeline`.
   The `StagedShare` whose address it takes is then a stack object, so each fetch stores its
   sixteen floats to local memory before it returns, and the kernel reads them back (49
   `ld.local.b32` per loop body). The store needs the loaded value, so the thread waits for
   its global loads inside the fetch, before the compute loop: the prefetch does not overlap.
2. **Every 128-bit global load is four 32-bit loads behind a call.** `load_lanes` casts the
   pointer with `sycl::address_space_cast`, which lowers to a call of
   `__spirv_GenericCastToPtrExplicit_ToGlobal` that the device link does not inline; the
   returned pointer carries no alignment, so the vector load is split. `Balanced` makes 8 such
   calls per K tile, `Wide` 12.
3. **The kernel body of `Balanced` and `Wide` is a function, not the entry.** Its closure is
   then read through a generic pointer: 137 64-bit loads from it per loop body at `Balanced`,
   201 at `Wide`, which the shared-memory stores between them keep from being hoisted.
4. **No kernel carries launch bounds, and ptxas spends up to 255 registers.** `Balanced` takes
   239 and `Compact`, with sixteen accumulators, 254: four groups of 64 work-items, eight warps,
   fit one SM, two per scheduler. `Wide` spills. Only `Large`, at 125, fits sixteen warps.

The register counts move with the rest of the translation unit: `GemmThinWideTile<float, 16>`
took 184 registers in a unit of sixteen kernels and 254 in a unit of four. They are the counts of
the scratch unit, not of the library build.

### Reading the generated code without building the library

The toolchain compiles one scratch file through the same device pipeline as the build in 6 to
30 seconds. With the release flags of `tests/kernels/blas_seam_kernels/sycl/level3/test_gemm.cpp`
from `build/default-release/compile_commands.json`, `-fsycl-targets` narrowed to
`nvidia_gpu_sm_86`, and a file that instantiates `gemm_local_tiled<float, Shape>`:

```
clang++ <release flags> -fsycl-targets=nvidia_gpu_sm_86 -c probe.cpp -o probe.o
clang++ -fsycl -fsycl-targets=nvidia_gpu_sm_86 -Xarch_device -O3 -fsycl-link probe.o -o dev.o -save-temps=obj -v
cuobjdump -sass probe-nvptx64-sm_86-<hash>.o
```

The second command prints ptxas's register and stack lines and leaves the PTX as
`probe-nvptx64-sm_86-<hash>.s`; its host step then fails on an assembler directive, after the
device code is written. `-fsycl-device-only -S` alone gives LLVM IR, not PTX. `SYCL_DUMP_IMAGES`
needs the program to run, and `clang-offload-extract` on `benchmark_gemm_tiles.exe` writes
images larger than the scratch limit, so neither was used.

The local-memory loads are vectorised: `ld.shared.v4.b32` in PTX, `LDS.128` in SASS, 64 per K
tile at `Balanced` and `Large`.

### The fix written, behind a parameter

`GemmInlinedFetch` (`level3/gemm_tile_fetch.hpp`) inlines the fetch into the loop and reads 16
bytes as one aligned copy. Under it the `Large` loop holds 4 `ld.v4.b32` per K tile, no call and
no local-memory share; `Balanced` holds 8 `ld.v4.b32` and no call. It also raises `Large` from
125 to 199 registers and leaves `Balanced` at 239. Items 3 and 4 are not fixed: copying the
captured values into the fetch lambda removed the closure reloads and took every kernel to 255
registers with spills, so it was reverted. `GemmCalledFetch`, the default, compiles to the same
SASS counts as the kernel before this phase.

### Hypotheses, to be measured

| Id | Hypothesis | Evidence | Confirmed when | Refuted when |
| --- | --- | --- | --- | --- |
| H1 | With the share in registers, the prefetch overlaps, and `Large Inlined` beats `Large` | Item 1; `Large Prefetched` beat `Large Staged` by 1.20 times over the eleven rows although its fetch blocks | `Large Inlined` sums below `Large` over the eleven rows by more than the spread | The sum is within the spread or above it: the halved occupancy (199 registers) costs more than the overlap gains |
| H2 | One 128-bit load and no call speed the staged shapes | Item 2 | `Balanced Inlined` sums below `Balanced` | Within the spread |
| H3 | CLBlast's tuned shapes beat `Large` on some YOLOv4 products | CLBlast's tuning for the 3080 Ti, 3080 and 3090 | A `ThinWide`, `HalfLarge` or `DenseSmall` row beats `Large` on a product by more than the spread | No row does |
| H4 | A K depth other than 16 suits `Large` | Boehm and salykova use 8; K 32 halves the barriers per FMA | `Large K8` or `Large K32` sums below `Large` | Neither does |
| H5 | Capping registers so two groups fit an SM speeds `Balanced`, `Wide`, `Compact` and `Large Inlined` | Item 4 | Not testable with what is written: the lambda rejects `[[intel::min_work_groups_per_cu]]`, and a ptxas register cap is a build option, the owner's | — |

## Phase 4, measured on 2026-12-05 and 2026-12-06

Every number here is FLOAT32 on the RTX 3080 Ti, release, with the card at its full power limit of
350 W and no other program drawing on it; a run made while a game held the card was discarded.

`benchmark_gemm_tiles -- --candidates`, medians of five runs, summed over the eleven YOLOv4 rows
with K at most 11 552, in ms:

| Shape | Sum |
| --- | --- |
| `Balanced`, called fetch | 18.40 |
| `Balanced`, inlined fetch | 9.37 |
| `Large` of phase 3: 16-deep, prefetched, called fetch | 20.90 |
| `Large`, 16-deep, prefetched, inlined fetch | 9.26 |
| `Large`, 8-deep, prefetched, inlined fetch | 7.81 |
| `GemmDenseSmallTile`, 16-deep, staged, called fetch | 8.08 |
| `GemmDenseSmallTile`, 16-deep, prefetched, inlined fetch | 6.84 |
| The best shape per product | 5.74 |

The inlined fetch halves the time of a shape of 8 x 8 per work-item, so H1 holds: the call to the
fetch was the larger cost. The 64 x 64 block on 256 work-items wins eight of the fifteen products
and the 8-deep `Large` seven.

The owner ruled on 2026-12-05: `Large` takes the 8-deep K tile and the inlined fetch, and the
64 x 64 block on 256 work-items joins the catalog as the role `Dense`. `benchmark_gemm_tiles`
without arguments then named `Dense` for the small class and `Large` for the large one, and the
table holds both. On squares, one run, in ms: 512, `Dense` 0.054 against `Compact` 0.089; 1024,
`Large` 0.203 against `Balanced` 0.425; 4096, `Large` 8.17, which is 16 818 GFLOP/s, against
`Wide` 21.73.

`benchmark_gemm`, the fifteen rows through the library, summed, in ms: 13.59 with the table,
median of five runs; 11.96 with `SB_GEMM_TILE=Dense`, 15.47 with `Large` and 18.72 with `Compact`,
medians of three. B-168 asks for 11.56 and phase 2 reached 17.67.

### What the library adds over the kernel

Five of the eleven shallow rows run more than twice as long through the library as their best
shape runs alone, because `plan_gemm_depth_slices` still slices them: 256 x 2304 x 2888 takes
1.16 ms sliced and 0.33 ms as one `Dense` launch, 512 x 2304 x 2888 takes 1.43 ms and 0.42 ms as
one `Large` launch. With `K_MIN_SLICE_DEPTH` raised from 256 to 8192 as an experiment, which
leaves every row with K at most 11 552 unsliced, those two rows took 0.42 and 0.43 ms through the
library, and F 722 x 1024 x 4608 took 0.70 ms against 1.34 ms. The same experiment made the three
rows of one output tile slower, 1.26 to 1.29 ms against 0.47 to 0.64 ms, since it leaves them fewer
slices, and it sent 256 x 1152 x 11552 to `gemm_depth_split`, 1.78 ms against 0.71 ms as one
`Dense` launch. The experiment is not in the source. Taking the best of the measured ways per row
sums to 9.01 ms.

Not decided: when a product is sliced, when it goes to `gemm_depth_split`, and which shape sums
the slices. `choose_slice_tile` gives `Large` to a C wider than one `Balanced` block, and with
`Dense` pinned the same slices ran faster, 1.11 ms against 1.78 ms on 64 x 288 x 184832. No row
has a K between 11 552 and 184 832, so the fifteen rows do not say where slicing starts to pay.

Not measured: FLOAT64, HALF and the complex types on the two changed roles, beyond the table
run's FLOAT64 lines, in which the five roles lie within three percent of each other from 2048 up.
The K depth of `Large` and `Dense` doubles for an element narrower than four bytes because the
shallower tile does not compile for HALF, not because it was timed. No test was run after phase 3,
by the owner's instruction; `Small_GemmDepthSlicePlan` states slice counts and depths drawn from
the 16-deep `Large` and is expected to need new numbers.
## Dispatches

dispatch: operation source includes — sonnet medium, n/a turns, passed
dispatch: tolerance helper to the package — sonnet medium, n/a turns, passed
dispatch: test includes set A — sonnet medium, n/a turns, passed
dispatch: test includes set B — sonnet medium, n/a turns, passed
dispatch: test includes set C — sonnet medium, n/a turns, passed
dispatch: phase 3 tests — sonnet medium, n/a turns, passed
dispatch: kernel README and work pages — sonnet low
