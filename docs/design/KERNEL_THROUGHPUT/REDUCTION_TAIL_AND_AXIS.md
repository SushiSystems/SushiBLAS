# Reduction tail, wide loads, and axis occupancy

A page of [kernel throughput](README.md). It holds phases 5 to 9 of the reduction brick under
`modules/foundation/reduction`.

## Measured bottlenecks on RTX 3080 Ti

Profiled Release benchmarks under SushiProfiler show three remaining bottlenecks in `reduce_1d.hpp`
and `reduce_axis.hpp` beyond phases 1 to 4 (device ceilings: 815.66 GB/s global bandwidth, 447.55
GFLOP/s FP64, 7.95 us launch floor):

| Operation | Measured GPU span or rate | Roofline share | Cause in source |
| --- | --- | --- | --- |
| `sum` 65536 FP32 | 50.2 us | 0.6% BW | `reduce_1d.hpp:1475` folds 256 to 640 partials serially on thread `l == 0`; `staged_fold_of` runs 3 SYCL `get_info` calls per launch (`reduce_1d.hpp:1306`) |
| `sum` / `asum` / `nrm2` / `var` 16M FP64 | 216 / 178 / 111 / 107 GB/s | 13 to 26% BW | `reduce_1d.hpp:62` holds `K_COMPENSATION_BLOCK = 1` (phase 4 raises it to `8`), and the grid-stride loop reads scalar elements |
| `wdot dw` FP64 128 (`reduce_axis`) | 49.7 GB/s | 6.1% BW | `reduce_axis.hpp:116-121` compares `segments` (work-items) against `compute_units * K_WAVES_PER_COMPUTE_UNIT` (work-groups = 640), launching 3 to 5 blocks on 80 SMs for `segments` in `[640, 20480)` |

## Parallel deterministic last-group fold (phase 5)

In the single-launch reduction of `reduce_1d.hpp`, thread `l == 0` of the last finishing work-group
currently loops over `partials[0..groups)` sequentially. That serial loop adds roughly 45 us on
medium sizes where the main pass takes under 5 us.

Phase 5 replaces the serial loop with a work-group parallel fold whose reduction tree depends
strictly on `groups` and `local_size`:

1. Thread `l == 0` performs the atomic counter increment and writes `bool is_last` into a
   single-element local memory slot, followed by `sycl::group_barrier(group)`.
2. Every thread `l` in `[0, local_size)` reads `is_last`. When true, all threads issue one device
   acquire fence (`sycl::atomic_fence(memory_order::acquire, memory_scope::device)`).
3. Thread `l` folds `partials[l], partials[l + local_size], ...` in ascending index order into its
   accumulator, then all `local_size` threads combine through `group_fold` (`SubGroupTailEnding`)
   and thread `l == 0` stores the scalar output.

Because `groups` and `local_size` are pure functions of `(count, profile)` and never depend on
work-group completion timing, the combination order is identical across every run on a device.
Moving from linear `[0..groups)` summation to a fixed stride-and-tree fold shifts floating-point
rounding by 1 to 2 ULPs once while keeping bitwise determinism on the device. The owner approved
this ULP move on 2026-12-14.

## Vectorized 128-bit contiguous loads (phase 6)

When `stride == 1`, `Device::vector_width<T>(profile) > 1` (`W = 4` for FP32, `W = 2` for FP64,
`W = 8` for FP16), and the base pointer is `W * sizeof(T)` aligned, the grid-stride loop reads
`sycl::vec<T, W>` per step and feeds its `W` lanes into the 4 independent accumulators (or the
8-term blocked Neumaier accumulators of phase 4). Unaligned pointers, non-unit strides, and CPUs
(`vector_width == 1`) take the scalar path through the same `ContiguousBlockReader` trait, adding
zero branches inside the inner loop.

## Axis-reduction occupancy and sub-group tail (phase 7)

`plan_axis(segments, segment_length, profile)` in `reduce_axis.hpp` fixes the unit mismatch by
comparing `ceil_div(segments, local_size)` against `profile.compute_units *
K_WAVES_PER_COMPUTE_UNIT`, and selects among three launch shapes:

| Shape | Selected when | Reduction mechanism |
| --- | --- | --- |
| `ItemPerSegment` | `ceil_div(segments, local_size) >= profile.compute_units * K_WAVES_PER_COMPUTE_UNIT` or `segment_length < profile.sub_group_size` | One work-item walks one segment in index order |
| `SubGroupPerSegment` | `segments >= profile.compute_units * 2` and `segment_length >= profile.sub_group_size` | One sub-group (`32` on NVIDIA, `64` on AMD) reduces one segment via fixed-order shuffles with zero work-group barriers |
| `GroupPerSegment` | `segments < profile.compute_units * 2` and `segment_length >= local_size` | One work-group reduces one segment using `SubGroupTailEnding` in place of `HalvingTreeEnding` |

`SubGroupPerSegment` derives its lane width from `profile.sub_group_size`, so the same code runs on
32-wide NVIDIA warps and 64-wide AMD wavefronts without backend branches. Planning stays a pure
host function tested at `small` size against synthetic wave32, wave64, and CPU profiles.

## Stride-aware axis planning (phase 8)

RTX 3080 Ti benchmarks showed `wdot dw` FP64 128 dropping from 49.7 to 33.0 GB/s under phase 7.
`window_dot_weights_backward` reduces `576` NHWC `(r, s, c)` segments over `131,072` spatial
windows (`element_stride = 64`, `segment_stride = 1`). Because `plan_axis` ignored stride order, it
selected `SubGroupPerSegment`, putting all 32 warp lanes on one channel 512 bytes apart per pixel
(4x FP64 and 8x FP32 L2 sector waste) across only 72 work-groups on 80 SMs.

Phase 8 adds an optional `bool extent_contiguous = true` parameter to `plan_axis` (defaulting to
`true` for callers whose reduction axis is contiguous; `reduce_axis` passes
`span.element_stride == 1`). When `extent_contiguous` is `false`, `plan_axis` avoids
`SubGroupPerSegment` and selects `ItemPerSegment` so adjacent warp lanes walk adjacent segments
with coalesced reads, while high-extent strided consumers such as `window_dot_weights_backward`
split the extent across work-groups and fold chunk partials deterministically.

## Tier 2 follow-ups (pending profiling and owner approval)

- Reuse a persistent zeroed `FoldCounter` cell across launches to eliminate the per-call 4-byte
  `h.memset` dominating 65536-element reductions (26 us).

## Known gap and next target: strided axis-0 reductions (phase 9)

Full-suite RTX 3080 Ti measurements on 2026-12-14 ([benchmarks](../../reference/BENCHMARKS.md),
`benchmark_reductions_all`) show contiguous `ax1` reductions at 16M elements reaching 577 to 698
GB/s in FP32, whereas strided `ax0` reductions collapse to under 1% of DRAM bandwidth. On AMD
Radeon Graphics (gfx1036, 2026-12-15), 16M FP32 `sum ax0` runs at 1.77 GB/s (37.98 ms) and `sum
ax1` at 0.80 GB/s (83.77 ms) against 32.0 GB/s for flat `sum`:

| Operation (16M elements) | FP32 median / rate | FP64 median / rate | Cause in `reduce_axis.hpp` |
| --- | --- | --- | --- |
| `sum ax0` | 11.96 ms (5.61 GB/s) | 14.98 ms (8.96 GB/s) | Under-filled `ItemPerSegment` launch when `segments` is small and `element_stride > 1` leaves most SMs idle while each work-item walks the full outer extent serially |
| `max ax0` / `min ax0` | 22.63 / 21.16 ms (2.97 / 3.17 GB/s) | 30.43 / 28.84 ms (4.41 / 4.65 GB/s) | Same single-item serial extent walk with no work-group split across `segment_length` |
| `argmax ax0` | 23.95 ms (2.80 GB/s) | 30.67 ms (4.38 GB/s) | Same serial extent walk plus index tracking per step |

Phase 9 adds a 2-D coalesced split-extent launch shape (`SplitExtentTiled`) to `reduce_axis.hpp` for
strided extents (`element_stride > 1`, contiguous segments):

1. Size `extent_splits` from `profile.compute_units * K_WAVES_PER_COMPUTE_UNIT`, `segment_length`,
   and scratch budget so `(segment_blocks * extent_splits)` fills the device.
2. Each work-group processes a contiguous tile of `local_size` segments across its assigned slice of
   `segment_length`, keeping every warp load 100% coalesced along `segment_stride == 1`, and writes
   one partial per `(split, segment)` into scratch.
3. A second deterministic pass folds the `extent_splits` partials for each segment in ascending
   split order, preserving bit-identical results across repeated device runs.
