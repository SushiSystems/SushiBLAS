# Kernel throughput

**Status:** Open — phases 9-11 to be verified
**About:** How the shared kernel bricks fill the device, so that a routine built on one runs near the bound its memory traffic sets.
**Modules:** `modules/foundation/reduction`

## Problem

Before phase 1 the reductions took 1.25 to 5.8 times as long as the vendor library's at 16 million
elements. The bytes a reduction reads, over the bandwidth the device reaches, give a floor; the
vendor library sat on it and this library did not:

| Reduction | Floor, ms | Before phase 1, ms | Vendor, ms |
| --- | --- | --- | --- |
| dot FLOAT32 | 0.18 | 0.21 | 0.17 |
| asum FLOAT32 | 0.09 | 0.16 | 0.09 |
| iamax FLOAT32 | 0.09 | 0.22 | 0.09 |
| dot FLOAT64 | 0.37 | 0.92 | 0.33 |
| asum FLOAT64 | 0.18 | 1.01 | 0.17 |
| iamax FLOAT64 | 0.18 | 0.79 | 0.18 |

Today's numbers are in [the benchmarks](../../reference/BENCHMARKS.md). `reduce_1d.hpp` gave four
causes:

- The plan capped the launch at 256 work-groups of 256, which is 53 percent of what the device holds.
- A lane kept one load in flight and one dependent chain of sums.
- The partials were folded by a second launch that read them one after another.
- An index reduction ran its full comparison, with two tests for NaN and an index comparison, on
  every element, and its value is not arithmetic, so the tail of the fold took a barrier per level.

The FLOAT64 sums carried a fifth cause. A compensated step costs six to ten double precision
instructions for each element, and the device runs that pipe at one sixty-fourth of its single
precision rate, so the sum is bound by arithmetic, not by memory.

The level 2 and level 3 bricks have their own page, in the topic that owns their modules:
`KERNEL_SHAPES` of `PUBLIC_SEAM`.

## Solution

A fix is made in the brick, and every routine on the brick gains from it. No routine gets a path of
its own.

A reduction's bits stay a function of the launch shape alone. A change here moves them once, for
every routine on the brick together, and never makes them depend on timing.

Each phase states its gain against the benchmark after the build. A phase the benchmark does not
show is withdrawn.

The owner ruled on 2026-12-14 that the single-launch last-group fold may run in parallel across all
local work-items in a fixed stride-and-tree order (phase 5), accepting the one-time 1 to 2 ULP
rounding shift while keeping bitwise determinism on the device.

Decided on 2026-12-15, with the owner's choices handed to the work: `nrm2` moves to Blue's
algorithm (phase 11). It is the algorithm LAPACK 3.10 adopted; it updates no running scale, and its
error bound is no wider than the scaled update's.

## Literature review

| Source | Taken | Set aside, and why |
| --- | --- | --- |
| Harris (NVIDIA, 2007), *Optimizing Parallel Reduction in CUDA* | Parallel work-group fold inside the last-group tail and 128-bit vectorized contiguous loads | Warp-vote or floating-point `atomicAdd` reductions: breaks `sushiruntime_deterministic_fp` bitwise reproducibility |
| Neumaier (1974), *Rundungsfehleranalyse* | Blocked compensated summation (`K_COMPENSATION_BLOCK = 8`, ruled 2026-12-07) | Per-element FP64 compensation: saturates the 1:64 SM 86 FP64 pipe |

## Design

### A launch that fills the device (phase 1)

The number of work-groups is what the device holds at the chosen group size, read from the device
profile, with no fixed cap. The partial buffer is sized from the same number.

Each lane keeps four accumulators and feeds them in turn, so four loads are in flight and four
chains run side by side. They are merged in index order when the lane ends.

### One launch (phase 2)

The work-group that finishes last folds the partials. Which group that is comes from an integer
counter each group raises when its partial is written; the fold itself reads the partials in group
order, so the counter decides who folds and never what is added to what. The result equals the
two-launch fold bit for bit.

A group writes its partial, passes a release fence of device scope and raises the counter; the
group whose increment completes the count passes an acquire fence and folds. SYCL promises fences
of work-group scope only, so the device is asked, and one without device-scope fences and atomics
runs the grouped stage and a second kernel that folds the partials in the same order.

The counter must be zero when the kernel starts. Leased scratch is lent to other operations
between reductions, so the reduction zeroes the cell with a memset command before the kernel: one
command and one kernel where there were two kernels. A cell that only reductions write, kept zero
by the folding group, would remove the command; it belongs to the scratch lease.

### Index reductions (phase 3)

Inside a lane the indices ascend, so a strict comparison with one test for NaN picks the same
element as the full rule. The full rule runs only where partials of different lanes meet. The value
and the index travel as two arithmetic values through the tail of the fold.

An ascending lane ignores a NaN away from index 0. The answer is unchanged, because the rule lets a
NaN win only at index 0 and index 0 is in every fold.

The comparison itself runs on integer keys, the magnitude's bits; how is on
[Level 1 reductions](LEVEL1_REDUCTIONS.md).

### A compensated sum by blocks (phase 4)

A lane adds a fixed block of eight terms plainly and takes one compensated step for each block. The check
for a non-finite term moves to the block. The result is deterministic. Its error bound grows from
about two units in the last place to about eight, which is a change to what the library promises
about a sum. The owner ruled for it on 2026-12-07.

### Reduction tail, wide loads, and axis occupancy (phases 5 to 9)

The parallel last-group fold, 128-bit contiguous loads, `reduce_axis` occupancy and sub-group
shapes, and strided axis-0 split-extent reductions are on their own page: [reduction tail, wide loads, and axis occupancy](REDUCTION_TAIL_AND_AXIS.md).

### Level 1 readers and `nrm2` (phases 10 and 11)

The contiguous reader of the Level 1 calls and `nrm2` by Blue's algorithm are on
[Level 1 reductions](LEVEL1_REDUCTIONS.md).

## Phases

| Id | Phase | State |
| --- | --- | --- |
| 1 | A launch that fills the device. Done when: the group count comes from the profile with no cap, a lane keeps four accumulators, and the benchmark states the gain. | verified |
| 2 | One launch. Done when: a reduction submits one kernel and its bits equal the two-launch fold. | verified |
| 3 | Index reductions on integer magnitude keys (LEVEL1_REDUCTIONS.md). Done when: iamax picks the element the full rule picks on NaN, ties and equal data, and the benchmark states the gain. | verified |
| 4 | A compensated sum by blocks. Done when: the ill-conditioned sums meet the documented bound. | verified |
| 5 | Parallel deterministic last-group fold in reduce_1d (REDUCTION_TAIL_AND_AXIS.md), ruled by the owner on 2026-12-14. Done when: the last work-group folds partials across all local threads in fixed stride-and-tree order, repeated GPU runs match bit for bit, and 65536-element FP32 sum improves over 50.2 us. | verified |
| 6 | 128-bit vectorized contiguous loads in reduce_1d (REDUCTION_TAIL_AND_AXIS.md). Done when: aligned stride-1 inputs load sycl::vec<T, W> into the accumulator lanes, match reference within tolerance, and improve 16M FP32/FP64 bandwidth. | verified |
| 7 | Axis-reduction occupancy fix, SubGroupPerSegment shape, and SubGroupTailEnding in reduce_axis (REDUCTION_TAIL_AND_AXIS.md). Done when: plan_axis compares work-groups rather than threads, unit tests cover all three shapes across wave32 and wave64 profiles, bitwise stability holds, and wdot dw FP64 128 exceeds 49.7 GB/s. | verified |
| 8 | Stride-aware plan_axis avoiding uncoalesced SubGroupPerSegment when element_stride > 1 (REDUCTION_TAIL_AND_AXIS.md). Done when: plan_axis keeps contiguous-segment warps coalesced for strided extents, Small_ unit tests verify both contiguous and strided plans, and wdot dw FP64 128 exceeds 49.7 GB/s. | verified |
| 9 | A layout-led axis plan: lanes across contiguous segments with the strided extent split over groups and folded by the last group, and a sub-group along any contiguous segment of a sub-group's width (REDUCTION_TAIL_AND_AXIS.md). Done when: sum ax0, max ax0, min ax0 and argmax ax0 at 16M FP32 exceed 400 GB/s on the RTX 3080 Ti, repeated GPU runs match bit for bit, and all axis-reduction tests pass. | built |
| 10 | A contiguous 128-bit reader for the Level 1 reductions at incx = 1 whose lanes fold wide loads (LEVEL1_REDUCTIONS.md). Done when: asum FLOAT64 16M takes at most 0.20 ms on the RTX 3080 Ti and every Level 1 test passes unchanged. | built |
| 11 | nrm2 by Blue's algorithm with the range test on exponent bits (LEVEL1_REDUCTIONS.md). Done when: nrm2 FLOAT64 16M takes at most 0.22 ms on the RTX 3080 Ti and meets the documented bound on the scaled tests. | built |

### Work

<!-- work:begin -->
- [2026_12_15_KERNEL_GAPS](../../agent/2026_12_15_KERNEL_GAPS/PLAN.md): 3, 9, 10, 11
<!-- work:end -->

## Open questions

- Three phases pass their tests and miss a target on the RTX 3080 Ti; the numbers are in [the
  benchmarks](../../reference/BENCHMARKS.md). `argmax ax0` and, by a hair, `max ax0` stay under the
  400 GB/s of phase 9, `asum` FLOAT64 over the 0.20 ms of phase 10 in the level 1 benchmark, and
  `nrm2` FLOAT64 over the 0.22 ms of phase 11. Each stays `built` until a change reaches its target
  or the owner moves it.
- Why does `asum` FLOAT64 of 16 million elements take longer in `benchmark_level1` than in
  `benchmark_reductions_all`, which runs the same kernel?
