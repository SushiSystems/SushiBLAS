# Kernel throughput

**Status:** Open — phases 4 to 8 verified; phases 1 to 3 and 9 planned
**About:** How the shared kernel bricks fill the device, so that a routine built on one runs near the bound its memory traffic sets.
**Modules:** `modules/foundation/reduction`

## Problem

Against the vendor library on one device, the reductions take 1.25 to 5.8 times as long at 16
million elements. The bytes a reduction reads, over the bandwidth the device reaches, give a floor;
the vendor library sits on it and this library does not:

| Reduction | Floor, ms | Here, ms | Vendor, ms |
| --- | --- | --- | --- |
| dot FLOAT32 | 0.18 | 0.21 | 0.17 |
| asum FLOAT32 | 0.09 | 0.16 | 0.09 |
| iamax FLOAT32 | 0.09 | 0.22 | 0.09 |
| dot FLOAT64 | 0.37 | 0.92 | 0.33 |
| asum FLOAT64 | 0.18 | 1.01 | 0.17 |
| iamax FLOAT64 | 0.18 | 0.79 | 0.18 |

Reading `reduce_1d.hpp` gives four causes. None is profiled; each is a reading of the code.

- The plan caps the launch at 256 work-groups of 256, which is 53 percent of what the device holds.
- A lane keeps one load in flight and one dependent chain of sums.
- The partials are folded by a second launch that reads them one after another.
- An index reduction runs its full comparison, with two tests for NaN and an index comparison, on
  every element, and its value is not arithmetic, so the tail of the fold takes a barrier per level.

The FLOAT64 sums carry a fifth cause. A compensated step costs six to ten double precision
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

### A compensated sum by blocks (phase 4)

A lane adds a fixed block of eight terms plainly and takes one compensated step for each block. The check
for a non-finite term moves to the block. The result is deterministic. Its error bound grows from
about two units in the last place to about eight, which is a change to what the library promises
about a sum. The owner ruled for it on 2026-12-07.

### Reduction tail, wide loads, and axis occupancy (phases 5 to 9)

The parallel last-group fold, 128-bit contiguous loads, `reduce_axis` occupancy and sub-group
shapes, and strided axis-0 split-extent reductions are on their own page: [reduction tail, wide loads, and axis occupancy](REDUCTION_TAIL_AND_AXIS.md).

## Phases

| Id | Phase | State |
| --- | --- | --- |
| 1 | A launch that fills the device. Done when: the group count comes from the profile with no cap, a lane keeps four accumulators, and the benchmark states the gain. | planned |
| 2 | One launch. Done when: a reduction submits one kernel and its bits equal the two-launch fold. | planned |
| 3 | Index reductions. Done when: iamax and iamin pick the element the full rule picks on NaN, ties and equal data, and the benchmark states the gain. | planned |
| 4 | A compensated sum by blocks. Done when: the ill-conditioned sums meet the documented bound. | verified |
| 5 | Parallel deterministic last-group fold in reduce_1d (REDUCTION_TAIL_AND_AXIS.md), ruled by the owner on 2026-12-14. Done when: the last work-group folds partials across all local threads in fixed stride-and-tree order, repeated GPU runs match bit for bit, and 65536-element FP32 sum improves over 50.2 us. | verified |
| 6 | 128-bit vectorized contiguous loads in reduce_1d (REDUCTION_TAIL_AND_AXIS.md). Done when: aligned stride-1 inputs load sycl::vec<T, W> into the accumulator lanes, match reference within tolerance, and improve 16M FP32/FP64 bandwidth. | verified |
| 7 | Axis-reduction occupancy fix, SubGroupPerSegment shape, and SubGroupTailEnding in reduce_axis (REDUCTION_TAIL_AND_AXIS.md). Done when: plan_axis compares work-groups rather than threads, unit tests cover all three shapes across wave32 and wave64 profiles, bitwise stability holds, and wdot dw FP64 128 exceeds 49.7 GB/s. | verified |
| 8 | Stride-aware plan_axis avoiding uncoalesced SubGroupPerSegment when element_stride > 1 (REDUCTION_TAIL_AND_AXIS.md). Done when: plan_axis keeps contiguous-segment warps coalesced for strided extents, Small_ unit tests verify both contiguous and strided plans, and wdot dw FP64 128 exceeds 49.7 GB/s. | verified |
| 9 | 2-D split-extent coalesced strided axis reduction in reduce_axis (REDUCTION_TAIL_AND_AXIS.md). Done when: sum ax0, max ax0, min ax0, and argmax ax0 at 16M FP32 exceed 400 GB/s, repeated GPU runs match bit for bit, and all axis-reduction tests pass. | planned |

## Open questions

- Is the FLOAT64 sum bound by the double precision pipe? `sm__inst_executed_pipe_fp64` on asum at
  16 million elements answers it.
