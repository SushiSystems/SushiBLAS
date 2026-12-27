# 12. The fixed-order fold (`reduce_1d.hpp`)

`modules/foundation/reduction/include/SushiBLAS/reduction/reduce_1d.hpp` holds `Reduce::reduce`, the
whole-tensor fold every order-sensitive reduction goes through, and the accumulators it folds
with. This page holds the reasoning behind the header and behind each symbol in it; the header
states each rule in one line. [The reduction README](../../modules/foundation/reduction/README.md)
covers `reduce_axis.hpp`, and [section 7](KERNELS.md) says which operations fold.


`launch_1d.hpp` does this job for the per-element families; this is its counterpart for the folding
ones, and it exists for a correctness reason rather than a performance one.

**Why not `sycl::reduction`.** An additive reduction can be written as the one line
`sycl::reduction(p, T(0), sycl::plus<T>())`. The SYCL specification does not fix the order in which
such a reduction combines its partial results, and floating-point addition is not associative, so
the order is visible in the result's bits and the implementation is free to change it with the
launch configuration, the driver version, or the device. SushiBLAS links
`sushiruntime_deterministic_fp` PUBLIC, whose guarantee is that the same binary on the same device
produces byte-identical results, so that guarantee was resting on an implementation detail nobody
had promised. It happened to hold on this project's OpenCL CPU device. On the NVIDIA GPUs this
project targets, where a reduction's combination order does vary with the grid, it would have broken
exactly where the project was going.

**What replaces it.** A staged reduction whose every step is fixed by the geometry:

1. Each work-item walks a grid-strided slice of the input, its lane, through `fold_lane`. A lane
   keeps four accumulators and feeds term k to accumulator k % 4; they meet at the lane's end in
   one fixed order. A `CompensatedSum` accumulator adds eight terms plainly and then takes one
   Neumaier step. The slice, and the order within it, are pure functions of the launch shape.
2. One work-group's items are folded into one partial by a hand-written halving tree over local
   memory, **not** `sycl::reduce_over_group`, whose order the spec leaves just as free as
   `sycl::reduction`'s.
3. One work-group folds the partials the same way: each of its items walks them by the group's
   width, and the halving tree joins the items. On a device with fences and atomics at device
   scope the last group to finish does it inside the same launch; on any other device a second
   launch does it. Both fold the same partials in the same order.

Two runs of the same binary on the same device therefore perform the same additions on the same
values in the same order, which is what byte equality actually requires.

**On a CPU, below a measured size threshold, there is no staged fold at all**: one sequential pass
is both faster and has no cross-work-item combination to pin down. Above it, the staged shape wins
by more than an order of magnitude. See `planned_partials` for the measurements, and `reduce` for
the one caveat about what "sequential" buys.

## `planned_groups`

A staged reduction launches as many work-groups as the device holds resident, `compute_units *
Device::K_WAVES_PER_COMPUTE_UNIT`, and never more than cover the input. A launch that does not fill
the device leaves compute units idle, and a reduction is one pass over memory, so the idle units are
lost bandwidth. One group has nothing to fold across and takes the single pass.

The count sizes the scratch that holds the partials, and it is the length of the fold of stage
three. The modules/foundation/reduction README states the fold's cost and its error bound.

## `K_CPU_TWO_STAGE_MIN_ELEMENTS`

Both shapes are deterministic, so this threshold is a pure performance choice, but it is a
*measured* one, and it is not the answer that was expected. See `planned_partials` for the numbers.

It does not weaken the reproducibility guarantee. The shape is a function of the device and the
element count only, both fixed for a given call, so two runs of the same reduction always take the
same branch and perform the same additions in the same order. A *different* size taking a different
shape is not a determinism problem, because it is a different computation.

## `floor_pow2`

The halving tree in stage one folds `local / 2`, `local / 4`, ... down to one, which only visits
every element when `local` is a power of two. A non-power-of-two group width would silently drop the
odd items, a wrong answer, not a slow one, so the width is rounded here rather than assumed.

## `planned_partials`

This is the function `ReductionTask` sizes its scratch from, in the task body, where the queue
and so the device's profile are known. It is one slot per group of `planned_groups` and the
`K_COUNTER_SLOTS` behind them, and it also selects between the library's two reduction shapes. It
depends only on the device and the element count, both fixed for a given run of the task, so the
choice is reproducible on a device.

**On a CPU it depends on the size, and the crossover was measured, not guessed.** The expectation
going in was that a CPU should always take the single pass: one work-item, one order, nothing to
argue about, and none of the cost of a work-group tree, a local allocation, two barriers per level
and a second kernel submission. That turned out to be true only for small inputs. Measured on this
project's OpenCL CPU device (12 compute units), best of seven runs of 200 recorded-and-executed
`sum` launches, single-pass against two-stage:

|        n | single pass | two stage |
|---------:|------------:|----------:|
|    1,024 |      7.2 ms |   10.7 ms |
|    4,096 |      8.3 ms |   10.3 ms |
|   16,384 |     10.1 ms |   10.4 ms |
|   32,768 |     13.4 ms |   10.4 ms |
|   65,536 |     19.7 ms |    9.9 ms |
|  262,144 |     53.6 ms |   11.8 ms |
| 1,048,576|    195.7 ms |   16.6 ms |

Below the crossover the single pass wins by up to 1.5x, because at that size the whole reduction is
launch overhead and the two-stage shape pays it twice. Above it the single pass is doing what it
says, one thread, one element at a time, while eleven other cores sit idle, and by 1M elements that
costs 11.8x. The two shapes are level at 16K, which is where `K_CPU_TWO_STAGE_MIN_ELEMENTS` sits.

A GPU takes the two-stage shape whenever the plan comes to more than one group: there a single task
uses one lane of one SM and leaves the entire machine idle at every size.

Returns: The partial count, or 0 to request the single-pass shape.

`planned_partials` returns 0 when the plan comes to one group. One group is a tree with nothing to
fold across, so it is the single-pass shape wearing a more expensive hat.

## `plan`

`planned_partials` sizes the scratch and this picks the launch geometry from the capacity that
scratch has. `ReductionTask` asks `planned_partials` in the task body, with the profile of the
device the task runs on, but a caller of `reduce` hands in whatever buffer it holds. Clamping to
`scratch_capacity` here means a short buffer costs performance and never correctness: the fold
launches fewer groups, or falls back to the single pass, rather than writing past the buffer.

## `CompensatedSum`

Plain summation throws away the low-order bits of every addition whose operands differ in magnitude,
and over a long input those losses accumulate into a result that can be arbitrarily wrong: summing
0.1f a million times naively lands near 100958 instead of 100000. This keeps a second register
holding exactly what each addition lost and adds it back at the end.

An accumulator adds `K_COMPENSATION_BLOCK` terms plainly, eight, and then takes one compensated
step, so it is within about `K_COMPENSATION_BLOCK * u * sum|x|` of the exact sum, `u` being the unit
roundoff. The block frees the loop of a dependent chain per term, and in return its plain sum may
drop a small term added beside a large one. [The reduction README](../../modules/foundation/reduction/README.md)
gives the bound of the whole staged fold.

**Neumaier, not Kahan.** Kahan's correction assumes the running total is the larger operand, which
is true for a well-behaved input and false the moment a single large value arrives before many small
ones: exactly the case `1e8 + 1 + 1 + ...` that a gradient norm or a loss accumulation looks like.
Neumaier tests which operand is larger and is exact in both directions, for one extra comparison per
block.

- `T`: The element type. The correction is only as good as T's own precision, so it buys the most
  for `float` and comparatively little for `sycl::half`, whose ten mantissa bits leave little to
  recover.

## `ScaledSumOfSquares`

The accumulation policy behind `nrm2`. It is a policy rather than a `transform` because squaring
cannot be made safe one element at a time. `sqrt(fold(x * x))` is wrong at both ends of the range:
an fp32 element past about 1.8e19 squares to infinity, so the norm of a vector whose largest entry
is 1e20 comes back `inf` when the true answer is about 1e20, and an element below about 1e-22
squares to zero, so a vector of denormals comes back `0`. Gradient-norm clipping calls `nrm2`, and
a gradient that has already exploded is exactly the input that overflows.

**Blue's three sums.** The accumulator keeps three sums of squares at fixed power-of-two scales
(Blue 1978, in the form LAPACK 3.10 adopted for `dnrm2`, Anderson 2017, ACM TOMS Algorithm 978).
A magnitude below `K_SMALL_THRESHOLD` (`tsml`) is scaled up by `K_SMALL_SCALE` (`ssml`) before it
is squared, one above `K_BIG_THRESHOLD` (`tbig`) is scaled down by `K_BIG_SCALE` (`sbig`), and the
rest are squared as they are. The four constants come from the exponent range and the digits of
`T`, as LAPACK draws them: for `double` they are 2^-511, 2^486, 2^537 and 2^-538, for `float`
2^-63, 2^52, 2^75 and 2^-76. A square of any range then stays a normal number, and only the middle
sum is compensated, through `CompensatedSum`; the other two take a plain sum, as in LAPACK.

**What an element costs.** One unsigned test on the bits of the element, its sign shifted out, finds
whether the magnitude lies between the two thresholds, so it runs on the integer pipe. A sign cleared
by a mask would not: LLVM writes that as `abs.f64`. A middle element then costs one multiply and the
block add of `CompensatedSum` on the floating-point pipe, which on the RTX 3080 Ti runs FP64 at 1/64
of its FP32 rate. The two scaled sums stand behind that one branch. Tested one after the other, `ptxas`
writes both of them into the loop as instructions under a predicate, and 2^24 FP64 elements take 1.9
times as long on that GPU. A processor gains nothing from the one test: on a Ryzen 5 7600X
`nrm2` over 2^24 FP32 elements took 3.9 to 4.8 ms in four runs, against 3.6 and 3.7 ms before. The
owner kept one fold for every device on 2026-12-27, since a second one would be the same sum twice.

**How it fits `reduce`.** `value()` returns a finished partial *norm*, a single `T`, and `combine`
merges two of them with `hypot`, which computes the result without forming the squares. Stage two
folds the partial norms back through `accumulate`, which is correct because the norm of a set of
partial norms is the norm of the whole. The partials buffer stays one `T` a slot.

**Determinism** holds: the sum an element enters is a function of its value, and `reduce` fixes the
order from the geometry alone.

## `ScaledSumOfSquares::combine`

`hypot`, not `sqrt(a*a + b*b)`, because the squares are what overflow. It runs once per tree level
and once per work-group partial, never per element.

## `ScaledSumOfSquares::accumulate`

Accepts a raw element or a finished partial norm; the two are the same operation, which lets stage
two of `reduce` fold partials with the accumulator that stage one folds elements with.

A NaN's bits, sign cleared, exceed the bits of every finite value and of infinity, so a NaN enters
the big sum and makes it NaN. An infinity enters the big sum too and makes it infinite. A zero and
a denormal enter the small sum.

## `ScaledSumOfSquares::value`

Joins the three sums as `dnrm2` does. A big sum that is not zero, which a NaN or an infinity also
satisfies, takes the middle sum scaled down by `K_BIG_SCALE` twice and gives the norm; the small sum
is then below the rounding of the result. Otherwise a small sum beside a middle one joins through
their square roots: `high * sqrt(1 + (low / high)^2)`, computed as `sqrt(high^2 * (1 + ratio^2))`,
the larger root as `high`. A NaN middle sum fails the comparison that picks the larger root, lands
in `high` and makes the result NaN. A small sum alone or a middle sum alone gives its own root, the
small one scaled back by `K_SMALL_SCALE`.

## `RunningProduct`

No compensation, because there is nothing to compensate: Neumaier recovers the bits an *addition*
rounds away, and multiplication's rounding error is not of that shape. What this shares with
`CompensatedSum`, and the only reason it is spelled the same way, is the fixed combination order,
which is what the determinism argument actually rests on.

## `NaNPropagatingMax`, `NaNPropagatingMin`

The accumulators of every maximum and minimum in the library: `ReductionOps::max` and `min` through
the whole-tensor seam, `max_along` and `min_along` through the segmented one. Once a NaN is folded
the result is NaN, and `combine` returns NaN when either side is NaN, so the answer does not depend
on the combination order and a per-axis extreme agrees with a whole-tensor one on NaN. `combine`
also orders the two zeros, `+0` over `-0` for the maximum and `-0` over `+0` for the minimum, so it
gives the same result with its arguments swapped.

## `NaNPropagatingMax::identity`, `NaNPropagatingMin::identity`

Negative infinity for the maximum and positive infinity for the minimum when `T` has one,
otherwise `lowest()` and `max()`. Folding the identity in against any value is a no-op, so a
segment of negative infinities answers negative infinity rather than `lowest()`. Not `constexpr`,
because the `std::numeric_limits` members of `sycl::half` are not.

## `PlainSum` and `ExactSum`

`PlainSum<T>` adds with a plain `+=` and compensates nothing; `PlainPairSum` does the same for two
sums carried together. `ExactSum<T>` is `PlainSum<T>` under the name that holds only for an integer
type, and it does not compile for a floating one. The rest of this section is about that integer
use, the counterpart of `CompensatedSum`, and it is a separate class rather than a specialisation
because it is doing something different: there is nothing to compensate. Neumaier recovers the bits
a floating-point addition *rounds away*, and an integer addition rounds nothing away: the correction
term would be identically zero, and `sycl::fabs`, which `CompensatedSum` reaches for to decide which
operand kept its bits, is not defined on an integer at all.

It exists for `reduce`'s counting shape: a reduction whose per-element transform answers a
*predicate* folds a stream of 0s and 1s, and the natural accumulator for that is an exact integer
sum, not a compensated float one.

**Determinism is free here, for a stronger reason than elsewhere in this file.** Integer addition is
exactly associative and exactly commutative, so no combination order can change the answer: the
fixed order `reduce` imposes is not what makes a count reproducible, it is simply the order the
shared shape already has. That is worth stating rather than leaving implicit, because the
determinism argument for the *floating-point* accumulators does rest on the fixed order and it would
be easy to read one as the other.

- `T`: The accumulation type; an integer type in every current use.

## `group_halving_tree`

The halving tree over local memory, written once. It is a hand-written tree, and NOT
sycl::reduce_over_group. The spec permits that function to combine in any order it likes, which for
a non-associative operator means it may return different bits on different launches of the same
kernel. This loop combines (lid, lid + offset) for a fixed descending sequence of offsets, so the tree
is the same tree every time. `local` is a power of two by construction (see floor_pow2), which is
what makes the halving visit every lane exactly once. Every work-group fold reaches it through an
ending of `group_fold`, the vector path of `reduce` included, so the order is one piece of code.

## `group_fold`

The work-group fold, written once: each work-item folds the terms of its `LaneWalk` (first, end,
step) into its accumulator, writes its lane into local memory, and the ending combines the lanes.
The ending is a policy with one shape and three kinds. `HalvingTreeEnding` runs
`group_halving_tree` and hands the result to local item 0; `HalvingTreeToAllEnding` runs the same
tree and hands the result to every item after the tree's last barrier; `SubGroupTailEnding` runs
the tree down to the sub-group width and finishes with sub-group shuffles. The three give the same
bits for the same lanes. Stage one of `reduce_indexed`, the work-group shape of `reduce_segments`,
the row fold of `reduce_row_windows_by_group`, the Gram-Schmidt sweep of `orthonormalize` and the
singular bound of the LU factorisation all fold through it. `NaNIgnoringMax` is the accumulator
of the last: a maximum by `fmax` from negative infinity, which a NaN never enters.

## `reduce`

Computes `finalize(fold(transform(in[i])), n)`, where `fold` is `Accum`'s operation applied in an
order fixed entirely by the launch geometry. Submits one kernel on the single-pass shape. On the
two-stage shape it submits one under `StagedFold::OneLaunch`, after a counter reset when the caller
gives no counter cell, and two under `StagedFold::TwoLaunch`. See `plan` for the shape, and the
opening of this section for why the order is nailed down.

**The accumulation type is separate from the element type**, and every caller through
`Dispatch::FoldingReductionDispatch` deduces them equal without saying so. `sum`, `mean`, `asum`,
`nrm2` and `prod` all fold a `T` into a `T`, which is why this was one parameter for as long as
there was nothing else to do, but a reduction whose transform answers a *predicate* folds a count,
and a count is not an element. Storing one in the input's own dtype is the trap
`Dispatch::execute_counting_reduction` was cut out to escape: a count is exact only below 2^24 in
fp32 and only below 2048 in fp16, so a sufficiently bad tensor would report a rounded number of bad
elements, and in fp16 a count past 65504 would come back as an infinity.
Splitting `A` off costs the existing callers nothing (both are deduced, and both deduce to `T`) and
lets the counting reductions share this shape rather than hand-write a second copy of a two-stage
fold.

- `Accum`: The accumulation policy, `CompensatedSum`, `RunningProduct`, `NaNPropagatingMax`,
  `NaNPropagatingMin` or `ExactSum`. A class template on the *accumulation* type, supplying
  `identity()`, `combine(a, b)`, `accumulate(x)` and `value()`.
- `T`: The input element type, deduced from `in`.
- `A`: The accumulation and result type, deduced from `out` and `partials`. Equal to `T` for every
  reduction whose answer is a value of the thing it reduced.
- `partials`: Scratch for one `AccumulationOf<A>` per work-group and `K_COUNTER_SLOTS` slots more,
  as `planned_partials` counts them; may be null when `partial_capacity` is zero.
- `transform`: Callable `(T) -> A`, applied to each element before it is folded in. `x * x` for a
  2-norm, `fabs(x)` for an absolute sum, `isfinite(x) ? 0 : 1` for a count of the elements that are
  not finite.
- `finalize`: Callable `(W value, std::size_t n)`, with `W` being `AccumulationOf<A>`, applied once
  to the folded result and converted to `A` when stored. `sqrt`
  for a 2-norm, `/n` for a mean. Folding it in here rather than submitting a second kernel is what
  lets `mean` and `nrm2` cost the same number of launches as `sum`.
- `deps`: Events this submission must depend on.

Returns: `Device::SubmittedEvents`, the events of the submitted kernels.

Warning: `transform` and `finalize` are inlined into a SYCL device kernel: they must be
device-copyable, capture by value, hold no host pointers, allocate nothing and throw nothing.

At `return queue.submit([&](sycl::handler& h)`: one task, one ascending walk. Worth being precise
about what that does and does not promise: it fixes the order *this code* asks for, not necessarily
the order the machine executes. Removing the compensation from CompensatedSum and re-running this
path on the OpenCL CPU device produced 100003840 where a strict element-by-element float sum gives
exactly 100000000: the device JIT had vectorised the loop and folded the lanes, which is a
reassociation. With the compensation in place it does not, and either way the same binary on the
same device produces the same bits on every run, which is the guarantee that was asked for. So
"sequential" here means "no cross-work-item combination this code has to pin down", not "provably
index order all the way to the silicon".

In a staged launch a lane is a grid-strided slice: work-item g owns indices g, g + stride,
g + 2*stride, ... Which indices those are, and the order they are visited in, come only from the
geometry, so they are the same on every run. Consecutive items also read consecutive addresses at
every step, which is what keeps the loads coalesced.

The fold of the partials goes through the same accumulator, over a count fixed at launch. For a sum
it is compensated as well, which costs nothing at this length and recovers the spread between
partials that a plain walk would drop.

`reduce` folds a contiguous, vector-aligned input itself. A lane then takes whole vector blocks at
the group stride through `ContiguousBlockReader`, and each element of the ragged tail goes to a lane
of its own. Every other input goes to `reduce_indexed` with
`read(i) = AccumulationOf<A>(transform(in[i]))`. The geometry, the tree and the fold of the partials
are the same on both paths.

## `reduce_indexed`

The same two shapes as `reduce`, over indices `[0, n)` instead of a pointer. The caller supplies
`read(i)`, which returns the accumulator input for element `i`, so a strided read (`x[i * incx]`), a
read of two operands (`x[i] * y[i]` for a dot product) or a read that yields a pair (value and index
for `iamax`) is expressible. The level 1 kernels in `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/sycl/level1/level1.hpp` call it
directly.

- `Accum`: The accumulation policy, instantiated on `W`.
- `W`: The accumulator's value type and the partials' element type, deduced from `partials`.
- `Out`: The result type, deduced from `out`. `finalize`'s result is converted to it on store, so
  `iamax` can fold `IndexedValue<R>` and store an `int64_t`.
- `read`: Callable `(std::size_t i) -> W`; device-copyable, as `transform` is for `reduce`.

## `Accumulation` and `AccumulationOf`

Names the type a reduction over `T` accumulates in. It is `T` for every type except `sycl::half`,
which accumulates in `float`: HALF has 11 significant bits and a largest finite value of 65504, so a
running HALF sum of 60000 and 60000 is already an infinity. `reduce` folds in `AccumulationOf<A>`
and rounds to `A` once, when it stores the result. `ReductionTask` sizes a HALF
reduction's partials by the size of the accumulating type, `float`, and the two stages of `var`,
`std` and `logsumexp` fold in `AccumulationOf<T>` as well.

## `CompensatedComplexSum`

A complex running sum kept as two `CompensatedSum`, one for the real part and one for the imaginary
part. `CompensatedSum` itself calls `sycl::isfinite` and `sycl::fabs`, which have no complex
overloads. `combine` is plain complex addition, as `CompensatedSum::combine` is plain addition.

## `IndexedValue`

A value and the index it was read from. `index` is -1 only in the identity of `RunningArgMax` and
`RunningArgMin`.

## `RunningArgMin`

The running (value, index) minimum, under the NaN rule `RunningArgMax` uses. `argmin` and the
host and SYCL paths of `Dispatch::ArgReductionDispatch` fold with it.

## `RunningArgMax`

The running (value, index) maximum `iamax` folds with. The serial reference kernel takes element 0
unconditionally and then replaces the best only on a strictly greater value. A NaN compares false,
so a NaN at index 0 is never replaced and a NaN anywhere else is never taken. `combine` expresses
that as a total order on candidates, so the result does not depend on how the grid splits the
input:

1. the empty candidate (index -1) loses to everything;
2. a NaN at index 0 beats everything;
3. a NaN at any other index loses to every non-NaN candidate;
4. otherwise the larger value wins, and on equal values (including two NaNs) the lower index wins.

The order is total, so the per-item walk, the tree and stage two all agree with the serial scan,
including on a tie split across two work-groups.

## `CompensatedSum::accumulate`

The correction step in `CompensatedSum::accumulate`, with `t` the rounded sum: whichever operand is
larger keeps its bits. The smaller one is the one that got rounded off, and `(larger - t) + smaller`
recovers exactly the part that did not fit.

The step runs only while `t` is finite. An infinite or NaN total carries no rounding error to
recover, and `(sum_ - t) + x` on an infinity would turn the correction into a NaN; `value()` returns
the non-finite total alone for the same reason.

## `Plan::groups`

Zero does not mean "no work". It selects a different kernel: one sequential pass with no partials,
no local memory and no stage two.
