# reduction

The fixed-order reductions on a SYCL device: the whole-tensor fold with its accumulators, and the segmented fold that runs many folds side by side. Its headers are included as `<SushiBLAS/reduction/<name>.hpp>`.

It depends on [`arithmetic`](../arithmetic/README.md), [`launch`](../launch/README.md), SYCL and the standard library.

| File | Declares |
| --- | --- |
| `reduce_1d.hpp` | The deterministic whole-tensor reduction and the accumulators it folds with |
| `reduce_axis.hpp` | The segmented reduction: many independent folds, one result each |
| `leaf_fold.hpp` | The fixed leaf of a shared fold, the fold of one leaf and the ascending fold of the leaf results |
| `leaf_fold_split.hpp` | `leaf_fold_split_of`, `LeafInput` and `LeafWholeInput`, the split of a shared fold as data: leaves, the band or the whole each part reads of each input and the slots it writes |
| `leaf_term_reads.hpp` | `StridedRead`, `LeafReads`, `LeafInputReads` and `leaf_terms_per_element`: how a term of a shared fold reads its inputs |
| `leaf_fold_kernels.hpp` | The kernels of a shared fold: the results of a range of leaves, and the join that folds them |
| `wide_term_read.hpp` | `WideTermRead`, `wide_term_read` and `fits_wide_read`: a term read from contiguous inputs whose lane folds 128-bit loads |
| `magnitude_key.hpp` | `MagnitudeKeyOf` and `magnitude_key`: the unsigned key an index-of-largest-magnitude fold compares |

Each section below holds the reasoning behind a header, under the name of the file and of the symbol it belongs to. The header states the rule in one line and cites this page.

## `reduce_1d.hpp`

The deterministic whole-tensor fold and its accumulators. The reasoning behind the header and
behind each of its symbols (`plan`, `reduce`, `reduce_indexed`, `CompensatedSum`,
`ScaledSumOfSquares`, `RunningProduct`, `NaNPropagatingMax`, `NaNPropagatingMin`, `ExactSum`,
`RunningArgMax`, `RunningArgMin`, `AccumulationOf`, `group_halving_tree`) is in
[the architecture, section 12](../../../docs/architecture/FIXED_ORDER_FOLD.md), one heading per
symbol.

**The accumulator contract.** `is_accumulator<Accum, W>` holds when `Accum<W>` is
default-constructible and has `identity()`, a static `combine(a, b)`, `accumulate(x)` and
`value()`. The header checks every accumulator above with `static_assert`. `ReferenceSum`,
`Serial::Fold` and the `GraphPrimitives` combiners are not Reduce accumulators and stay outside it.

**`PlainSum` and `ExactSum`.** `PlainSum<T>` folds by plain `+=` with no correction term, so it
gives the bits a raw `+=` loop gives, for any `T`. `ExactSum<T>` is `PlainSum<T>` restricted to an
integral `T`, the case where that addition is exact; a floating `T` does not compile. Every current
caller folds `int64_t` counts and keeps the name `ExactSum`.

**`PlainPairSum`, `SumPair` and `NaNIgnoringMax`.** `PlainPairSum<SumPair<T>>` is two `PlainSum`
folds carried in one value: `accumulate` adds `first`, then `second`, and `combine` adds component
by component. The Gram-Schmidt sweep of `random_kernels` folds a squared norm and a dot product
with it. `NaNIgnoringMax<T>` folds by `sycl::fmax`, so a NaN never wins and the identity is
-infinity; the batched LU of `linalg_kernels` takes `max|a|` with it, which is the value the
reference's `std::max` loop from zero gives.

**`planned_groups`, `planned_partials` and `plan`.** A staged reduction launches as many
work-groups as the device holds resident, `compute_units * K_WAVES_PER_COMPUTE_UNIT`, with no fixed
cap, and never more than the input covers. `planned_partials` is the scratch the caller leases, in
slots of the partial type: one partial per group, then `K_COUNTER_SLOTS` for the completion counter,
which `completion_counter` places at the first four-byte boundary behind the partials. `plan`
subtracts the counter's slots from the capacity it is given before it picks the group count.

**`fold_lane` and `K_LANE_ACCUMULATORS`.** A lane keeps four accumulators and feeds term k of its
walk to accumulator k % 4, the ragged end included, so four loads and four dependent chains run side
by side. At the lane's end the four values meet as `combine(combine(combine(a0, a1), a2), a3)`,
which is index order. Every kind takes this one walk. An accumulator that has
`accumulate_ascending(x)` gets it inside the lane, where the indices ascend, and `accumulate`
everywhere else.

**`RunningArgMax::accumulate_ascending` and `RunningArgMin::accumulate_ascending`.** Inside a lane a
candidate replaces the best on a strict comparison, a NaN is taken only at index 0, and the first
candidate is taken whatever its value. A lane that holds only NaNs away from index 0 returns the
empty candidate where the full rule returns its first NaN; the fold's answer is the same, because
index 0 is in the fold and beats every such NaN under the full rule. The full `combine` runs where
lanes, groups and partials meet.

**The one-launch fold.** Stage one ends with `SubGroupTailEnding`. Local item 0 of each group writes
its partial, takes a release fence at device scope (`sycl::atomic_fence(memory_order::release,
memory_scope::device)`), and raises the counter by a relaxed `atomic_ref<std::uint32_t>::fetch_add`
at device scope on global memory. The item that reads `groups - 1` from its `fetch_add` stores zero
back into the counter, since every group has taken its ticket, and marks its group as the last. After
a group barrier every item of that group takes an acquire fence at device scope, and the group folds
the partials by a second `group_fold`: item l walks partials l, l + local, ..., the tree joins the
items, and one item stores the result. Every `fetch_add` is a read-modify-write of one counter,
so each group's increment heads a release sequence that the last increment reads from; by the fence
rules of SYCL 2020 (those of C++ `[atomics.fences]`) each group's release fence synchronizes with the
acquire fence that follows the last increment. The other items of the last group take their fence
after the barrier that follows that increment. The counter
decides who folds, never what is added to what, so the bits equal the two-launch fold.
`FoldCounter` says where the counter lives, as one value the caller passes: a device cell that is
zero on entry (the fold counter of a scratch lease, at the operation layer), and then the fold is one
kernel; or, with no cell, the `K_COUNTER_SLOTS` behind the partials, which `FoldCounter::prepare`
zeroes with a `memset` command before the kernel, because leased scratch arrives with whatever the
previous lease left in it. `reduce_staged` takes the `StagedFold` as a parameter, so a test can
run both folds on one device; `reduce_indexed` passes `staged_fold_of` of the queue's device. SYCL 2020 requires only work-group fence scope of a device, so
`staged_fold_of` asks the device for acquire and release fences and atomics at device scope, and
`staged_fold_for` turns the three answers into a `StagedFold`. A device without them takes
`StagedFold::TwoLaunch`: the same stage one, then a second kernel of one work-group that folds the
partials by the same `group_fold`, with the same bits.

**`CompensatedSum` and `K_COMPENSATION_BLOCK`.** Each accumulator adds a block of
`K_COMPENSATION_BLOCK` terms plainly and takes one compensated step per block; the test for a
non-finite total runs once per block. `value()` closes an open, ragged block by the same step.
The middle sum of `ScaledSumOfSquares` and both parts of `CompensatedComplexSum` fold through it. The block holds eight terms (`K_COMPENSATION_BLOCK = 8`, ruled 2026-12-07),
trading up to `8 * u * sum|x|` block rounding for a 6x to 8x drop in FP64 compensation overhead.
**The error bound** of one accumulator over terms `x` is `K_COMPENSATION_BLOCK * u * sum|x|` plus a
term of order `n * u^2 * sum|x|`, `u` being the unit roundoff of the accumulation type. Each plain `combine` between accumulators, lanes and
tree levels adds at most `u * sum|x|` on top. One `group_fold` is therefore within `(K_COMPENSATION_BLOCK + (K_LANE_ACCUMULATORS - 1) +
log2(local)) * u * sum|x|`, `local` being the group width of `plan`: one accumulator, the lane merge
and the group tree. The staged fold runs two of them, over the input and over the partials, and is
within twice that;
the single pass is within `K_COMPENSATION_BLOCK * u * sum|x|`. `test_reduction_determinism.cpp`
tests these two bounds. A NaN in a block makes the sum NaN, and an infinity
makes it that infinity, as before.

**`group_fold`.** One work-group's fold: each item folds the indices its `LaneWalk` names (first,
then first + step, below end) through `fold_lane`, then the ending combines the items. Stage
one of `reduce_indexed` walks `gid, gid + groups * local, ...`; the work-group shape of
`reduce_segments` walks `lid, lid + local, ...`; the row reduction of `blas_kernels` walks
`first + lid, first + lid + width, ...` of its row window. The walk is the caller's order policy,
so every caller goes through the same core and keeps the additions it had.

The ending is the second policy, one type per kind with the same static `end`:

| Ending | How the items' values meet |
| --- | --- |
| `HalvingTreeEnding` (the default) | `group_halving_tree` down to slot 0; local item 0 calls `finish(tile[0])` |
| `HalvingTreeToAllEnding` | `group_halving_tree` down to slot 0; every item calls `finish(tile[0])`, after the barrier that ends the tree's last level |
| `SubGroupTailEnding` | The tree down to the sub-group width, then sub-group 0 takes the last levels by `sycl::shift_group_left`, lane l combining lane l + offset; an `IndexedValue` moves as its value and its index, two arithmetic values; when `W` is neither, or the sub-group width is not a power of two at most `local`, the full tree |

All three combine the same pairs in the same order, so they give the same bits. The tail saves
log2 of the sub-group width barriers. The Gram-Schmidt sweep, whose every item needs the sum,
takes `HalvingTreeToAllEnding`.

## `leaf_fold.hpp` and `leaf_fold_kernels.hpp`

The shared path of the fold, the one whose bits do not depend on where a split cuts the input. A
whole run keeps the device tree of `reduce_1d.hpp` and its bits. The staged kernel cannot be the
leaf: the elements a lane walks are `gid, gid + groups * local, ...`, so a leaf's value would depend
on `group_width(p)` and the group count of the device. The shared path folds each leaf by one fixed
procedure instead: `fold_leaf` runs `fold_lane` over the leaf's elements in ascending order, step 1,
four accumulators fed in turn, and `submit_leaf_results` gives each leaf one work-item. Then
`fold_leaf_results` folds the leaf results in ascending leaf order with `accumulate`, as a whole run
folds its partials.

**`K_FOLD_LEAF`.** A leaf is 1024 elements aligned to index 0; the last leaf of `n` elements is
ragged. The value is derived, not measured:

- The first-order error bound below does not depend on it. It enters only the second-order term,
  through the 256 terms each of the four accumulators folds.
- The leaf results take `ceil(n / 1024)` slots. A slot of 16 bytes, an `IndexedValue<float>`, over
  2-byte HALF elements is the widest ratio: 1/128 of the input's bytes. A sum in the input's own
  type takes 1/1024. An input that fits a device therefore leaves room for its slots; an operation that
  cannot lease them states no split and runs whole.
- A cut falls on a multiple of 1024 elements, below any share the runtime's break-even grain keeps.
- It costs parallelism: one work-item per leaf gives `n / 1024` items, and adjacent items read 4 KiB
  apart, not coalesced. Whether a smaller leaf pays on a GPU is not measured.

**The guarantee.** For one input, every leaf-aligned cut gives the same list of leaf results and the
same folded bits, on one device or several. Across devices the bits match only under identical IEEE
arithmetic: the same accumulation type, no difference in contraction, the same handling of
denormals. A shared sum's bits differ from a whole run's, because the whole run folds lanes of
another shape and a group tree. A `CompensatedSum` leaf is within
`(K_COMPENSATION_BLOCK + (K_LANE_ACCUMULATORS - 1)) * u * sum|x|` of its exact sum, and the
ascending fold of the leaf results adds `K_COMPENSATION_BLOCK * u * sum|x|`, so the shared sum is
within `(2 * K_COMPENSATION_BLOCK + K_LANE_ACCUMULATORS - 1) * u * sum|x|` plus a term of order
`n * u^2 * sum|x|`. An arg reduction resolves a tie to the lowest index across leaves, because
`combine` does where leaf results meet. `test_leaf_fold.cpp` tests the cuts, the bits, the bound and
the tie.

`leaf_fold_split_of` states the split as data. Its axis counts leaves, so every cut falls on a
leaf. It takes a list of inputs, an array of `LeafInput` or a tuple whose inputs each name their
map. A `LeafInput` is a band: a part reads a `BoundedBandMap` of its leaves, cut at that input's
last byte, and its bytes count per leaf. A `LeafWholeInput` is read whole: every part reads a
`WholeMap` of it, and its bytes count once per part as the fixed term of the cost. Each input type
has `read_of`, `leaf_bytes` and `part_bytes`, so a new kind of input is a new type and
`leaf_fold_split_of` stays as it is. A strided input reads the band with its gaps. An input whose element
gives more than one term, as a complex element does to `nrm2`, names `terms_per_element`, and a leaf
then reads `K_FOLD_LEAF / terms_per_element` of its elements. A part writes a `BandMap` of one slot
per leaf, and the join is a fold. The cost is linear in leaves, so the part that holds a short last
leaf is priced at most `K_FOLD_LEAF - 1` elements too high.
[The operands README](../../engine/operands/README.md) describes the kernels that run it and the
caller that states it.

`leaf_term_reads.hpp` holds what a term reads through: `StridedRead`, element `i` of one input at
its increment, `LeafReads<T, N>`, one per input of one element type, and `LeafInputReads<Ts...>`,
one per input of its own type, read as `std::get<k>(at)`. They sit here, not beside the kernels of the
fold, so a kernel module can define a term that its whole run and the shared fold both read.

`wide_term_read.hpp` holds `WideTermRead<T, N, Element>`, a term read over `N` contiguous inputs
that `group_fold` lets fold its own lane: the lane loads `V = 16 / sizeof(T)` elements of each
input at wide index `v`, from its global id by the launch's lane count, and folds component `c`
into accumulator `c % 4`. The last `n % V` elements go one at a time to accumulator 0 of the lanes
from 0 by the same step. A read marks this with `K_FOLDS_LANES`; `group_fold` calls its
`fold_lane` in place of `fold_lane(walk, term)`, so the one-launch and two-launch shapes of
`reduce_staged` take it unchanged. `fits_wide_read` says whether a device and the inputs'
alignment allow it. The Level 1 reductions take it at increment 1, as
[the design](../../../docs/design/KERNEL_THROUGHPUT/LEVEL1_REDUCTIONS.md) says.

`magnitude_key.hpp` holds `magnitude_key(m, i)`: the bits of a magnitude `m` without its sign, an
unsigned integer as wide as `m`. Two magnitudes compare as their keys do, so an index-of-maximum
fold compares integers. A NaN at index 0 takes the largest key and a NaN past index 0 the key of
zero. That gives the reference iamax's answer: a NaN wins only at index 0, and ties go to the
lowest index.

## `reduce_axis.hpp`

`reduce_1d.hpp` folds a whole tensor to one scalar and `launch_1d.hpp` maps every element to its own
output. This is the third shape, and the one neither of those can express: N folds running side by
side, each over its own slice of the same buffer, producing a vector.

**Why it exists.** A log-sum-exp shift has to be *per row*. Shifting a whole batch by the batch's
global maximum is exact in real arithmetic, log-softmax is invariant to subtracting any constant
from a row, and wrong in binary32, because the invariance is destroyed by the exponential
underflowing: a row sitting 104 below the batch maximum has every `exp(x - global_max)` flush to
zero, its row sum is exactly zero, `log(0)` is `-inf`, and the row comes back `+inf`. That is a
silently wrong answer for gaps around 90-104 and a catastrophically wrong one past it. The only fix
is a maximum computed per row, and a per-row maximum is this shape.

**The layout is a stride pair, not an axis number.** `AxisSpan` describes "where do the segments
start, and how do I walk one" in element counts, which makes the axis, the `Core::Layout` and any
non-unit stride a *caller's* problem, resolved once on the host. Reducing along either axis of
either layout is the same kernel with different numbers, so there is no layout branch in the inner
loop and no second instantiation.

**Two shapes, for the two regimes.** A segmented reduction has two independent sources of
parallelism and which one is available is a property of the input:

1. **Item per segment** (`AxisPlan::cooperative` false). Each work-item
owns one whole segment and folds it serially. The parallelism is the
segment count, so this is what a tall, narrow reduction wants, a
row-wise reduction over a batch, which is the case this file was written
for. Goes through `Device::plan_1d`, so it inherits the CPU-flat /
GPU-grid-stride split `launch_1d.hpp` measured.
2. **Work-group per segment** (`AxisPlan::cooperative` true). Each
work-group owns one segment, grid-strides across it and folds through a
halving tree over local memory. The parallelism is the segment *length*,
which is what recovers the machine when there are fewer segments than it
has execution units: a `[2, 10M]` row-wise sum would otherwise run on
two work-items.

Both are correct at every shape; the choice is only ever about speed. In particular neither requires
the segment length to relate to the work-group width in any way: see `reduce_axis` for what the tree
does with a partial group.

**Determinism.** Same standard, and the same argument, as `reduce_1d.hpp`: `sycl::reduction` and
`sycl::reduce_over_group` are both unusable because the specification fixes no combination order for
them and floating-point addition is not associative. Shape 1 has *no* cross-work-item combination at
all: one item folds one segment in ascending index order. Shape 2 combines through the same
fixed-offset halving tree stage one of `Reduce::reduce` uses, through `Reduce::group_fold`. In both, which elements a
given lane folds and the order it folds them in are pure functions of the launch geometry, and the
geometry is a pure function of the device profile and the span. Two runs of the same binary on the
same device therefore perform the same operations on the same values in the same order. A second
segment axis (`AxisSpan::segments2`) leaves that argument alone: it only changes which address a
fold starts at, so the fold order *within* a segment did not move and no combination across segments
was introduced.

That is an argument from what the code does, not a measurement of a GPU: the same limit
`reduce_1d.hpp` records for itself. See `docs/design/GPU_VALIDATION/README.md`, "The determinism claim".

**No scratch buffer, and that is structural rather than lucky.** A whole-tensor reduction needs one
because its work-groups all contribute to a single answer and something has to hold the partials
between the two kernels. Here a work-group's tree *is* its segment's answer, so there is nothing to
combine across groups, nothing to stage, and one kernel submission either way.

### `AxisSpan`

Everything the kernel needs to address memory, and nothing about *why*: an axis index, a
`Core::Layout` and a strided view all collapse into these five numbers on the host, so the device
never sees any of them. The element at position `k` of segment `s` is `in[s * segment_stride + k *
element_stride]`, and its result goes to `out[s * out_stride]`.

All strides are element counts and all are non-negative, which `Tensor`'s stride-explicit
constructor already guarantees for any view this can be built from.

### `AxisSpan::segments2`

The second **segment** axis, not a second folded one, and which of the two it is decides which loop
changes. Folding two axes at once needs nothing new: `[N*H*W, C]` is a zero-copy rank-2 view and the
existing five numbers fold axis 0 to `[C]`. What the five numbers cannot express is a segment
identified by a *pair*: `[N,H,W,C] -> [N,C]` has one result per `(n, c)`, whose input offset is `n *
H*W*C + c`, and no single `segment_stride` produces that from a single index.

Segment `(s2, s)` starts at `in[s2 * segment_stride2 + s * segment_stride]` and its result goes to
`out[(s2 * segments + s) * out_stride]`.

### `plan_axis`

The rule follows the layout first and the fill second; every shape computes the same fold order
for a given geometry.

- **A strided extent** (`extent_contiguous` false) takes one item per segment: neighbouring items
  read neighbouring segments, one line a load. A caller that can lease scratch asks
  `plan_axis_split` first, which cuts the extent so the device fills.
- **A contiguous extent, few segments:** fewer than two segments a compute unit, each at least a
  work-group wide, take one work-group a segment.
- **A contiguous extent at least a sub-group wide** takes one sub-group a segment, its lanes along
  the segment, whatever the fill. One item a segment would have neighbouring items read lines a
  whole segment apart, and on a device whose first-level cache cannot hold a group's lines they
  leave before their other elements are read.
- **Otherwise** one item a segment: a segment shorter than a sub-group fits in one line.

On a CPU, one item a segment unless there are fewer segments than compute units, each at least a
work-group wide.

Returns: The geometry; `AxisPlan::effective_shape` names the shape.

### `plan_axis_split` and `reduce_segments_split`

A strided extent with few segments, the `ax0` of a row-major matrix, leaves most of the device
idle on one item a segment: 256 segments of 65536 elements are 256 items, one group. The split
cuts the extent instead. A group's lanes run across `segment_lanes` consecutive segments, the
narrowest power of two that holds them, and `local / segment_lanes` row lanes share the rows of a
split, so every lane folds terms however few the segments are. `plan_axis_split` takes enough splits for the segment blocks
to reach `K_SPLIT_GROUPS_PER_COMPUTE_UNIT` groups a compute unit, at most one a
`K_MIN_SPLIT_ROWS_PER_LANE` rows a row lane, and declines on a CPU, when the segment blocks alone
fill the device, or when fewer than two splits remain.

`reduce_segments_split` folds each lane's rows through `fold_lane`, joins the row lanes of a
segment in ascending order through local memory, and writes one partial a (split, segment) into the
caller's scratch. The last group to finish, chosen by the ticket of the one-launch 1-D fold, folds
each segment's partials in ascending split order and stores it; on a device without device-scope
fences a second kernel does. The geometry is a function of the device and the span, so repeated
runs agree bit for bit, and the splits change the order of a sum, so its bits differ from the unsplit
shape within the bound of the sum. A maximum, a minimum and an index of either give the same answer
in any order, ties going to the lowest index.

### `reduce_segments`

The segmented fold with the reads and the store left to the caller. It reduces each of `segments`
index ranges `[0, extent)` to one value: `open(segment)` returns a cursor, the cursor returns
term `k` of that segment in the type `W` the accumulator folds in, and `store(segment, value)` is
called once per segment. `reduce_axis` is this with a cursor that walks an `AxisSpan` and a store
that writes `out[s]`. `Kernels::SYCL::window_dot_weights_backward` calls it directly, because a
tap's terms are products of two tensors and not elements of one.

### `reduce_axis`

Computes `out[s] = finalize(fold(transform(in[s][k])), extent)` for every segment `s`, where `fold`
is `Accum`'s operation applied in an order fixed entirely by the launch geometry. One kernel
submission, whichever shape `plan_axis` chose.

A segment shorter than the work-group is still correct on the cooperative shape: a lane with no
element of its own contributes `Accum<AccumulationOf<T>>{}.value()`, which is the accumulator's
identity by construction, and combining the identity changes nothing. `plan_axis` declines that
shape below one full pass for cost, not correctness.

- `Accum`: The accumulation policy (`CompensatedSum`, `NaNPropagatingMax`, `NaNPropagatingMin`,
  `RunningProduct`), a class template on the accumulation type supplying `identity()`,
  `combine(a, b)`, `accumulate(x)` and `value()`.
- `span`: The segment layout, in element counts.
- `in`: The input array; fold `s` starts at `in + (s / segments) * segment_stride2 + (s % segments)
  * segment_stride`, which is `in + s * segment_stride` whenever there is no second segment axis.
- `out`: Where the per-segment results go.
- `geometry`: Which shape to launch, normally `plan_axis`'s answer. Taken rather than decided here
  so that the planner and the launcher stay separable: a test can then drive both shapes over one
  input and check they agree, which is the only way the cooperative tree gets exercised at a size
  the planner would not send to it.
- `transform`: Callable `(T) -> auto`, applied to each element before it is folded in. Pass the
  identity when there is nothing to do.
- `finalize`: Callable `(AccumulationOf<T> value, std::size_t n) -> auto`, applied once per
  segment, with `n` the segment's own element count, so a per-axis mean is this seam plus `v / n`
  rather than a second kernel.
- `deps`: Events this submission must depend on.

Returns: The event for the submitted kernel.

Warning: `transform` and `finalize` are inlined into a SYCL device kernel: they must be
device-copyable, capture by value, hold no host pointers, allocate nothing and throw nothing.

At `Launch::indexed(h, queue, segments, ...`: one item per segment, over the same flat/grid-stride
launch shape every elementwise op takes, so a CPU covers the segments in one flat launch and a GPU
walks a capped, resident grid. The stride loop's `s < segments` test, inside `Launch::indexed`, is
the bounds check. The cursor reads, the folds and the store are forced inline, as in `reduce_1d.hpp`.

At `group_halving_tree(it, local, ...`: the same halving tree as
stage one of Reduce::reduce, and NOT sycl::reduce_over_group, for the reason recorded there: the
spec lets that function combine in any order it likes, which for a non-associative operator means
different bits on different launches of one kernel. `local` is a power of two (see
Reduce::group_width), which is what makes the halving visit every lane exactly once.

The flat branch of `reduce_segments` folds each segment in ascending index order, and no other
work-item touches it. There is nothing in that loop whose order the SYCL specification leaves free.

`const std::size_t s2 = s / segments_;`, in `Detail::AxisOpen`, for both branches: one integer
division per fold, against an inner loop of `extent` elements. It is not worth a specialised
`segments2 == 1` kernel, which would be a second instantiation of every reduction in the library.

The lane loop in the work-group branch of `reduce_segments` walks a stride-`local` slice of one
segment: lane `l` owns positions `l`, `l + local`, `l + 2*local`, and so on. Which positions those
are comes only from the geometry, so it is the same on every run, and consecutive lanes read
consecutive addresses at every step.

## Designs

<!-- designs:begin -->
- [KERNEL_THROUGHPUT](../../../docs/design/KERNEL_THROUGHPUT/README.md): How the shared kernel bricks fill the device, so that a routine built on one runs near the bound its memory traffic sets.
<!-- designs:end -->
