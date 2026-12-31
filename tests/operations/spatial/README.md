# Tests of spatial

The tests of the `spatial` module, built into `sushiblas_spatial_test_objects` and linked
into `sushiblas_operations_tests` by `sushiblas_add_test_program()` in `cmake/SushiBLASTests.cmake`. The source comments state
what a test checks; a section below holds why a test is written the way it is.
[`tests/README.md`](../../README.md) holds the reasoning the tests share, and
`modules/engine/engine_fixture/README.md` describes the fixture.

| File | Tests |
| --- | --- |
| `test_spatial/test_graph.cpp` | Tests that window operations recorded on a runtime graph give the `ForceReference` bits, on the chain and replayed |
| `test_spatial/test_spatial_broadcast.cpp` | Tests SpatialOps::channel_affine, broadcast_spatial and layout_convert |
| `test_spatial/test_spatial_channels.cpp` | Tests SpatialOps::concat_channels and slice_channels |
| `test_spatial/test_spatial_col2im.cpp` | Tests SpatialOps::col2im against overlap counts and the reference kernel |
| `test_spatial/test_spatial_convolution.cpp` | Tests the convolution, its bias and activation and its two gradients in both forced modes, and what they refuse |
| `test_spatial/test_spatial_determinism.cpp` | Tests that the spatial backward kernels give identical bits on two runs |
| `test_spatial/test_spatial_half.cpp` | Tests that the spatial kernels sum HALF terms in FLOAT32 and agree across both modes |
| `test_spatial/test_spatial_im2col.cpp` | Tests SpatialOps::im2col's gather order, padding, dilation and refusals |
| `test_spatial/test_spatial_overlap.cpp` | Tests that each of eight spatial operations refuses a written tensor that overlaps one it reads |
| `test_spatial/test_spatial_pool_avg.cpp` | Tests SpatialOps::pool_avg and pool_avg_backward |
| `test_spatial/test_spatial_pool_max.cpp` | Tests SpatialOps::pool_max and pool_max_backward |
| `test_spatial/test_spatial_upsample.cpp` | Tests SpatialOps::upsample_nearest and upsample_nearest_backward |
| `test_spatial/test_spatial_upsample_bilinear.cpp` | Tests SpatialOps::upsample_bilinear and upsample_bilinear_backward |
| `test_spatial/test_spatial_window_dot.cpp` | Tests the per-channel weighted window sum and its two gradients in both forced modes |
| `test_spatial/test_spatial_window_part.cpp` | Tests that the part a recorded `pool_max` or `window_dot` states writes exactly batch entries [1, 3), against hand values |
| `test_window.cpp` | Tests the window, pooling, column and tap spans of a geometry and their refusals, on tensors that own no storage |
| `test_window_part_parameters.cpp` | Tests that the widest window parts fit `K_PART_PARAMETER_WORDS`, read back the span they packed, and refuse a field outside 32 bits |
| `benchmark_convolution_gradients.cpp` | Times the convolution and its two gradients on the extents of a YOLOv8n step, beside the im2col and GEMM they replace, and prints GFLOP/s; `SB_GEMM_TILE` pins the tile |
| `benchmark_spatial.cpp` | Times the spatial operations on NHWC images and prints GB/s per image side |

## test_spatial/test_spatial_broadcast.cpp

`nchw_view` builds its view through `Tensor`'s stride-explicit constructor, which takes the
whole fixed-width stride array, so nothing in the helper reaches past the library's own seams.
`create_tensor` only ever lays a shape out contiguously, so the allocation comes from it and
the layout comes from the helper. The logical shape stays `[N, H, W, C]` because that is what
`layout_convert` compares: a conversion permutes strides, not shapes.

The value tests run `Small_` on the host engine; the agreement of the two paths is one `Medium_`
test per routine. `LayoutConvertRoundTripsToItself` is a table of two extents, the small one and
the ragged one of `LayoutConvertMovesRaggedTilesToNCHW`.

`BroadcastSpatialAtOneOverHwSumsEachPlaneBackToOne` checks the property `SPATIAL_MEAN_BACKWARD`
needs: each (n, c) plane sums back to the 1.0 that global average pooling's forward divided
out. The sum is not exact and is not expected to be. 1/20 has no finite binary expansion, so
twenty copies of `float(1/20)` add up to 1.0 only to within the rounding each addition carries.
The bound is `absolute_tolerance<float>(H * W)`, one rounding per term, which stays far below
the error of a real fault, which would be off by a factor of H, of W or of N.
`BroadcastSpatialAtOneOverHwGivesEveryPixelTheSameShare` is the other half of the old test: every
element is the one float `float(1/20)`.

## test_spatial/test_spatial_channels.cpp

The value and refusal tests run `Small_` on the host engine; only the agreement of the two
paths, once for the concat and once for the slice, needs a device and stays `Medium_`. The four
malformed operands of `Small_SpatialChannelsMalformedTest` are rows, one per operation and
operand, and the `concat_channels` destination row is the only test of a negative offset.

`ConcatPlacesEachSourceAtItsOffset` uses two pixels, so a source that ignored its column stride
would still pass the first pixel and fail the second.

`AStridedSourceIsAddressedThroughItsStrides` builds its source through `Tensor`'s
stride-explicit constructor, the same public seam `test_tensor_view.cpp` exercises: a
`[1,2,2,2]` view over a `[1,2,2,4]` parent whose channel stride is 2, so it sees the parent's
even channels only. A kernel that assumed a unit channel stride would copy channels 0 and 1
instead of 0 and 2.

## test_spatial/test_spatial_col2im.cpp

The value tests run `Small_` on the host engine, where the operation takes its reference path;
only the agreement of the two paths needs a device and stays `Medium_`.

`EachPixelReceivesOncePerWindowThatReadIt`: col2im of an all-ones column matrix is the overlap
count of each pixel, the number of windows that read it. The test computes that answer
independently, and it is the strongest cheap check that the gather visits exactly the right
set. A rule that drops contributions or double-counts fails it, where a round trip against
im2col would not necessarily. With a 3x3 stride-1 window padded by 1, a pixel is read by every
window whose origin is within one step of it and inside the image: 3x3 in the interior, fewer
at the edges. The count is made by `overlap_counts`, a host helper that walks every tap of every window,
and not by a closed form, so the expectation cannot share a mistake with the kernel.

`StrideSelectsTheRightContributors`: a stride-2 window means every pixel is read by
exactly one window. Getting the divisibility test wrong, by dropping the `% stride != 0` guard,
turns this into a count of 4 and is otherwise invisible.

`DilationSpacesTheTapsAWindowFolds`: one window of two taps two columns apart over a row of
three pixels reads pixels 0 and 2 and leaves pixel 1 at zero, which the name of the former
stride-and-dilation test claimed and its body never checked.

`PixelsNoWindowReadsAreWrittenZeroRatherThanLeftAlone`: a 2x2 stride-2 window over a 5x5 image
covers rows 0..3 and columns 0..3, and the last row and column are read by nothing. The gather
form writes every pixel exactly once, so those must come back zero, which is what lets a caller
pass an uninitialised destination. The destination is seeded with a sentinel so "left alone" is
visible.

`TheSYCLKernelAgreesWithTheReferenceKernel` uses a ramp for the column entries and not all
ones, so a pixel's total depends on which entries it gathered and not only on how many. The
all-ones case cannot tell a wrong set of the right size from the right one.

## test_spatial/test_spatial_im2col.cpp

Every test but the agreement one runs `Small_` on the host engine.

`AUnitWindowIsTheIdentityGather`: with a 1x1 window, stride 1 and no padding, the column matrix
is the input reshaped, element for element and in the same order. If this fails, the row and
element index arithmetic disagree with each other and nothing further is worth reading.

`EachRowIsOneWindowWithChannelInnermost`: a 2x2 stride-1 window over a 1x3x3x2 input gives 4
windows of 8 entries each. All four rows are written out by hand and not derived, so the test is a
specification and not a second implementation.

`OutOfBoundsTapsReadZeroRatherThanNeighbouringMemory`: padding is a parameter, not a separate
zero-padded copy, which saves a full-tensor copy forward and a crop backward. This test is the
property that makes that safe.

`TheTwoOperandOverloadRefusesAnAsymmetricGeometry` and
`TheExplicitExtentOverloadGathersAnAsymmetricGeometry`: a 2x2 stride-1 window over a 3x3 image
padded on the bottom and right only gives 3x3 windows. The two-operand overload cannot express
this, because it has no `pad_right` to read, so the first test checks that it refuses with the
exact message and does not silently produce a differently shaped answer; the second writes out the
nine windows of the explicit-extent overload by hand.

`AColumnMatrixOfTheWrongShapeIsRefusedByName` and `ARankThatIsNotFourIsRefusedAtRecordTime` assert
the whole message, so a message that merely holds the digits 7 and 8 fails. The rank
refusal reads the shape only and runs on a tensor without storage.

`TheSYCLKernelAgreesWithTheReferenceKernel` compares bit-exact, not near. im2col only ever
copies an element or writes a zero, so the two kernels must produce the same bits or one of
them is addressing memory differently from the other. See "Comparing two kernels under the two
forced modes" for why the comparison is made in the test.

## test_spatial/test_spatial_pool_avg.cpp

The forward and backward value tests run `Small_` on the host engine and compare the whole
output; the agreement of the two paths is the one `Medium_` test.

`TheAverageIsOverTheWholeWindowIncludingPaddedTaps` is the pin for decision D-A4. Without a
padded case the convention is invisible: an unpadded pool divides by the area and by the
in-bounds count at once, so every other forward test in the file passes under either rule. The
top-left window's only in-bounds tap is the element 4. Divided by the window area that is 1;
divided by the in-bounds count it would be 4. That difference is the whole of `count_include_pad`.

`OverlappingWindowsSumTheirShares`: with a 2x2 stride-1 window over a 3x3 image, the centre
pixel is covered by all four windows and the corners by one each. A gather that stopped at its
first covering window would give the centre 0.25. The test writes all nine pixels out, so the
edge pixels, which are the sum of two shares, are pinned as well.

`TheBackwardOfAConstantForwardIsUniform`: a stride-1 pool padded so that every pixel is covered
by exactly R*S windows. Each contributes 1/(R*S), so every pixel must come back exactly 1.0,
the closed-form check that the divisor and the window set agree with each other. A divisor
computed per window from the in-bounds count would make the border pixels larger.

## test_spatial/test_spatial_pool_max.cpp

The value tests run `Small_` on the host engine; the agreement of the two paths is the one
`Medium_` test. The backward tests take their indices from a hand-written tensor, not from a
forward run, so a fault in the forward cannot hide one in the backward.

`pool_max_four_by_four` returns the image every hand-checked case pools. It is chosen so the 2x2
stride-2 windows' maxima do not all sit in the same corner of the window. A kernel that always
picked, say, the last tap in scan order would pass a window whose maximum happened to be there.

```
1  3 | 2  0
4  2 | 1  5
     +
0  7 | 6  2
8  1 | 3  9
```

`PaddingNeverWinsAWindow` was written and run before any kernel existed. A zero-initialised
running maximum is the single likeliest defect in this operation, and it is invisible in every
test whose data is non-negative. Every element is negative, and the window at (0,0) sees
exactly one of them; its other three taps fall outside the image. Those taps are the absence of
an element, not zeros. A max initialised to `T(0)` would report 0, a plausible number that no
shape or dtype check can catch. The elements are ordered so each window's maximum is a
different element. The largest sits at the bottom right, so a window that saw only the top-left
corner cannot accidentally agree with one that saw everything.

`TheIndexNamesTheElementTheMaximumCameFrom`: the index is the logical flat position
`((n*H + h)*W + w)*C + c`, not an offset into this particular view. A strided offset would stop
being comparable the moment the gradient arrived through an alias.

`ATieGoesToTheFirstElementInScanOrder`: deterministic tie-breaking is what makes the recorded
index single-valued, and therefore what stops the backward's equality test from matching two
taps of one window and double-counting the gradient.

`TheBackwardRoutesEachGradientToItsArgmaxAndNowhereElse`: every non-argmax pixel must be
exactly zero, not merely small. The gather writes each pixel once, so an unrouted pixel is a
written zero and never a leftover.

`OverlappingWindowsSelectTheSharedArgmax` and `OverlappingWindowsAccumulateAtASharedArgmax` are
YOLOv3-tiny's 2x2 stride-1 pool, selection and accumulation apart. One dominant pixel is
selected by all four windows, so its gradient is the sum of all four. A scatter would
have needed an atomic add for this case, and a gather that stopped at its first match would get
it wrong.

`TheSYCLKernelAgreesWithTheReferenceKernel` compares the indices as well as the values. Two
kernels can agree on every maximum and still disagree on where it came from, which is what a
tie broken the other way is, and the gradient follows the index, not the value.

## test_spatial/test_spatial_upsample.cpp

The value and refusal tests run `Small_` on the host engine; the agreement of the two paths is the
one `Medium_` test.

`TheBackwardSumsTheBlockThatReadEachInput` sums the expectation in `upsample_block_sums`, which
walks the block index by index, with no closed form the kernel could be wrong in the same way.

`AScaleThatIsNotPositiveIsRefusedNamingTheOperand` has one row per refused scale, a zero row scale
and a negative column scale, and asserts the whole message.

## test_spatial/test_spatial_half.cpp

The six `Small_SpatialHalf` tests run on the host engine, where the operation takes its reference
path, and check that a HALF sum goes through FLOAT32: 2048 + 1 + 1 is 2050 where a HALF running
sum stalls at 2048. `PoolMaxOfTwoHalfNegativesIsTheLargerElement` is named for its promise, that a window of
two large negatives gives the larger one, not for the reason it holds. The device side of those sums is
checked only through `TheKernelAgreesWithItsReferenceInHalf`, which has one row per routine and
compares the HALF bits of the device result with the reference result on a pattern input; it skips
a device without the fp16 aspect. The indices of `pool_max` are compared by
`Medium_SpatialPoolMaxTest.TheSYCLKernelAgreesWithTheReferenceKernel`.

## test_spatial/test_spatial_determinism.cpp

This file is the bit-reproducibility gate of the spatial domain.

Every backward in the spatial domain is written as a gather, so that each output element sums its
own contributions in a fixed order (spec CV-6). The failure it guards against is silent. The
floating-point add of `sycl::atomic_ref` is correct to any tolerance a functional test would use
and not reproducible in the last bits. A tolerance-based test passes while the library's
bit-reproducibility contract, inherited from the PUBLIC link against
`sushiruntime_deterministic_fp`, is gone.

Nothing in the unit tier catches that, so these tests live in the regression tier and compare raw
bit patterns. `EXPECT_FLOAT_EQ` would accept the very difference they look for.

The oracle of each case is the same operation recorded under `ForceReference`, whose host kernel
folds in a fixed order, and the code under test is the device kernel. A second run of the device
kernel is not an oracle, because it passes whenever the kernel is wrong the same way twice.
`WindowDotWeightsBackwardMatchesTheReferenceBits` and `MeanSpatialMatchesTheReferenceBits` fold
through the compensated segmented reduction, whose cooperative shape combines in a halving tree
and not in ascending order; their agreement with the reference rests on the compensated sum
recovering the same bits in both orders, which no run has confirmed yet.

Every case uses overlapping windows. A non-overlapping geometry has one contribution per output
element and would pass with an atomic add in place.

### order_sensitive_values

A ramp of similar magnitudes can be reordered without changing one bit of the total, which would
let every test in the file pass without proving anything. The helper alternates a large magnitude
with a small one, which makes the sum non-associative in binary32: `1e8 + 1.0` rounds back to
`1e8`, so whether the `1.0` is added before or after the `-1e8` decides whether it survives.

### Geometry of each case

- `Col2ImMatchesTheReferenceBits`: 3x3, stride 1, padded by one. Every interior pixel gathers nine
  terms of alternating magnitude.
- `MaxPoolBackwardMatchesTheReferenceBits`: 2x2, stride 1, the pool of YOLOv3-tiny. A pixel selected by
  several overlapping windows accumulates all of their gradients, and that is the only place this
  operation adds anything. The input has one dominant pixel per channel plane so that every
  window in reach selects it. A generic input would give most pixels a single contributor.
- `AvgPoolBackwardMatchesTheReferenceBits`: 3x3, stride 1. Every interior pixel gathers nine shares.
- `UpsampleBackwardMatchesTheReferenceBits`: scale 3 in both axes. Every input pixel gathers nine terms.
- `MeanSpatialMatchesTheReferenceBits`: few segments over a long extent (2 x 256 x 256 x 2). The
  reduction takes the cooperative work-group-per-segment shape and folds through the hand-written
  halving tree, not through one item's serial loop. That is the shape whose combination order a
  `sycl::reduction` would have left free.

## test_spatial/test_spatial_window_dot.cpp

The value tests are `Medium_` and typed over HALF, FLOAT32 and FLOAT64, each run in both forced
modes over the five geometries G1 to G5. What runs `Small_` on the host engine is what needs no
device: the six malformed-call rows of `Small_SpatialWindowDotMalformed`, the zero-batch weight
gradient, and the launch-shape decision of `Small_SpatialWindowDotPlan`, which hands `plan_axis` a
CPU profile value instead of reading the device. `WeightGradientIsExactInBothLaunchShapes` stays
`Medium_` for the exactness and records the cooperative flag of the real device as a property; the
flag is a fact recorded, not a check.

`TheOneRowWindowGivesItsHandWorkedForward`, `...InputGradient` and `...WeightGradient` are the
three results of one window, a test each. `AWindowOfOnlyPaddingGivesAZeroForward` and its two
siblings are the same split.

`ReferenceAndSYCLAgreeToTheBitOnTheForward` and `...OnTheInputGradient` compare bits. The host
conversion to HALF truncates where a device rounds, so a HALF pair below `K_HOST_HALF_TRUNCATION_LIMIT`
may differ by `K_HALF_STEP_BELOW_LIMIT`. Both are derived: the limit is twice the smallest normal
HALF, 2^-13, below which the spacing is the constant 2^-24, which is twice the HALF unit roundoff
times the smallest normal.

`TheThreeKernelsAreAdjoint` skips in the fixture `Medium_SpatialWindowDotAdjoint`, and the two
device-only tests skip in `Medium_SpatialWindowDotDeviceOnly`, so no body holds a skip guard.
