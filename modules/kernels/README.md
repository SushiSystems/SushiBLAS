# The kernel modules

The kernels of the library, one module per family. An operation has a plain C++ kernel under
`reference/`, which is the mathematical ground truth, and a SYCL kernel under `sycl/`, which runs
on the device. The random draws share one fill: `Kernels::SYCL::Random::submit_fill` runs a counter
and a per-distribution transform on the device, and `Kernels::Reference::Random::fill` runs the
same pair on the host. The orthonormalisation sweep has both sides.

`blas_seam_kernels` holds GEMM's pair, the packed product and the access bricks the BLAS kernels
read their operands through. A public seam instantiates them in a consumer's translation unit, so
the module is installed, for the reason given under `blas.hpp` below. The other modules are
internal: a module of the library includes their headers and the install does not ship them.

The paths in the table are relative to `<module>/include/SushiBLAS/<module>/`.

| Module | Path | Holds |
| --- | --- | --- |
| each | `blas.hpp`, `sparse.hpp`, `spatial.hpp`, `random.hpp`, `index.hpp` | The include of every kernel of one family |
| `blas_kernels` | `reference/`, `sycl/` | Levels 1 to 3. `level1.hpp` holds the vector routines of one side and `rotg`, `rotm` and `rotmg` have a file each |
| `sparse_kernels` | `csr_pattern.hpp`, `index_list.hpp` | `CsrPattern` and `IndexList`, how a kernel of either side reads a sparse operand |
| `sparse_kernels` | `reference/`, `sycl/` | The sparse-dense level 1 routines, the CSR products and the triangular solve |
| `spatial_kernels` | `reference/`, `sycl/` | im2col, col2im, pooling, the window product, upsampling, channel and broadcast copies |
| `index_kernels` | `spans.hpp`, `reference/`, `sycl/` | The row copy and row sum by index, and the pick and write of one element per row |
| `random_kernels` | `reference/`, `sycl/` | The host fill loop, the Poisson constants and the reference orthonormalisation sweep; on the device `submit_fill`, Philox4x32-10 with its counters, one transform per distribution, the Poisson and truncated normal draws, and the Gram-Schmidt sweep |
| `signal_kernels` | `fft_plan.hpp`, `reference/`, `sycl/` | The valid-mode convolution and the batched FFT |
| `linalg_kernels` | `chunked_dot.hpp`, `reference/`, `sycl/` | The batched LU factorisation and solve, and GMRES |
| `blend_kernels` | `reference/`, `sycl/` | The weighted blend of transforms applied to points |

## Files

Each module's own README lists its headers and what each declares:
[blas_kernels](blas_kernels/README.md), [blas_seam_kernels](blas_seam_kernels/README.md),
[sparse_kernels](sparse_kernels/README.md), [spatial_kernels](spatial_kernels/README.md),
[signal_kernels](signal_kernels/README.md), [linalg_kernels](linalg_kernels/README.md),
[blend_kernels](blend_kernels/README.md), [index_kernels](index_kernels/README.md) and [random_kernels](random_kernels/README.md). A kernel header is named after its routine. A
routine and its Hermitian sibling share a header, and so do `ger`, `geru` and `gerc`.

## Notes by file

A source comment in this folder states an invariant in one line, or a `@see` in a symbol block,
and cites this page. The reason behind it is below, under the path of the file that cites it.
A reference to another section of this page names that section's path; a reference to a public
header names the module README that holds the header's notes.

### `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/blas.hpp`

`blas.hpp` includes the kernels of `blas_kernels`, which are internal to the library. It includes GEMM's two kernels as `<SushiBLAS/...>`. Those two live
under `include/` and are installed, because `Dispatch::execute_gemm` in
`<SushiBLAS/blas/dispatch.hpp>` instantiates them in a consumer's translation unit with the
consumer's own epilogue functor. A template that a public seam instantiates cannot stay private.
The rule is: a kernel that a public seam names lives under `modules/kernels/blas_seam_kernels/include/SushiBLAS/blas_seam_kernels/`, split
into `reference/` and `sycl/` the same way, and every other kernel stays here.

### `modules/kernels/sparse_kernels/include/SushiBLAS/sparse_kernels/sparse.hpp`

`sparse.hpp` includes every sparse kernel of the internal `sparse_kernels` module. They
are private to this tree for the reason given under `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/blas.hpp` above: `SparseOps` is
compiled into the library, and no public seam instantiates a sparse kernel.

### `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/reference/level1/level1.hpp`

The reference level 1 kernels are unblocked, single-threaded loops. Level 1 is not the tier this
library is tuned for (level 3 is, in the tiled and packed GEMM kernels), so a serial loop that is easy to
check is the right trade.

`nrm2` computes the Euclidean norm in the scaling form xNRM2 specifies, not `sqrt(sum(x*x))`: an
fp32 element past about 1.8e19 squares to infinity and one below about 1e-22 squares to zero. It
carries a running `scale` and sums `(x / scale)^2`, which squares only values near 1, so the
result overflows only when the true norm does.

`abs1` is BLAS's `|Re| + |Im|`, the magnitude xASUM and IxAMAX are defined on. The 2-norm needs
`Re^2 + Im^2`, which `abs1` over-counts by `2|Re||Im|`, so `nrm2` folds the two components of a
complex element separately, as LAPACK's `classq` does.

The reference `nrm2` uses the running maximum as its scale and applies no compensation. The SYCL
kernel rounds its scale to an octave and applies Neumaier's correction, and the two share no code.
A ground truth that shares an implementation with the kernel it checks does not check it.

`nrm2` folds an infinity or a NaN in unscaled, because such an element has no magnitude to be
relative to. That saturates the sum, which is the answer BLAS gives.

`asum` and `dot` form their sums in `Kernels::ReferenceSum`: in `double` for HALF, FLOAT32 and
COMPLEX32, and in a compensated `double` sum for FLOAT64 and COMPLEX64. The result is rounded to
the element type once, on the store. `modules/foundation/reference/README.md`, under
`reference_accumulator.hpp`, says why a reference sums wider than the kernel it judges. Of the other
reference kernels that sum, `gemv`, `symv`, `trmv`, `gbmv`, the shared symmetric and triangular
loops, `syrk`, `syr2k`, `trsm`, the sparse kernels, the orthonormalisation sweep and
`window_dot_weights` do the same.

### `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/reference/level1/rotg.hpp`, `rotm.hpp`, `rotmg.hpp`

`rotg`, `rotm` and `rotmg` have one file each on each side. The arithmetic of `rotg` and `rotmg` is
not in them: it is
`givens_rotation` and `modified_givens` under `modules/kernels/blas_seam_kernels/include/SushiBLAS/blas_seam_kernels/`, shared with the
SYCL kernels. The reference `rotg` passes a host square root, `Detail::HostRoot`, where the SYCL
kernel passes `Detail::DeviceRoot`. `rotm` applies the transformation H that a five-element
parameter array describes to every pair `(x_i, y_i)`. Both sides call `Indexing::rotm_apply` of
`modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/rotm_index.hpp`, and the identity flag
(-2) leaves the pair alone. The SYCL kernel runs `RotmOp` once per pair through
`Launch::strided_zip_inplace`: as a plain pointer loop over two `Launch::contiguous_view`s when
both increments are 1, over two `Launch::strided_view`s otherwise.

### `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/reference/level2/symmetric_product.hpp`, `triangular_product.hpp`, `triangular_solve.hpp`

Three loops written once over an access brick and shared by the band and the packed routines.
`symmetric_product` is the matrix-vector product of a symmetric or Hermitian matrix of which one
triangle is stored: `sbmv` and `hbmv` call it with a `BandAccess`, `spmv` and `hpmv` with a
`PackedAccess`. `triangular_product` is `x = op(A) * x` in place, shared by `tbmv` and `tpmv`, and
`triangular_solve` is the substitution of `tbsv`, `tpsv` and the dense TRSV reference, which reads
op(A) through `OperandAccess`. A brick bounds the stored part of a row, so each loop visits only
what the storage holds. `symv` and `trmv` keep their own kernels, and so does `trsv`, which reads
op(A) through `OperandAccess` and calls `triangular_solve`.

`gbmv`, `spr` and `spr2` have a kernel each: `gbmv` reads a general band through `BandAccess`,
and `spr`, `hpr`, `spr2` and `hpr2` write a packed triangle through `PackedAccess`. The
conjugation policy, `Unconjugated` or `Conjugated`, is the only difference between a symmetric
routine and its Hermitian sibling in every one of these files but `spr.hpp`, where `hpr` also
takes a real `alpha`.

### `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/reference/level2/trmv.hpp`

`trmv` runs in place without a temporary copy of `x`. The effective triangle of op(A) sets the
direction of the walk: upper if the support after the transpose is k >= i, lower otherwise. The
walk visits `i` in the order that reads each `x[i]` before the kernel overwrites it and never
after.

### `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/reference/level3/syrk.hpp`

`syrk` addresses its operand by the same two-stride rule as `Reference::gemm`. The identity that
catches an inverted `ColumnMajor` arm is in `modules/kernels/blas_seam_kernels/README.md`, under
`reference/level3/gemm.hpp`.

### `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/reference/level3/syr2k.hpp`

`syr2k` computes `C = alpha * op(A) * Conj(op(B))^T + Conj(alpha) * op(B) * Conj(op(A))^T +
beta * C` on one triangle of C. Under `Unconjugated` that is SYR2K and under `Conjugated` HER2K,
whose `beta` is real and whose diagonal is stored real. A zero `beta` does not read the prior C.

### `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/reference/level3/trsm.hpp`

The left side is solved one column of B at a time, by forward substitution when the effective
triangle of A is lower and by backward substitution when it is upper. The section on
`modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/sycl/level3/triangular_system.hpp` below derives the effective triangle. The right
side is the same system transposed once more, row by row: X\*op(A) = alpha\*B is equivalent to
op(A)^T \* X^T = alpha\*B^T.

The solved elements are carried between steps in a `RunningSolution`, so a HALF solve does not
round each element to HALF before a later row reads it. Where that needs a wide copy, the
reference allocates it on the host, indexed like B.

### `modules/kernels/random_kernels`

The notes on the fill kernel, Philox, the Poisson and truncated normal draws and the orthonormalisation sweep are in [random_kernels/README.md](random_kernels/README.md).

### `modules/kernels/sparse_kernels/include/SushiBLAS/sparse_kernels/csr_pattern.hpp`, `index_list.hpp`

`CsrPattern` holds the shape, the index base and the two index arrays of a CSR matrix, and
`row_begin`, `row_end` and `column` return zero-based values whatever the base and whether the
indices are INT32 or INT64. `IndexList` does the same for the stored positions of a sparse
vector. Both are in neither `reference/` nor `sycl/` because both sides read through them.

### `modules/kernels/sparse_kernels/include/SushiBLAS/sparse_kernels/reference/structure.hpp`

`find_defect` walks the index arrays of a CSR matrix or a sparse vector and names the first rule
they break as a `StructureDefect`: a first offset that is not the index base, a row that ends
before it starts, a last offset that does not name the entry count, an index outside the operand,
a position stored twice. A sparse kernel takes its structure on trust, because the record-time
checks in `modules/operations/sparse/include/SushiBLAS/sparse/` cannot read the arrays. The reference kernels call
`find_defect` inside an `SB_ASSERT`, which aborts in a build without `NDEBUG` and is empty with
it.

### `modules/kernels/sparse_kernels/include/SushiBLAS/sparse_kernels/reference/level1.hpp`, `spmv.hpp`, `spmm.hpp`, `spsymv.hpp`, `sptrsv.hpp`

Plain loops in stored order. `spmv` and `spmm` go row by row; `spsymv` reads the one stored
triangle and applies each off-diagonal entry on both sides, conjugated under `Conjugated` for
`sphemv`; `sptrsv` solves a lower op(A) from row 0 down and an upper one upwards, carrying the
solution in a `RunningSolution`. The dot products sum in a `ReferenceSum`.

### `modules/kernels/spatial_kernels/include/SushiBLAS/spatial_kernels/reference/broadcast.hpp`

No kernel in `broadcast.hpp` accumulates. Each one writes one output element per iteration from
one input element and at most two per-channel scalars. There is no running total, no reduction,
and no operand whose combination order could differ between two runs or between the reference and
the device. The other spatial kernels do accumulate, and they are written as gathers, never as
atomic scatters, to keep that order fixed. Here there is no order to fix, so the reference and the
SYCL kernel agree bit for bit, and the test that compares them checks indexing arithmetic.

`channel_affine` computes `out[n,h,w,c] = in[n,h,w,c] * gamma[c] + beta[c]`. That is the apply
half of BatchNorm, and all of BatchNorm in evaluation mode. `gamma` and `beta` are rank-1 `[C]`
operands addressed through their own strides, so a parameter vector that is a view into a packed
parameter arena works without a compacting copy.

`broadcast_spatial` computes `out[n,h,w,c] = in[n,c] * scale`. With `scale = 1/(H*W)` it is the
backward of global average pooling. Its input is rank-2, so the input's two strides are parameters
and not fields of `span`. A `Spatial::WindowSpan` has four input strides, and only two of them
would mean anything here; a reader would have to rule out the other two.

`layout_convert` is the boundary transpose between NCHW and NHWC. It has no direction flag. Both
sides are indexed through their own four strides, so the caller chooses the direction by handing
in an output with different strides, and one kernel serves both directions.

### `modules/kernels/spatial_kernels/include/SushiBLAS/spatial_kernels/reference/channels.hpp`

`copy_channel_range` is all of channel concatenation and channel slicing (design decision D-A6).
Concatenation is this copy with the source's offset at zero, and slicing is the same copy with the
destination's offset at zero. Once the offsets are named nothing distinguishes the two directions,
so there is one kernel and two public names.

`span` carries the shared `[N, H, W]` grid and both operands' strides: `in_*` describes the
source and `out_*` the destination. The kernel does not read `span.channels`. The width of the
copy is `count`, which differs from either tensor's channel count and has to be passed.
`span.out_h` and `span.out_w` hold the input extents, because a copy has no window and so no
output extent of its own.

### `modules/kernels/spatial_kernels/include/SushiBLAS/spatial_kernels/reference/col2im.hpp`

`col2im` is the transpose of `im2col` and its gradient. It is written as a gather: the loop nest
runs over output pixels, and each pixel finds the column entries that read it and sums them. The
scatter form walks the column matrix and adds each entry into the pixel it came from. On
overlapping windows that needs an atomic add, and a floating-point atomic add combines in an order
that varies between runs. SushiBLAS links `sushiruntime_deterministic_fp` PUBLIC, so the library
cannot accept that.

The terms `col2im` sums and the order it sums them in depend only on the geometry, so two runs
perform the same additions on the same values in the same order.

The divisibility test inverts the stride. Window row `h_o` reads pixel `h` through tap `r` exactly
when `h_o * stride_h - pad_top + r * dilation_h == h`, so `h_o` exists only if
`h + pad_top - r * dilation_h` is non-negative and divisible by `stride_h`. Without that test
every pixel looks as though every tap reads it.

`col2im` writes every pixel exactly once. A pixel that no window reads gets an explicit zero, so
the destination needs no prior clear.

### `modules/kernels/spatial_kernels/include/SushiBLAS/spatial_kernels/reference/im2col.hpp`

The reference `im2col` is the specification of `im2col` and the answer
`ExecutionMode::ForceReference` produces. It is a plain nest of loops in index order, because a
reference kernel with an optimisation in it is a second implementation that can be wrong.

`ExecutionMode` has no mode that runs both kernels. The comparison is in
`tests/operations/spatial/test_spatial/test_spatial_im2col.cpp`, which runs the two forced modes into two buffers
and checks them bit for bit.

An out-of-bounds tap writes zero. Padding never exists as a padded copy of the input, which saves
a pass over the whole tensor here and a crop in `col2im`.

### `modules/kernels/spatial_kernels/include/SushiBLAS/spatial_kernels/reference/pool_avg.hpp`

`pool_avg` divides by `kernel_h * kernel_w`, which counts padded taps that contributed nothing.
That is PyTorch's `count_include_pad=True`, its default, and so what a network ported from PyTorch
expects. Dividing by the number of in-bounds taps is defensible and gives different numbers at
every border pixel of every padded pool. A test that does not pad cannot see the choice, so it is
recorded here and pinned by a test named for it.

`pool_avg` sums in ascending `(r, s)` order, so the additions depend only on the geometry and two
runs perform them identically.

`pool_avg_backward` uses the same divisibility gather as `pool_max_backward`. It is a separate
function, not the same one behind a mode flag. It adds `dy / area` for every window that covers
the pixel and tests no index. The two share a loop shape and nothing else: one selects through a
recorded index, the other broadcasts a constant. Folding them together would put a branch in the
inner loop. The divisor is the window area, as in `pool_avg`.

### `modules/kernels/spatial_kernels/include/SushiBLAS/spatial_kernels/reference/pool_max.hpp`

The running maximum in `pool_max` starts at the lowest finite value of `T`, never at zero. Padding
is the absence of an element, and a maximum that starts at zero turns every all-negative border
window into 0. That is a plausible number, and no shape or dtype assertion catches it.

The first in-bounds tap is taken whatever its value, so a window whose every tap is -inf outputs
-inf and records that tap's index.

A tie keeps the first element in scan order (`>`, not `>=`). The recorded index is then
single-valued, and the equality test in `pool_max_backward` cannot match two taps of one window.
PyTorch follows the same convention.

The recorded index is the logical flat position `((n*H + h)*W + w)*C + c`. A strided offset into
this particular view would stop being comparable when the gradient arrives through an alias of the
same image with different strides.

A window with no in-bounds tap cannot occur, because `pooling_span_for` refuses any geometry that
leaves one window entirely in the padding. Such a window would record index -1, which matches no
pixel, and its gradient would be dropped and not misrouted.

A NaN tap wins its window: the first NaN in scan order is the output and its index is recorded, and
later taps do not replace it. The reference and SYCL kernels apply the same rule.

`pool_max_backward` is a gather over the windows that could have selected each input pixel. It
uses the same divisibility walk as `col2im`, with an equality test on the recorded index. The
scatter form walks the output and adds each gradient into the pixel its index names. Wherever
windows overlap that needs a floating-point atomic add, which combines in an order that varies
between runs. `modules/engine/engine/README.md`, under `spatial.hpp`, says why the library
cannot accept that.

A pixel that several overlapping windows selected accumulates all their gradients, in ascending
`(r, s)` order.

### `modules/kernels/spatial_kernels/include/SushiBLAS/spatial_kernels/reference/upsample.hpp`

`upsample_nearest` computes `out[n, h_o, w_o, c] = in[n, h_o / scale_h, w_o / scale_w, c]`. It
copies and does no arithmetic, so the output's bit patterns are the input's.

Its span carries the two operands' extents and strides and a default-constructed
`Spatial::ConvGeometry`, which the kernel does not use. Nearest-neighbour upsampling needs two
numbers, and a `ConvGeometry` holds eight.

`upsample_nearest_backward` makes one pass per input pixel and gathers the fixed
`scale_h * scale_w` output elements that read it, in ascending `(dh, dw)` order. It scatters
nothing and adds nothing twice, so it uses no atomic and two runs sum identically.

### `modules/kernels/spatial_kernels/include/SushiBLAS/spatial_kernels/reference/window_dot.hpp`, `window_dot_weights.hpp`

`window_dot` is a per-channel weighted window sum: output element `(n, h_o, w_o, c)` sums
`in * weights` over the taps of its window, each channel against its own taps, in ascending
`(r, s)` order. A tap outside the input is skipped, which is what a zero padding would have
contributed. The sum is formed in `Accumulator<T>` and rounded once on the store.

`window_dot_backward` is a gather, like `col2im`: each input element finds the windows that read
it by the divisibility test described under `modules/kernels/spatial_kernels/include/SushiBLAS/spatial_kernels/reference/col2im.hpp` above, and
sums `dy * weights` over them. Every element of `dx` is written.

`window_dot_weights_backward` sums, for each tap of each channel, every output gradient times the
input element that tap read. The terms are added in ascending `(n, h_o, w_o)` order, so the order
depends only on the geometry. It is a fold of many terms into one value per tap, which is why the
reference sums it in a `ReferenceSum` and the SYCL kernel runs it through
`Reduce::reduce_segments`.

### `modules/kernels/spatial_kernels/include/SushiBLAS/spatial_kernels/spatial.hpp`

`spatial.hpp` includes every spatial kernel of the internal `spatial_kernels` module. They
are private to this tree for the reason given under `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/blas.hpp` above: only a kernel that a
public seam instantiates in a consumer's translation unit has to live under `include/`, and no
spatial kernel is one. The spatial operations are reached only through `SpatialOps`, whose methods
are compiled into this library.

### `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/sycl/level1/level1.hpp`

The elementwise level 1 kernels (`axpy`, `copy`, `scal`, `swap`, `rot`) compute each element
independently. The reductions (`asum`, `nrm2`, `dot`, `dotc`, `iamax`) run through
`Reduce::reduce_indexed` in `<SushiBLAS/reduction/reduce_1d.hpp>`, so they take the same single-pass or
two-stage shape, and the same fixed combination order, as the whole-tensor reductions. `asum` and
a real `dot` fold with `CompensatedSum`, a complex `dot` and `dotc` with `CompensatedComplexSum`,
`nrm2` with `ScaledSumOfSquares` and `iamax` with `RunningArgMax`. A HALF input accumulates in
FLOAT32 and is rounded once when the result is stored. The reference `asum` and `dot` accumulate in
`double`, through `Kernels::ReferenceSum`, and `nrm2` in a plain `double`, so on a long vector the
two modes agree to the precision of the SYCL sum, not bit for bit.

Each reduction takes a scratch pointer and its size in bytes. The caller in `modules/operations/blas/source/level1/`
leases it in the task body through `Internal::lease_blas_scratch` (`operands/scratch_lease.hpp`), on the
device of the body's queue, sized by `Internal::level1_scratch_bytes`: `Reduce::planned_partials` of that device over the folded count (2n for a
complex `nrm2`) times `K_LEVEL1_PARTIAL_BYTES`, the largest partial any of the five kernels stores
(a `std::complex<double>` or an `IndexedValue<double>`, 16 bytes). Each kernel divides the bytes by
its own partial size, and `partial_capacity` refuses at compile time a partial larger than the
constant.

The arithmetic of each elementwise routine is a functor: `AxpyOp`, `CopyOp`, `ScalOp`, `SwapOp`,
`RotOp`, and `RotFromScalarsOp`, which reads c and s from two device scalars and calls `RotOp`.
`RotmOp` is the same for `rotm`. `axpy`, `copy`, `scal`, `swap`, `rot` and `rotm` launch a functor
through `Launch::strided_map` (`axpy`, `copy`, `scal`) or `Launch::strided_zip_inplace` (`swap`,
`rot`, `rotm`) of `<SushiBLAS/launch/strided_map.hpp>`, over the views of
`<SushiBLAS/launch/element_view.hpp>`, and pick the shape by their increments. With every
increment one they pass `Launch::contiguous_view`s, and the contiguous overloads launch through
`Launch::map` and `Launch::zip_inplace`, which take the 128-bit wide path when every operand is
aligned to it. Any other increment passes `Launch::strided_view<T, 1>`s, which launch through
`Launch::indexed` and read `data[i * increment]`. `rot` with c and s read from device scalars
(`RotFromScalarsOp`) always takes the strided shape. Both shapes get the device-dependent geometry
of every elementwise operation, flat on a CPU and grid-stride on a GPU, and both compute each
element with the same functor, so the shape changes no result. The gain of the wide path on the
RTX 3080 Ti is unmeasured until RW-92 runs.

`nrm2` computes the scaling 2-norm through the library's own accumulator,
`Reduce::ScaledSumOfSquares`, and holds no second copy of the algorithm.
[the architecture page](../../docs/architecture/FIXED_ORDER_FOLD.md), under `ScaledSumOfSquares`, describes the accumulator and
says why `sqrt(sum(x*x))` is wrong at both ends of the range. The reference kernel computes the
same norm a different way on purpose; see
`modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/reference/level1/level1.hpp` above.
`nrm2` folds a complex element as two reals, because a 2-norm does not take `abs1`.

### `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/sycl/level2/gemv.hpp`

`gemv` runs `Detail::row_product` over a `DenseBrick` into a `BlendStore`, `gbmv` over a
`BandBrick`. The row product has three shapes, and `Detail::choose_row_shape` in `row_shape.hpp`
picks one for `gemv`, `gbmv`, `symv`, `trmv`, `tbmv`, `tpmv`, `sbmv` and `spmv`. The per-item shape launches through
`Launch::indexed`, so its grid is the one `<SushiBLAS/launch/launch_1d.hpp>` plans for the device:
flat on a CPU, and on a GPU a grid-stride loop capped at what the machine can hold resident. Each
work-item reduces one whole row of `op(A)`. That reduction is why neither kernel can use
`Launch::map`: the output at index `o` is a function of `in_len` inputs, not of `in[o]`.

The work-group shape, in `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/sycl/level2/row_reduction.hpp`, gives each output element
one work-group. `reduce_row_windows_by_group` launches them through `Launch::per_group`, and each
group runs `Reduce::group_fold<Reduce::PlainSum, T, Reduce::SubGroupTailEnding>` over a
`Reduce::LaneWalk` of the row's window. The work-items read the row at consecutive addresses, keep
strided partial sums, and fold them in a halving tree of fixed order, so the same device repeats a
result to the bit. The tree runs through local memory, one barrier a level, until it is as wide as
one sub-group; for a real partial whose sub-group width is a power of two no larger than the
group, sub-group 0 takes the last levels through `sycl::shift_group_left`, lane l adding lane
l + off as the tree would, so the shuffles give the bits the tree gives with log2 of the
sub-group width fewer barriers.
`row_reduction_width` says whether a row is long enough for the work-group shape: it is when
`Reduce::planned_partials` would split a one-dimensional reduction of the row's length into two
stages on that device. On a CPU that means a row of at least `Reduce::K_CPU_TWO_STAGE_MIN_ELEMENTS`
elements. The tiled shape and the selector's table are in `modules/kernels/blas_kernels/README.md`.

### `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/sycl/level2/rank_update.hpp`, `ger.hpp`, `syr.hpp`, `syr2.hpp`, `spr.hpp`, `spr2.hpp`

`Detail::rank_update` is the one kernel of the five rank updates and their Hermitian siblings. It
launches through `Launch::flat_indexed_2d`, a flat `sycl::range<2>`, unlike `gemv` and `symv`, which
use `Launch::indexed`: `<SushiBLAS/launch/launch_1d.hpp>` plans one-dimensional geometries, `A` is
addressed by `(i, j)` under a runtime layout with two different strides, and flattening the index
to `i * n + j` would cost a division and a modulo per work-item and leave the backend no
two-dimensional work-group. A planned two-dimensional grid beside `plan_1d` is not built.

Three types fill the kernel, and each routine names its own:

- `Cells` says which elements the launch visits: `FullCells` for `ger`, `TriangleCells` for `syr`
  and `syr2` (one triangle of a dense square), `PackedCells` for `spr` and `spr2` (the stored
  triangle of a `PackedAccess`). Each gives the two extents, `rows_are_slow`, `coord`, `holds` and `index`, with the
  axis the elements are adjacent on last, so neighbouring work-items write neighbouring elements.
  A work-item whose cell is not held returns at once.
- `Term` returns the update of one element in `Accumulator<T>`: `RankOneTerm` is
  `(alpha * x_i) * Conj(y_j)` for `ger`, `syr` and `spr` (the last two pass `x` as `y`, and take a
  real `alpha` under HER and HPR); `RankTwoTerm` is `alpha * (x_i * y_j + y_i * x_j)` under
  `Unconjugated` and `alpha * x_i * conj(y_j) + conj(alpha) * y_i * conj(x_j)` under `Conjugated`.
- `Diagonal` is `Unconjugated` or `Conjugated`; `Conjugated` keeps the real part of a diagonal
  element, as HER, HER2, HPR and HPR2 require. `ger` passes `Unconjugated`.

Launching only the `n * (n + 1) / 2` stored elements needs the row and column of a flat offset, a
square root and 64-bit products per work-item; on the RTX 3080 Ti that launch took 0.61 ms for a
FLOAT32 `syr` of order 8192 against 0.40 ms for the square, median of five runs, so
`TriangleCells` and `PackedCells` launch the square. `rank_update_index.hpp` holds the index math
the cells share.

### `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/sycl/level2/symv.hpp`

`symv` serves SYMV and HEMV: it takes the conjugation policy as a template parameter, as the
reference kernel does, reads one triangle of A through `mirrored<Conj>` of a `DenseBrick` and the
`uplo` flag, and takes the row shape `choose_row_shape` picks, as described under
`modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/sycl/level2/gemv.hpp` above. The
overloads of `symv`, `spmv` and `sbmv` that take a workspace read each stored tile once, as
`modules/kernels/blas_kernels/README.md` describes.

### `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/sycl/level2/trmv.hpp`

`trmv` runs `triangular_product` (below) on a `DenseBrick`, so it is two launches: a copy of `x`
into a device scratch of `n` elements (`Detail::VectorSnapshot`), then each row product
`sum_k op(A)(i, k) * x(k)` read from the snapshot and written into `x` by an `OverwriteStore`.
Every row reads the snapshot and no row reads `x`, so the rows run in parallel; the in-place
hazard the reference kernel orders its walk around does not exist here. `Level2::trmv` leases
the scratch at record time and no other task touches it.

The row product takes the shape `choose_row_shape` picks, as `gemv` does; the `group_width`
overload runs `Detail::GroupRows` or `Detail::PerItemRows` by hand. The snapshot launch stays in
every shape: a block of rows reads `x` at columns other work-groups overwrite in the same launch.

### `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/sycl/level2/symmetric_product.hpp`, `triangular_product.hpp`, `triangular_solve.hpp`

The SYCL forms of the three shared loops described under
`modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/reference/level2/symmetric_product.hpp` above. `symmetric_product` is
`Detail::row_product` over `mirrored<Conj>` of a `BandBrick` or `PackedBrick` into a
`BlendStore`, in the shape `choose_row_shape` picks (`Detail::PaddedGroupRows` for a work-group);
`symmetric_tile_product` is its tile-once form.

`triangular_product` is the one row driver of TRMV, TBMV and TPMV: a snapshot of `x`, then
`Detail::row_product` over a `TriangleWindow` (inside it `UnitDiagonal` for a unit diagonal).
`tbmv` and `tpmv` take the shape `choose_row_shape` picks for their `AccessBrick`, the longest
row `min(n, k + 1)` for a band and `n` for a packed triangle, the side from the brick's stored
triangle; `Level2::tbmv` and `Level2::tpmv` lease the scratch at record time.

`triangular_solve` is the one-vector solve of TBSV and TPSV: it wraps a `BandAccess` or a
`PackedAccess` in an `AccessBrick`, builds a `TriangleOperand` and a `RightHandSide` of one vector,
and runs `Detail::substitute_triangle<PlannedSolve<SingleTaskSolve>, FusedVectorUpdate<IndexedUpdate>>` with an `InPlaceOpening<T>`. The core is
`blocked_substitution.hpp`, which gathers the core headers and is described under
`modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/sycl/level3/blocked_substitution.hpp`
below. A solved row is subtracted from at most `reach` later rows: the order for a packed
triangle, `k` for a band, so a band update launches `k` work-items and not `n`.

`plan_vector_solve` in `triangular_solve_plan.hpp` picks the block width. It asks `plan_triangular_solve`
whether `min(n, reach)` rows repay the launches of a block, and returns one block of the whole
order when they do not. A band narrower than the break-even therefore still runs as one
sequential task: a row of it depends on the row before, and it has no work to spread.

### `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/sycl/level2/trsv.hpp`

`trsv` solves op(A) * x = b in place for a dense triangle, on the strided vector `x` that holds b
on entry. It plans the blocks with `plan_triangular_solve(profile, n, 1)`, decodes the call with
`triangular_system`, reads op(A) through a `DenseBrick` and runs
`Detail::substitute_triangle<PlannedSolve<IndexedSolve>, FusedVectorUpdate<IndexedUpdate>>` with an `UnscaledOpening<T>`, since TRSV has no alpha.
`x` is addressed through `RightHandSide::step_stride`, so any increment solves without a copy.
When `RunningSolution<T>` needs a workspace, the caller passes `(n - 1) * incx + 1` wide
elements, which the task body of `Level2::trsv` leases at submit.

### `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/sycl/level3/syr2k.hpp`

`syr2k` computes SYR2K, or HER2K under `Conjugated`, as two products, each planned with
`plan_product` and launched with `run_unscratched_product` (both in `blas_seam_kernels`) into a `TriangleStore`
on one triangle of C. The first writes `alpha * op(A) * Conj(op(B))^T + beta * C`; the second
depends on it and adds `Conj(alpha) * op(B) * Conj(op(A))^T` with a beta of one. Only the second
store keeps the real part of a HER2K diagonal, so the imaginary parts the two halves leave there
cancel before it is cut. A zero `beta` does not read the prior C. Neither product is given scratch
and the triangle store skips blocks, so the plan is the tiled kernel or the no-local kernel.

The two launches cost a second launch and a second pass over the triangle of C. One launch over a
K of `2k` would need a brick joining two matrices, which is not an `OperandAccess` and so falls
off the contiguous and vector staging of `gemm_staging.hpp`. Neither cost is measured.

### `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/sycl/level3/syrk.hpp`

No SYRK tiling kernel exists upstream: portBLAS's MissingFeatures document lists SYRK as
unimplemented (see `NOTICE.md`). `syrk` runs C = alpha\*op(A)\*Conj(op(A))^T as the product of
op(A) and its transpose, conjugated under `Conjugated`, restricted to one triangle of C. The
triangle is applied at the store, `Detail::TriangleStore`, so SYRK has no kernel of its own.

`syrk` plans the product with `plan_product` of
`modules/kernels/blas_seam_kernels/include/SushiBLAS/blas_seam_kernels/level3/plan_product.hpp`,
drawn as if the caller could hand scratch over, and settles it with `settle_product_plan` against
the scratch it was given. `run_product` of
`modules/kernels/blas_seam_kernels/include/SushiBLAS/blas_seam_kernels/sycl/level3/run_product.hpp`
then launches the kind the plan names: the packed product, which reports the `GemmPacked` variant,
when the scratch holds its panels; otherwise the tiled GEMM kernel in the role the GEMM chooser
picks, else the no-local kernel. The triangle store skips blocks, so the plan never takes the
depth slices, the matrix units or the depth split. No device is refused for want of a tile. HERK is
the same kernel under `Conjugated`. The caller sizes the scratch with `packed_product_scratch_bytes`
of `modules/operations/blas/include/SushiBLAS/blas/packed_product_scratch.hpp`, which asks
`plan_scratched_product` of `product_scratch.hpp` in the same folder for the plan.

### `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/sycl/level3/triangle_store.hpp`

`Detail::TriangleStore` is the store of SYRK, HERK, SYR2K and HER2K on the packed, tiled and
no-local kernels of `blas_seam_kernels`. Its `wants` skips a macro-block that lies wholly in the triangle C does not keep,
and its call writes `alpha * sum + beta * C` only where the triangle holds the element, the
diagonal through the `Diagonal` policy. Both are forced inline through `SUSHIBLAS_ALWAYS_INLINE`, as `GemmStore`'s are.

`second_factor` (`rank_k_factor.hpp`) builds the access of Conj(op(Y))^T both kernels read.

### `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/sycl/level3/trsm.hpp`

The substitution in TRSM is sequential along one matrix dimension. Each of the `n` columns (left
side) or `m` rows (right side) is an independent triangular solve against the same A, with no data
hazard between them. `trsm` decodes the call with `triangular_system`, wraps op(A) in a
`TriangleOperand<T, DenseBrick>` and B in a `RightHandSide`, plans the diagonal blocks with
`plan_triangular_solve`, and runs `Detail::substitute_triangle<PlannedSolve<IndexedSolve>, PlannedUpdate>`
with a `ScaledOpening<T>{alpha}`. The solves of the independent vectors run in parallel, and each
substitution is cut into diagonal blocks so that the work between blocks is parallel too. The
core is described under
`modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/sycl/level3/blocked_substitution.hpp`.

The solved elements are carried in a `RunningSolution`. For HALF that needs a workspace of
`batch_size * m * n` wide elements, which the operation's task body leases at submit; for every other
type the solution lives in B and the workspace is never read.

### `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/sycl/level3/blocked_substitution.hpp`

`Detail::substitute_in_blocks` is the one core of TRSM, TRSV, TBSV and TPSV; the kernel of each
routine only fills in five types:

- `TriangleOperand<T, Brick>`: the brick that reads op(A), the batch stride, the order, `reach`
  (the later steps one solved step is subtracted from, at most) and `forward`.
  `UnitDiagonal<Brick>` wraps the brick when the diagonal is one.
- `RightHandSide<T>`: the steps by vectors with their strides, the batch, and the wide workspace
  of a `RunningSolution`, which is addressed like B.
- The opening, which says how an unknown no pass has touched reads: `ScaledOpening` reads
  `alpha * b` (TRSM), `UnscaledOpening` reads `b` (TRSV), and both open inside the first pass.
  `InPlaceOpening` (TBSV, TPSV) reads the running solution, which a first `SubstitutionOpen`
  launch fills when `RunningSolution<T>` needs a workspace.
- The launch policy of a block's solve. `IndexedSolve` runs one work-item per vector and batch
  entry through `Launch::indexed`, and `SingleTaskSolve` runs the one vector as a single task;
  both solve the block's steps in order in that work-item. `GroupSolve` runs one work-group per
  vector with one work-item per step: the item of a step solves it, and after a barrier every
  later step subtracts it, in the order the serial solve takes, so the bits are the same. It reads
  its coefficients from a panel of `group_panel_columns` columns staged in local memory, which the
  work-items load together along the stored axis of the brick (down the columns when
  `contiguous_columns()` holds, along the rows otherwise). A panel row holds one column more than
  the panel, so the work-items' reads of one column fall in different banks. `LaneSolve` runs one
  work-group per group of up to `K_LANE_SOLVE_VECTORS` (64) vectors of one batch entry, a work-item
  per vector; the group stages `lane_panel_rows` rows of the block at a time and each work-item
  solves those rows for its vector in the serial order. What a panel holds is what
  `SubstitutionBlock::reads` says, and that reads the brick's row windows, so a band or packed
  triangle stages only what it stores. `PlannedSolve<Serial>` launches what `choose_solve_launch`
  names: `GroupSolve` where `solves_block_by_group` holds and a panel column fits, `LaneSolve`
  where `solves_block_by_lanes` holds (no CPU, at least `K_LANE_SOLVE_MIN_VECTORS` streams,
  streams times width above the resident work-items, one row in local memory), and `Serial`
  otherwise: `PlannedSolve<IndexedSolve>` for TRSM and TRSV, `PlannedSolve<SingleTaskSolve>` for
  TBSV and TPSV.
- The launch policy of a block's trailing update, a type with a static `submit(queue, deps, block,
  trailing)`. `IndexedUpdate` runs `SubstitutionUpdate`, one work-item per unknown the block
  reaches. `ProductUpdate` (`product_update.hpp`) runs the update as one product on `run_unscratched_product`,
  described below. `PlannedUpdate` takes `ProductUpdate` where the block's type allows it and
  `updates_by_product` holds, and `IndexedUpdate` otherwise. `FusedVectorUpdate<Unfused, Gate>`
  submits through `Unfused`, and where `Gate::fuses` holds (`PlannedFusion` asks
  `fuses_vector_update`: one stream, more than one block, a group solve the device takes) the
  driver runs the fused form below. TRSM takes `PlannedUpdate`; TRSV, TBSV and TPSV take
  `FusedVectorUpdate<IndexedUpdate>`.

`substitute_in_blocks` solves a run of blocks by halves: the first half, one update of the rest
of the run by it (as far as `reach` allows), then the second half; one block is one solve launch,
and every launch waits on the one before. Each update's depth is its first half, so under
`ProductUpdate` the products are near square. `SubstitutionUpdate` runs one work-item per unknown
an update reaches, subtracting in column order, so under `IndexedUpdate` the result has the bits
of the unblocked solve. An update opens its steps exactly when its solved range starts the
triangle.

`substitute_fused_blocks` runs a one-vector solve under `FusedVectorUpdate` as one launch per
block. In launch k, work-group 0 has a work-item per step of block k; each applies block k - 1 to
its own step, then the group solves block k as `GroupSolve` does. The other groups apply block
k - 1 to the steps past block k. No group waits on another: a launch reads only what earlier
launches wrote, or what the same work-item wrote just before. The column order is the unfused
one, so are the bits; 32 blocks take 32 launches instead of 63.

`ProductUpdate` computes `B(trailing, :) = running - A(trailing, block) * X(block, :)` per batch
entry. The operands are views: `A` from the coefficient's `OperandAccess`, offset to the first
trailing step and the first block column; `X` and the trailing rows from the right-hand side's
step and vector strides, offset to their first step. The trailing steps and the block's steps are
disjoint rows of one array, so the product reads no unknown it writes. `OpenedSubtractStore`
writes `running - sum`, `running` being what the opening gives the unknown, so the first pass
still reads `alpha * b`. The plan is drawn without scratch and the store declares no
`K_WRITES_EVERY_BLOCK`, so the kernel is the tiled or the no-local one. `TakesProductUpdate` admits
a block only when `RunningSolution<T>` needs no workspace (HALF is excluded), the brick is a
`DenseBrick` or a `UnitDiagonal<DenseBrick>` (whose off-diagonal reads are the dense brick's) and
the term policy is `RunningSubtraction`; band and packed triangles keep `IndexedUpdate`. The
product sums the block's terms in its own order, so a TRSM result may differ in the last bits from
`Reference::trsm` on inexact data; on random FLOAT32 data the residual stays within
`n * u * |T| |x|`, the backward error bound of substitution (Higham, *Accuracy and Stability of
Numerical Algorithms*, Theorem 8.5), which `Medium_SYCLRecursiveRounding` checks. `updates_by_product` in `product_update_threshold.hpp` takes the product
from `K_PRODUCT_UPDATE_VECTORS` (32) right-hand-side vectors, the columns of the narrowest tile.

### `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/sycl/level3/triangular_system.hpp`

`triangular_system` decodes the side, the triangle, the transpose and the diagonal flag of a TRSM
call into one description, so the kernel has one substitution to write. A `TriangularSystem`
names unknown `(s, v)` as step `s` of the substitution for vector `v`. `coefficient` reads the
factor of unknown `t` in step `s`, `unknown` gives the offset of `(s, v)` in B, and `forward`
says whether step `s` needs the steps below it.

The left side solves op(A)\*X = alpha\*B column by column, so the order is `m`, the vectors are
the `n` columns, and the coefficient access is that of op(A). op(A) is upper exactly when the
transpose flag and `uplo == Upper` differ in truth, and a lower op(A) is solved forward. The
right side solves X\*op(A) = alpha\*B, which is op(A)^T \* X^T = alpha\*B^T: the same system
with both accesses transposed, the order `n`, the vectors the `m` rows, and the direction
reversed.

### `modules/kernels/blas_kernels/include/SushiBLAS/blas_kernels/sycl/level3/triangular_plan.hpp`

`triangular_plan.hpp` includes four headers. `plan_triangular_solve` in `triangular_solve_plan.hpp`
chooses the block size on the host from the device profile, the order of the system and the number
of independent substitutions, `streams` (vectors times batch size). A block is `K_CPU_SOLVE_BLOCK`,
256 steps, on a CPU and `K_GPU_SOLVE_BLOCK`, 128, elsewhere. The plan is one block of the whole
order when `order * idle <= K_SOLVE_BREAK_EVEN_BLOCKS * block * slots`, `slots` being the work-items
the device keeps running at once. An update `PerUnknown` spends as long on a term as the solve, so
blocks only fill idle work-items and `idle` is `slots - streams`. A `Product` sums in the registers
of a tile and is faster on a full device too, so `idle` is `slots`. `trsm_update` names TRSM's.

`solve_local_memory.hpp` sizes the panels against the bytes a launch requests.
`group_solve_local_bytes` counts both arrays of a group solve, the solved values and the panel,
each padded to `K_LOCAL_ARRAY_ALIGNMENT` (16 bytes); `lane_solve_local_bytes` counts a lane
solve's panel. The budget is `local_mem_bytes` less `K_LOCAL_MEMORY_RESERVE` (1024 bytes), left to
the backend. `group_panel_columns` gives the most columns, at most `K_SOLVE_PANEL` (32), whose
bytes fit the budget: a 128-step FLOAT64 block takes 32 columns, 34 816 bytes; a 128-step
COMPLEX128 block on a 48 KiB device takes 21, 47 104 bytes. `lane_panel_rows` sizes a lane panel
alike. `choose_solve_launch` in `solve_launch.hpp` returns a block's `SolveLaunch`, and
`fuses_vector_update` says whether a one-vector solve runs the fused form. SYCL sizes a local array per launch, so every work-group of a fused launch holds
the group solve's bytes, the update groups included: at 34 816 bytes a compute unit with 64 KiB of
local memory keeps one group of 128 resident, where the unfused update is bound by work-items alone.

### `modules/kernels/sparse_kernels/include/SushiBLAS/sparse_kernels/sycl/row_blocks.hpp`

A CSR product that is transposed, or symmetric from one stored triangle, scatters: one stored
entry adds into an output element chosen by its column, and two rows can choose the same one.
Giving each row a work-item would need an atomic add, whose combination order varies between
runs. The kernels split the rows into blocks instead. `scatter_blocks` picks the count: the
smallest of the compute units of a CPU or the resident work-groups of another device,
`K_MAX_SCATTER_BLOCKS` = 512, and the count at which the partial sums reach
`K_SCATTER_PARTIALS_PER_ENTRY` = 2 per stored entry, and never below 1 while the result has an
element. `outputs` is the number of elements of the whole result: `cols` for `spmv`, `rows` for
`spsymv`, `cols * nrhs` for `spmm`. `Indexing::block_first_row` (in `row_block_index.hpp`) cuts the
rows so the blocks hold about the same number of entries.

`Detail::launch_scatter` launches one work-item per block and output column, and each runs
`scatter_block`: it zeroes its slice of the scratch, then walks its block's rows in order and asks
a `RowScatter` (`begin_row(i, column)`) to add each stored entry into the slice. The slice of
block `b` and column `r` is the `outputs`-long run at `partial_index(b, outputs * columns,
r * outputs)`, so one work-item alone writes it. A second launch, `Detail::fold_blocks`, runs one
work-item per element of the result: it sums the blocks' partials in ascending block order and
hands the sum to the store, which writes `alpha * sum + beta * y` once. Ascending block order is
ascending row order, so the sum has one fixed order on a given device, and alpha and beta apply
once, in the store, never per block.

### `modules/kernels/sparse_kernels/include/SushiBLAS/sparse_kernels/sycl/level1.hpp`, `spmv.hpp`, `spmm.hpp`, `spsymv.hpp`, `sptrsv.hpp`

The level 1 routines run one work-item per stored entry. `axpyi`, `gthrz`, `sctr` and `roti`
write the dense vector at stored positions, and their precondition is that no position is stored
twice, so no two work-items write one element. The dot products fold through a compensated sum,
as the dense `dot` does.

`spmv` without a transpose folds each row of the output through `csr_row_fold`, on
`csr_row_lanes` lanes or one work-item. `spmm` without a transpose gives each element of C one
work-item, split into a row and a right-hand side by `Indexing::rhs_coord`, and folds that row of A
against its column of B. With a transpose both gather over the column view `build_csc_view` lays
out in scratch, one work-item an output element taking its column's entries in ascending row
(`csc_view.hpp`, `csc_gather.hpp`). Past 32-bit counts they scatter through `row_blocks.hpp`, as
`spsymv` does in every case: `Detail::TransposedMatrixScatter` adds the entries of row `i` times
`B(i, r)` into the partial sums of column `r`, and `fold_blocks` stores each element of C once
through `BlendStore`. No element has two writers in any path, and a transposed result may differ
in the last bits from a row-by-row sum. `sptrsv` sweeps an untransposed system of more than one row
off a CPU in windows of 32 rows in one work-group (`sptrsv_sweep.hpp`), and a transposed one the
same way over the column view (`sptrsv_by_columns.hpp`); any other one work-item solves in order, a
lower op(A) from row 0 down and an upper one upwards. A caller that holds an `SptrsvLevelSchedule`
solves by level sets instead (`sptrsv_levels.hpp`).

### `modules/kernels/spatial_kernels/include/SushiBLAS/spatial_kernels/sycl/window_dot.hpp`, `window_dot_weights.hpp`

`window_dot` runs one work-item per output element and `window_dot_backward` one per input
element, each summing its own terms in the order the reference kernel does. Neither file contains
a `sycl::atomic_ref`. `window_dot_weights_backward` reduces, for each tap of each channel, the
`N * H_o * W_o` terms of that tap's gradient through `Reduce::reduce_segments`: the taps are the
segments, `Detail` functors open a tap's terms and store its sum, and the fold has the fixed
order of the segmented reduction in `<SushiBLAS/reduction/reduce_axis.hpp>`.

### `modules/kernels/spatial_kernels/include/SushiBLAS/spatial_kernels/sycl/broadcast.hpp`

No kernel in the SYCL `broadcast.hpp` accumulates. Each work-item writes one output element from
one input element and at most two per-channel scalars. There is no reduction, no running total, and
nothing whose combination order could vary between two runs or differ from the reference kernel's.
The file contains no `sycl::reduction`, no `sycl::reduce_over_group` and no floating-point
`sycl::atomic_ref`, and none may be added. The pooling backwards avoid those constructs as a
constraint; these operations have no overlap to combine at all.

`channel_affine` runs one work-item per output element and addresses `gamma` and `beta` through
their own strides. `broadcast_spatial` runs one work-item per output element, each reading the
single `(n, c)` entry its position selects. `layout_convert` indexes each side through its own four
strides and has no direction flag. The reasons for all three are under
`modules/kernels/spatial_kernels/include/SushiBLAS/spatial_kernels/reference/broadcast.hpp` above.

`layout_convert` has two shapes. When both sides store each image plane linearly and the axis
adjacent in the input, the channels or the pixels, is the one not adjacent in the output,
`Indexing::transposes` (in `transpose_index.hpp`) fills an `Indexing::TransposePlan` and `Detail::transpose_images` copies each
image as a matrix through 32 x 32 local tiles padded to 33 columns: a group of 8 x 32 work-items
reads a tile along the input's adjacent axis and writes it along the output's, so both sides are
coalesced and a column of the tile spreads over the banks. NHWC to NCHW and back both take it.
Any other pair of strides runs one work-item per element. The gain of the tiles is unmeasured
until RW-92 runs.

### `modules/kernels/spatial_kernels/include/SushiBLAS/spatial_kernels/sycl/channels.hpp`

`copy_channel_range` runs one work-item per copied element, `N * H * W * count` of them. The
copied-channel index is innermost, so an NHWC copy of a contiguous range reads and writes
consecutive addresses. `modules/kernels/spatial_kernels/include/SushiBLAS/spatial_kernels/reference/channels.hpp` above says why one kernel serves
both concatenation and slicing, and what `span` carries.

### `modules/kernels/spatial_kernels/include/SushiBLAS/spatial_kernels/sycl/col2im.hpp`

`col2im` runs one work-item per input-image element, each summing its own contributions in
ascending `(r, s)` order. The file contains no `sycl::atomic_ref` and none may be added, for the
reason given under `modules/kernels/spatial_kernels/include/SushiBLAS/spatial_kernels/reference/col2im.hpp`
above, which also explains how the divisibility test inverts the stride.

### `modules/kernels/spatial_kernels/include/SushiBLAS/spatial_kernels/sycl/im2col.hpp`

`im2col` runs one work-item per output element, which makes it a gather: every item writes exactly
one entry and reads exactly one input element, or none for a padded tap. No two items write the
same address, so there is nothing to synchronise and nothing whose combination order could vary
between runs. Consecutive items differ in `c` first, so a sub-group reads a contiguous run of
channels, which is part of the case for the NHWC layout.

### `modules/kernels/spatial_kernels/include/SushiBLAS/spatial_kernels/sycl/pool_avg.hpp`

`pool_avg` runs one work-item per output element. `modules/kernels/spatial_kernels/include/SushiBLAS/spatial_kernels/reference/pool_avg.hpp` above
says why the divisor counts padded taps (`count_include_pad=True`). `pool_avg_backward` runs one
work-item per input element, each gathering its own share. The file contains no
`sycl::atomic_ref` and none may be added.

### `modules/kernels/spatial_kernels/include/SushiBLAS/spatial_kernels/sycl/pool_max.hpp`

`pool_max` runs one work-item per output element. It must match two conventions of the reference
kernel, both explained under `modules/kernels/spatial_kernels/include/SushiBLAS/spatial_kernels/reference/pool_max.hpp` above: the running maximum
starts at `lowest()` and never at zero, and a tie keeps the first element in scan order.
`pool_max_backward` runs one work-item per input element, each gathering its own contributions.
The file contains no `sycl::atomic_ref` and none may be added, for the reason given in the same
section.

### `modules/kernels/spatial_kernels/include/SushiBLAS/spatial_kernels/sycl/upsample.hpp`

`upsample_nearest` runs one work-item per output element, addressed as
`modules/kernels/spatial_kernels/include/SushiBLAS/spatial_kernels/reference/upsample.hpp` above describes.
`upsample_nearest_backward` runs one work-item per input element, each gathering its own fixed
`scale_h * scale_w` block in ascending order. The file contains no `sycl::atomic_ref` and none may
be added.

## Kernels that submit more than once

A kernel function that submits several kernels in one body returns `Device::SubmittedEvents`, which converts to its last event, so a caller that orders against one event is unchanged. The recorder hands every event to the runtime, which times the whole body. The functions that do: `Reduce::reduce_indexed` and `reduce`, and so `Kernels::SYCL::asum`, `nrm2`, `dot` and `iamax` and the sparse `doti`; `triangular_product` and `triangular_solve`, and so `trmv`, `tbmv`, `tpmv`, `tbsv`, `tpsv`, `trsv` and `trsm`; the transposed `spmv` and `spmm` and `spsymv`; `Random::orthonormalize`; and the FFT, whose `upload_fft_tables`, `fft_forward` and `fft_inverse` return the events of the table copies and of every pass.

The kernels do not log per launch. What a launch ran as is the profiler's data: the GEMM states its variant with an instant.

## Designs

<!-- designs:begin -->
- [PUBLIC_SEAM](../../docs/design/PUBLIC_SEAM/README.md): Three properties of the public interface depart from the house C++ style: SYCL types in the interface, exceptions where the style asks for statuses, and kernel headers that are installed.
<!-- designs:end -->
