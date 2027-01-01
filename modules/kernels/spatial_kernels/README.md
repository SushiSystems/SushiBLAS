# spatial_kernels

The reference and SYCL kernels of the window, pooling, channel and broadcast operations. The module
is internal: its headers are not installed. The index and tail math of each kernel sits in the
`*_index.hpp` headers, which include no SYCL header and run on the host and in a kernel; the reference
and the SYCL kernel call the same copy. `modules/kernels/README.md` holds the notes of each
kernel.

It depends on `core` and `support`. Its headers are included as
`<SushiBLAS/spatial_kernels/<name>.hpp>`.

| File | Declares |
| --- | --- |
| `bilinear_taps.hpp` | The taps, the blend and the axis weights that both bilinear kernels share |
| `convolution_finish.hpp` | `ConvolutionFinish`, the bias and the activation a convolution ends with |
| `convolution_product.hpp` | `forward_product`, `weights_product` and `phase_product`, the matrix products a convolution and its two gradients are |
| `filter_tap_access.hpp` | `FilterTapAccess`, which reads chosen taps of a filter bank as a matrix |
| `im2col_index.hpp` | The index math of one im2col matrix element, shared by the host and the device |
| `phase_pixels.hpp` | `PhasePixels`, where the pixels of one stride phase lie in an image |
| `pixel_index.hpp` | The flat-index and stride-offset math of an NHWC tensor, shared by the host and the device |
| `pool_max_index.hpp` | The step that decides whether a tap replaces the running max-pool maximum |
| `reference/broadcast.hpp` | The reference kernels of the three broadcast copies |
| `reference/channels.hpp` | The reference kernel that copies a run of channels |
| `reference/col2im.hpp` | The reference kernel of col2im |
| `reference/convolution.hpp` | The reference kernels of a convolution and of its two gradients |
| `reference/im2col.hpp` | The reference kernel of im2col |
| `reference/pool_avg.hpp` | The reference kernels of average pooling and its gradient |
| `reference/pool_max.hpp` | The reference kernels of max pooling and its gradient |
| `reference/upsample.hpp` | The reference kernels of nearest-neighbour upsampling and its gradient |
| `reference/upsample_bilinear.hpp` | The reference kernels of bilinear upsampling and its gradient |
| `reference/window_dot.hpp` | The reference kernels of the per-channel weighted window sum and its input gradient |
| `reference/window_dot_weights.hpp` | The reference kernel of the weight gradient of the per-channel weighted window sum |
| `spatial.hpp` | Includes every spatial kernel, reference and SYCL |
| `stride_phase.hpp` | `StridePhase`, the input pixels a strided convolution's gradient gathers alike |
| `sycl/broadcast.hpp` | The SYCL kernels of the three broadcast copies |
| `sycl/channels.hpp` | The SYCL kernel that copies a run of channels |
| `sycl/col2im.hpp` | The SYCL kernel of col2im |
| `sycl/convolution.hpp` | The SYCL kernels of a convolution and of its two gradients |
| `sycl/im2col.hpp` | The SYCL kernel of im2col |
| `sycl/pool_avg.hpp` | The SYCL kernels of average pooling and its gradient |
| `sycl/pool_max.hpp` | The SYCL kernels of max pooling and its gradient |
| `sycl/upsample.hpp` | The SYCL kernels of nearest-neighbour upsampling and its gradient |
| `sycl/upsample_bilinear.hpp` | The SYCL kernels of bilinear upsampling and its gradient |
| `sycl/window_combine.hpp` | What a window kernel does with each visited cell: `WindowSum`, `WindowMean`, `WindowScaledSum`, `WindowDot`, `WindowArgMax`, `WindowRoutedSum`, `WindowColumnSum` |
| `sycl/window_dot.hpp` | The SYCL kernels of the per-channel weighted window sum and its input gradient |
| `sycl/window_dot_weights.hpp` | The SYCL kernel of the weight gradient of the per-channel weighted window sum |
| `sycl/window_kernel.hpp` | `window_kernel<Walk, Combine>`, the one launch every SYCL window kernel runs through |
| `transpose_index.hpp` | The tile geometry and index math of the transposing layout copy |
| `upsample_index.hpp` | The index math of nearest-neighbour upsampling |
| `window_access.hpp` | `WindowAccess`, which reads the windows of an image as the im2col matrix |
| `window_grid.hpp` | `WindowGrid`, which finds the element a tap of a sliding window reads |
| `window_index.hpp` | The sliding-window index math: gather and scatter coordinates, window and patch coordinates, column and tap offsets |
| `window_split.hpp` | `BatchRange`, `BatchPlace`, `WholePlace`, `WindowSplitShape`, `image_entry_elements` and `window_split_of`, the split of the window kernel along batch entries |
| `window_walk.hpp` | The walks that visit one work-item's window: `GatherWalk`, `ScatterWalk`, `BlockWalk` |

## Convolution without a column matrix

A convolution is the product of the im2col matrix and the filter bank. `im2col` writes that matrix: for
a 3 x 3 window it holds nine copies of the image, which the product then reads back. The kernels here
run the same product on the image itself. `WindowAccess` answers element `(row, element)` of the matrix
from the image, and is an operand of the GEMM in `blas_seam_kernels` like any other access brick.

| Kernel | Product | Reads through |
| --- | --- | --- |
| `convolution` | `[N H_o W_o, taps C] * [taps C, filters]` | `WindowAccess` for the windows, the bank as stored |
| `convolution_weights_backward` | `[filters, N H_o W_o] * [N H_o W_o, taps C]` | `dy` as stored, `WindowAccess` for the windows |
| `convolution_backward` | One for each stride phase: `[pixels, reached taps x filters] * [reached taps x filters, C]` | `WindowAccess` over `dy`, `FilterTapAccess` over the bank |

The tiled GEMM stages a tile of each operand in local memory, four floats a load. A window has no fixed
stride, so `GatheredOperandTraits` promises runs along the channel axis alone, and the fetch computes one
offset for a run of four channels. A run in the padding is four zeros. When the channel count is no
multiple of four a run may cross from one tap to the next, and the operand is then read by element.

The input gradient of a stride of `s` is a sum over the outputs whose window reached a pixel, and the taps
that reach it depend on the pixel's position modulo `s`. `StridePhase` splits the pixels of an axis by
that remainder. Within one phase every pixel is reached by the same taps, so the phase is a dense product,
and its pixels are no other phase's: a stride of 2 on both axes is four products. Each waits for the one
before it, because a task ends with the event of its last kernel. No kernel scatters.

`ConvolutionFinish` is the epilogue of the forward product: it adds the bias of the filter and applies the
identity, a leaky ReLU, a SiLU or a Mish before the store. The kernels are compiled for HALF and FLOAT32. It
computes in the accumulator of the element type, so a HALF sum takes its bias and its activation in FLOAT32
and is rounded once.

## Window kernels
## Window kernels

`window_kernel<Walk, Combine>` launches one work-item per home cell through `Launch::indexed`.
The work-item splits its flat index into `(n, h, w, c)`, channel fastest, asks `Combine::start` for
its state, lets the walk call `Combine::step` once per visited cell, and hands the state to
`Combine::finish`, which writes the home cell and nothing else. No two work-items write the same
element, so no kernel needs an atomic.

| Walk | Home cell | Visits |
| --- | --- | --- |
| `GatherWalk` | Each output element | The input cells its window reads, taps `r` then `s` ascending, padding skipped |
| `ScatterWalk` | Each input element | The output cells whose window reads it, taps `r` then `s` ascending |
| `BlockWalk` | Each input element | The `scale_h` by `scale_w` output block it was repeated into, rows then columns |

`window_kernel` takes a `BatchRange` and launches the home cells of those batch entries only; each
walk's `entry_cells()` is the home cells of one entry. The form without a range covers every entry
and calls the same launch, and so does each kernel below in both of its forms. A home cell keeps
its absolute `(n, h, w, c)`, so a part reads and writes through the whole tensor's pointers and
`pool_max` records the same flat index a whole run records.

`window_split_of` in `window_split.hpp` is the brick's split, pure data: axis 0, the batch entries,
grain 1, no join. Each operand indexed by batch maps to a `WindowedBandMap` of one run per entry,
`entry_stride` elements apart and `entry_elements` long; an operand every part reads whole, such
as the taps of `window_dot`, maps to a `WholeMap`. A part costs `entry_operations` per entry, the
bytes of its own entries per entry, and the whole operands once.

`GatherWalk` and `ScatterWalk` test the row once and skip the whole row when it misses; the column
test sits inside the row loop.

| Kernel | Walk | Combine |
| --- | --- | --- |
| `pool_avg` | `GatherWalk` | `WindowMean`: sum, then divide by the window area once |
| `pool_avg_backward` | `ScatterWalk` | `WindowScaledSum`: each term divided by the area, then summed |
| `pool_max` | `GatherWalk` | `WindowArgMax`: the first live maximum or the first NaN, with its flat index |
| `pool_max_backward` | `ScatterWalk` | `WindowRoutedSum`: the gradients whose argmax is this cell |
| `window_dot` | `GatherWalk` | `WindowDot`: each input times its tap |
| `window_dot_backward` | `ScatterWalk` | `WindowDot`: each gradient times its tap |
| `col2im` | `ScatterWalk` | `WindowColumnSum`: the column entries taken from this cell |
| `upsample_nearest_backward` | `BlockWalk` | `WindowSum` |

Each sum runs in `Accumulator<T>` and is rounded once on the store. The bilinear kernels,
`upsample_nearest`, `im2col`, `layout_convert`, the channel and broadcast copies and
`window_dot_weights` keep their own launches. The reference kernels under `reference/` do not use
the walks or the combines.

## Bilinear upsampling

`upsample_bilinear` interpolates each output pixel from the four input pixels around its centre. The
centre of output index `o` maps to `s = (o + 0.5) / scale - 0.5`, which `bilinear_taps.hpp` holds as
the integer fraction `(2 * o + 1 - scale) / (2 * scale)`: the lower source index is its floor, the
weight is the remainder over the denominator, and both source indices clamp to the extent. The value
is `(a * (1 - t_w) + b * t_w) * (1 - t_h) + (c * (1 - t_w) + d * t_w) * t_h`, evaluated in that order
in `Accumulator<T>` and rounded once on the store. A blend with a zero weight returns its first
operand without reading the second, so a scale of 1 on both axes copies the input's bit patterns,
an infinity or a negative zero among them. The reference and the SYCL kernel call the same taps and
the same blend.

`upsample_bilinear_backward` makes one pass per input pixel. It visits the output rows from
`(h - 1) * scale_h` to `(h + 2) * scale_h - 1`, clamped to the output, and the columns likewise, in
ascending `(h_o, w_o)` order, and adds each gradient times the product of the two axis weights the
forward gave this pixel. An axis weight is the sum of both taps when clamping makes them the same
pixel, and an output that gives the pixel weight zero on either axis is skipped, so a NaN gradient
elsewhere does not reach it. The reference sums in `ReferenceSum` with the weights in double; the
SYCL kernel sums in `Accumulator<T>`. The SYCL kernels run one work-item per output element and per
input element, each gathering its own window in ascending order; nothing scatters, no atomic is
used and `sycl/upsample_bilinear.hpp` contains no `sycl::atomic_ref`.
