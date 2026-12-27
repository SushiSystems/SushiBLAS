# Tests of spatial_kernels

The tests of the `spatial_kernels` module, built into `sushiblas_spatial_kernels_test_objects` and linked
into `sushiblas_kernels_tests` by `sushiblas_add_test_program()` in `cmake/SushiBLASTests.cmake`. The source comments state
what a test checks; a section below holds why a test is written the way it is.
[`tests/README.md`](../../README.md) holds the reasoning the tests share, and
`modules/engine/engine_fixture/README.md` describes the fixture.

| File | Tests |
| --- | --- |
| `reference/test_broadcast.cpp` | Tests the reference channel affine, spatial broadcast and layout conversion |
| `reference/test_channels.cpp` | Tests that the reference channel copy moves a range of channels between offsets |
| `reference/test_col2im.cpp` | Tests that the reference col2im is the exact adjoint of im2col on small integers and counts the overlaps |
| `reference/test_im2col.cpp` | Tests the reference im2col on a one-tap window and on a padded two-by-two window |
| `reference/test_pool_avg.cpp` | Tests the reference average pool against hand values and its backward as its adjoint |
| `reference/test_pool_max.cpp` | Tests the reference max pool values, the index it records and the backward that uses it |
| `reference/test_upsample.cpp` | Tests the reference nearest upsample against hand values and its backward as its adjoint |
| `reference/test_upsample_bilinear.cpp` | Tests the reference bilinear upsample against hand values and its backward as its adjoint |
| `reference/test_window_dot.cpp` | Tests the reference window product against hand values and its backward as its adjoint |
| `reference/test_window_dot_weights.cpp` | Tests that the reference weight gradient pairs with the window product as a bilinear form |
| `sycl/test_broadcast.cpp` | Tests the SYCL affine, broadcast and layout conversion against the reference, a conversion of 65,536 images on the host device and on the card, and that a conversion of no image waits for its dependencies |
| `sycl/test_channels.cpp` | Tests the SYCL channel copy against the reference channel copy on the host device |
| `sycl/test_col2im.cpp` | Tests the SYCL col2im against the reference col2im on the host device |
| `sycl/test_im2col.cpp` | Tests the SYCL im2col against the reference im2col on the host device |
| `sycl/test_pool_avg.cpp` | Tests the SYCL average pool and its backward against the reference ones |
| `sycl/test_pool_max.cpp` | Tests the SYCL max pool and its backward against the reference ones |
| `sycl/test_upsample.cpp` | Tests the SYCL nearest upsample and its backward against the reference ones |
| `sycl/test_upsample_bilinear.cpp` | Tests the SYCL bilinear upsample and its backward against the reference ones |
| `sycl/test_window_combine.cpp` | Tests what each window combine does with the cells a walk visits, on hand-worked cells |
| `sycl/test_window_dot.cpp` | Tests the SYCL window product and its backward against the reference ones |
| `sycl/test_window_kernel.cpp` | Tests that `window_kernel` folds each home cell's window through its combine on the host device, and that a `pool_max` or `window_dot` part over batch entries [1, 3) writes only those entries, equal to the reference there |
| `sycl/test_window_dot_weights.cpp` | Tests the SYCL weight gradient in both launch shapes against the reference |
| `test_bilinear_taps.cpp` | Tests the bilinear taps, the blend and the output ranges against hand values, `tap_fast` against the reference tap, and the tight bounds against every output with a non-zero weight |
| `test_im2col_index.cpp` | Tests the im2col element split against the loops that fill the matrix, and `Im2colSplit` against `im2col_coord` |
| `test_pixel_index.cpp` | Tests the NHWC flat-index split, the flat index and the stride offsets |
| `test_pool_max_index.cpp` | Tests when a tap replaces the running max-pool maximum, NaN included |
| `test_transpose_index.cpp` | Tests the tile geometry, the transpose plan and a host run of the tiled copy in both directions |
| `test_upsample_index.cpp` | Tests the upsample source and block coordinates |
| `test_window_index.cpp` | Tests the gather and scatter coordinates against a search, and the window and patch splits against nested loops |
| `test_window_split.cpp` | Tests the axis, maps and cost `window_split_of` states for a hand-worked three-entry operation, and `image_entry_elements` |
| `test_window_walk.cpp` | Tests the cells each window walk launches and the taps it visits, in order, against hand values |
| `compile_spatial.cpp` | Compile check, never run: `spatial.hpp` stands alone |

## Helpers

The headers below are shared by tests of this module only, so they sit in this folder.

| Header | What it does |
| --- | --- |
| `nhwc_span.hpp` | Gives the window span of a dense NHWC input and output, and the geometry the device tests share. |
