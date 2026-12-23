# Foundation launch bricks

A page of [GPU validation](README.md). It holds phases 10 to 13 for the shared launch, device
profile, and coordinate-indexing bricks under `modules/foundation/launch`.

## Motivation

Three bottlenecks recur across multiple kernel families and belong in `modules/foundation/launch`
so every consumer fixes them once:

1. `reduce_1d.hpp:1306` calls `staged_fold_of(queue.get_device())` on every launch, running three
   SYCL `get_info` runtime queries in the dispatch hot path.
2. Six headers (`coordinate_split.hpp`, `im2col_index.hpp`, `pixel_index.hpp`, `window_index.hpp`,
   `convolve_index.hpp`, and `gemm_depth_sliced.hpp`) divide by runtime strides inside GPU kernels,
   where 64-bit integer division compiles to roughly 35 to 50 emulated instructions (`im2col_coord`
   runs five per element; `fold_depth_slices_stored` runs four).
3. `strided_map.hpp` issues scalar loads and stores even when the innermost axis has stride 1 or
   stride 0 and pointers are 16-byte aligned, capping `channel_affine` at 418 GB/s,
   `broadcast_spatial` at 233 GB/s, and `take_rows` at 338 GB/s on RTX 3080 Ti (815.66 GB/s peak).

## Cached device fold capability (phase 10)

Add `bool supports_device_scope_fold` to `SushiBLAS::Device::Profile`
(`modules/foundation/launch/include/SushiBLAS/launch/device_policy.hpp`) and populate it once inside
`profile_of(const sycl::device&)` alongside `local_mem_bytes`, `sub_group_size`, and
`compute_units`. `reduce_1d.hpp` reads `profile.supports_device_scope_fold` and drops its per-launch
`staged_fold_of` query.

The CUDA adapter answers the fence query with the minimum SYCL 2020 mandates (work-item,
sub-group and work-group scope), while it lists device and system scope for atomics; the NVPTX
libspirv of DPC++ lowers a fence to `membar.cta`, `membar.gl` or `membar.sys` by scope, so a
device-scope fence is a GPU-wide one. The RTX 3080 Ti therefore read as lacking the fold, and the
one-launch fold, the block sweep and the stream-K plan never ran on it. On the CUDA backend
`takes_device_scope_fences` lets device-scope atomics stand for device-scope fences. The group
ticket and stream-K tests, which order groups through device-scope atomics and acquire and release
fences, pass on that card.

## A launch wrapper is force-inlined

A brick that wraps a kernel to give it a launch property marks its call operator
`SUSHIBLAS_ALWAYS_INLINE`. `RootSynchronised` (`ticketed_launch.hpp`) is the one wrapper. The
inline cost limit applies to the wrapper as to any function, so a kernel whose K loop is unrolled
16 times stays behind a call, and the entry point passes its captures through 344 bytes of stack
an item (`sm_86`). A smaller kernel is inlined with or without the mark, which hides the cost from
a test that times one kernel.

## SYCL-free `FastDivisor` brick (phase 11)

Add header-only value types `SushiBLAS::Launch::FastDivisor32` and `FastDivisor64` under
`modules/foundation/launch/include/SushiBLAS/launch/fast_divisor.hpp`, with zero `<sycl/sycl.hpp>`
includes so both the SYCL tier and the SYCL-free host tier (`PUBLIC_SEAM` phase 8) share them.

Host construction precomputes the Granlund-Montgomery `(multiplier, shift)` pair once during task
setup and rejects divisor `0`. The device-callable `divmod(n)` method computes quotient `q` from one
`mul_hi` plus shift and remainder `r = n - q * d` in four integer instructions. `CoordinateSplit<Rank>`
stores `FastDivisor32` when total elements fit `uint32_t` and selects `FastDivisor64` above
`2^32 - 1`. Every kernel built on `CoordinateSplit` inherits fast index decoding with no duplicated
division logic.

## Wide inner-axis path in `strided_map` (phase 12)

Add a compile-time `InnerStrideKind` policy (`Contiguous`, `Broadcast`, `General`) and one shared
`WideInnerLoop` helper beside `strided_map.hpp`.

When `Device::vector_width<T>(profile) > 1`, the output inner axis has `stride == 1`, every input
inner axis has `stride == 1` or `stride == 0`, and base pointers plus inner row byte-strides are
`W * sizeof(T)` aligned, `strided_map` dispatches `sycl::vec<T, W>` loads and stores over the inner
axis with a scalar tail for `inner_len % W`. On CPUs (`vector_width == 1`), the existing scalar path
runs unchanged.

## Hardware device `mul_hi_u64` and 32-bit `WideInnerLoop` decode (phase 13)

Guarding `unsigned __int128` out of `__SYCL_DEVICE_ONLY__` in `fast_divisor.hpp` forced
`FastDivisor64::mul_hi_u64` onto a software 4-way 32-bit schoolbook multiply on GPUs (~25 to 30
SASS instructions per `divmod`). That left `im2col` FP32 and FP64 at identical 1.72 ms wall times
and capped `WideInnerLoop` (`broadcast` 584 GB/s, `affine` 597 GB/s).

Phase 13 restores hardware 64-bit upper multiplication on device builds (`unsigned __int128`
multiply on `__SYCL_DEVICE_ONLY__`, keeping the portable host `udiv_hi64` loop free of `__udivti3`)
and switches `WideInnerLoop` in `strided_map.hpp` to `FastDivisor32` whenever `total_steps` fits
`uint32_t`.
