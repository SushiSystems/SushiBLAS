# GEMM, depth-slicing, Tensor Cores, and TRSM

A page of [public seam](README.md). It holds phases 10 to 13, 20, 21, 24 to 26, and 29 to 33 for the Level 3
product and triangular solve bricks under `modules/kernels/blas_seam_kernels` and `modules/kernels/blas_kernels`, extending
[kernel shapes](KERNEL_SHAPES.md) with RTX 3080 Ti measurements.

## Measured bottlenecks on RTX 3080 Ti

Ceilings on RTX 3080 Ti (80 SMs, CUDA 13.5, Release): 25.79 TFLOP/s FP32, 447.55 GFLOP/s FP64,
33.49 TFLOP/s non-TC FP16 (~136 TFLOP/s datasheet FP16 Tensor Core peak), 815.66 GB/s bandwidth.

| Operation | Measured GPU time or rate | Verified root cause in source |
| --- | --- | --- |
| `gemm` yolov4 `dW 27x32x739328` FP32 | 12.23 ms (104.5 GFLOP/s) | `K_MAX_DEPTH_SLICES = 8` (`gemm_depth_slice_plan.hpp:57`) leaves 72 of 80 SMs idle; 15-shape sum regressed from 7.30 ms (`KERNEL_SHAPES.md:21`) to 24.44 ms |
| `gemm` yolov4 `32x64x184832` / `64x64x184832` FP32 | 3.05 ms / 1.44 ms | Same `K_MAX_DEPTH_SLICES = 8` cap |
| `gemm` deep `HALF` `K=184832` | 22.31 ms (305 GFLOP/s) | `gemm_depth_slice_plan.hpp:177` refuses `HALF` because partials are `T*` when `HALF` needs `Accumulator<T>*` (FP32 twin takes 1.56 ms) |
| `syrk` / `symm` / `syr2k` 4096 FP32 RowMajor vs ColMajor | 8.04 vs 15.11 / 7.25 vs 14.42 / 8.09 vs 15.15 TFLOP/s | `gemm_tile_catalog.hpp:124` sets `Large` `K_TILE_K = 8`; contiguous-K operands read 32 B per 128 B cache line and force scalar stores in `TileWriter::run` |
| `gemm` `HALF` 2048 (`joint_matrix`) | 18.8 to 21.3 TFLOP/s | `gemm_joint_matrix.hpp` uses a 64x64 tile (2x2 sub-groups) and calls `joint_matrix_load` directly from global memory inside the K loop |
| `trsm` `r=n` 4096 FP32 ColMajor / RowMajor | 27.36 ms / 44.87 ms | `substitution_lane_solve.hpp` allocates an unpadded `rows * width` local panel, plus `K_TILE_K = 8` trailing GEMMs |

Nsight Compute (`ncu`) bank-conflict and register-spill counters were not collected in this pass;
running `ncu` on `gemm_local_tiled` before implementation settles them (`GPU_VALIDATION` phase 3).

## Scratch-budgeted depth-slice policy and `HALF` partials (phase 10)

Replace `K_MAX_DEPTH_SLICES = 8` in `gemm_depth_slice_plan.hpp` with a pure host planning function
`choose_depth_slices(tile_count, k_extent, profile, scratch_budget_bytes, sizeof_accumulator)`:

- Target work-groups `target_groups = profile.compute_units * K_TARGET_GROUPS_PER_CU` (default `4`
  for `Large` tiles, `320` on RTX 3080 Ti).
- Occupancy slice count `s_occ = ceil_div(target_groups, tile_count)`.
- Work-per-slice floor `s_work = k_extent / K_MIN_DEPTH_PER_SLICE` (`256` for FP32/FP64, `512` for
  FP16 Tensor Cores).
- Scratch ceiling `s_mem = scratch_budget_bytes / (m * n * sizeof_accumulator)`, capped at `512` to
  bound fold work.
- Chosen `slices = clamp(min(s_occ, s_work, s_mem), 1, 512)`. On `yolov4 dW 27x32x739328`
  (`tile_count = 1`), `slices` rises to `320` (~1.1 MB scratch), filling all 80 SMs.

Change depth-slice partial buffers in `gemm_depth_sliced.hpp` and `gemm_scratch.hpp` from `T*` to
`Accumulator<T>*` (`float*` for `HALF`, `T*` for FP32, FP64, and Complex). Each slice accumulates
and writes `Accumulator<T>` without early narrowing; the fold sums slices in ascending slice order
in `Accumulator<T>`, applies `alpha`, `beta`, and the epilogue once, and narrows to `T` once. The
owner approved enabling depth-slicing for `HALF` with `float` partials on 2026-12-14.

Vectorize `fold_depth_slices_stored` over contiguous output elements using `FastDivisor32`
(`GPU_VALIDATION` phase 11) and `sycl::vec<Acc, W>`. When `m * n` is small and `slices >= 32`, fold
slices in parallel across work-group threads while keeping ascending slice order.

## `K_TILE_K = 16`, register double-buffering, and complete tile table (phase 11)

Raise `Large` `K_TILE_K` in `gemm_tile_catalog.hpp` from `8` to `16` for FP32 (`128 * (16 + 1) * 4
+ 16 * 128 * 4 = 16.9 KiB` per block; fits 5 blocks per SM on SM 86 and 3 blocks per CU on AMD
64 KiB LDS). With `K_TILE_K = 16`, a 256-thread block loads `2048` floats via two coalesced 128-bit
`sycl::vec<float, 4>` loads per thread for both RowMajor and ColMajor operands, transposing into
padded local memory only when K is contiguous.

Double-buffer the inner K register fragments (`reg_a[2][8]`, `reg_b[2][8]`) inside
`gemm_tile_pipeline.hpp` so local-memory loads for `kk + 1` overlap with the 64 FMAs of `kk` at
zero extra local memory. Populate `K_GEMM_TILE_TABLE` (`gemm_tile_table.hpp`) with dedicated rows
for `Float64` (`64x64`, `K_TILE_K = 8`, 16 KiB LDS), `Half` SIMT fallback (`128x128`,
`K_TILE_K = 16`), `ComplexFloat`, and `ComplexDouble`.

## Shared-memory staged `joint_matrix` Tensor Core tile (phase 12)

Redesign `gemm_joint_matrix_tile.hpp` behind the existing `GemmKernelPolicy` seam around a
`128x128x32` block tile (`4x2 = 8` sub-groups, 256 threads on NVIDIA wave32; `64x128x32` or `2x2`
sub-groups on AMD wave64 selected from `profile.sub_group_size`). Each sub-group holds a `2x4` (or
`4x2`) register grid of `16x16` `joint_matrix` `float` accumulators over `half` inputs.

All 256 threads cooperatively load A (`128x32` half = 8 KiB) and B (`32x128` half = 8 KiB) using
128-bit `sycl::vec<uint32_t, 4>` global loads into padded local memory (`stride = K + 8` halfs =
+16 bytes to avoid bank conflicts on `ldmatrix` loads), totaling 18 KiB single-buffered or 36 KiB
double-buffered (fitting SM 86 and AMD 64 KiB LDS). Inside the K loop, `joint_matrix_load` reads
from `sycl::address_space::local_space` across two 16-deep `joint_matrix_mad` steps.

Wire `joint_matrix` into `gemm_depth_sliced.hpp` over phase 10's `float*` partial buffer so skinny
FP16 convolution shapes also use Tensor Cores. Keep `#if defined(SYCL_EXT_ONEAPI_MATRIX)` isolated
inside `gemm_joint_matrix.hpp`; devices without matrix support select `gemm_local_tiled` through
`ProductPlan`.

## Triangular solve panel padding and trailing updates (phase 13)

Pad the local memory `panel` in `substitution_lane_solve.hpp` from `rows * width` to `rows *
(width + 1)` to remove 32-way bank conflicts on column-oriented RowMajor sweeps. Recursive trailing
updates (`substitute_in_blocks.hpp`) inherit phase 11's `K_TILE_K = 16` GEMM directly, closing the
1.6x RowMajor penalty. Combining this with `PUBLIC_SEAM` phase 5 (`substitute_passes.hpp`) and
`LAYERED_EXECUTION` phase 26 (`orders_after_dependencies`) removes host-poll gaps between recursive
TRSM levels.

## Native-layout double-buffered `joint_matrix` CTA (phase 20, Tier 1)

Phase 12 regressed `gemm HALF 2048` from 18.8–21.3 TFLOP/s to 10.89 (ColMajor) and 14.03 (RowMajor)
TFLOP/s on RTX 3080 Ti for four reasons:

1. `a_row_major`/`b_row_major` runtime checks sent ColMajor operands to scalar 16-bit strided
   loads (16x transaction amplification).
2. Single-buffered local memory forced two barriers per K-tile with zero global/MMA overlap.
3. A `128x128` 256-thread block with `acc[2][4]`, `fa[2]`, and `fb[4]` exceeded 128 regs/thread
   (1 block/SM) and launched only 256 blocks on 80 SMs (3.2 waves = 20% wave-tail idle).
4. `K_STAGE_A_LD = 40` halfs introduced 2-way `STS.128` shared-memory bank conflicts.

Phase 20 redesigns `gemm_joint_matrix.hpp` and `gemm_joint_matrix_tile.hpp`:

- Compile-time `<LayoutA, LayoutB>` specialization staging ColMajor operands natively as
  `Matrix::layout::col_major` in padded local memory via 128-bit coalesced loads along `M` (A) and
  `K` (B), removing scalar fallbacks and transposes for all four NN/NT/TN/TT combinations.
- `128x64x32` CTA (`2x2 = 4` warps = 128 threads, `4x2` fragments/warp = 8 accumulators, streaming
  `fa`/`fb` one fragment at a time to save ~24 regs/thread), yielding 512 blocks at 2048 (6.4 waves)
  and 2 resident blocks/SM.
- 2-stage double-buffered local memory (`2 * (~14.5 KiB) = ~29 KiB <= 48 KiB`), overlapping global
  prefetch of `k0 + 32` with Tensor Core `mma` of `k0` behind one barrier per K-tile.
- 8-wide M-strip CTA L2 swizzling on `(group_m, group_n)`.

## Register-budgeted `Large` tile and predicated vector staging (phase 21, Tier 1)

Phase 11 boosted RowMajor `syrk`/`symm`/`syr2k` 4096 by +67% to +74% (8.04 -> 13.97 TFLOP/s) but
regressed ColMajor by -8% to -23% (15.11 -> 13.36, `symm` 14.42 -> 11.06) because `K_TILE_K = 16`
(`+8` live prefetch regs in `share_a`/`share_b`) plus `reg_a[2][8], reg_b[2][8]` (`+16` live regs)
crossed Ampere's 128-register/thread cliff at 256 threads/block (2 blocks/SM -> 1 block/SM).
Meanwhile `yolov4 dW 27x32x739328` reached 3.10 TFLOP/s (53% of its 5.85 TFLOP/s DRAM roof) because
`m = 27 < 32` made `Indexing::block_is_whole` false on every K-tile, disabling 128-bit loads for A.

Phase 21 fixes three items in `blas_seam_kernels`:

- In `gemm_local_tiled.hpp`, double-buffer only `reg_a[2][K_ITEM_ROWS]` while streaming `reg_b` in
  one `K_FRAGMENT`-wide vector per outer-product half (or single `reg_b` bank), cutting 8 live
  registers to pull `Large` FP32 back toward <= 128 regs/thread and 2 blocks/SM residency.
- In `gemm_staging.hpp`, allow predicated 128-bit vector loads in `fetch_block` whenever the
  contiguous axis is wholly inside bounds (`k0 + Cols <= cols` for row-contiguous, `row0 + Rows <=
  rows` for column-contiguous), guarding out-of-bounds lines with zero fills instead of falling back
  to scalar loads across the entire block.
- In `gemm_depth_sliced.hpp`, select `FastDivisor32` in `fold_depth_slices_stored` when
  `batch_size * m * n` fits `uint32_t`.

## Tier 2 planned phases (pending Tier 1 profiling and owner approval)

- **Phase 24 (Tensor Core depth-sliced HALF GEMM):** Route `gemm_depth_sliced` for `HALF` through
  `gemm_joint_matrix_stored` over `float*` partials so `gemm deep HALF K=184832` (6.90 TFLOP/s on
  CUDA cores) moves onto Tensor Cores (~28–35 TFLOP/s target).
- **Phase 25 (Ampere `cp.async` + 4x8 warp tiling + CTA swizzle in `gemm_local_tiled`):** Stage
  global->SMEM via multi-stage async copy (`-16` prefetch regs, 1 barrier/K), change `16x16` warp
  layout to `4x8` (removing `LDS.128` bank conflicts), and swizzle CTAs for L2 reuse (~22–26 TFLOP/s
  FP32 SGEMM target).
- **Phase 26 (Recursive divide-and-conquer blocked TRSM):** Split TRSM recursively down to `B = 128`
  with explicit parallel diagonal-block inversion so `trsm r=n 4096` (21.9 ms, 3.14 TFLOP/s) spends
  its FLOPs in large trailing GEMMs (~6–8 ms target).

## SASS and cuBLAS 12.6 profiling findings (phases 29 to 31)

Disassembling `gemm.cpp.obj` and `trsm.cpp.obj` with `nvdisasm` on SM 8.6 and timing against
cuBLAS 12.6 (`CUBLAS_DEFAULT_MATH`, FP16 `CUBLAS_COMPUTE_32F`) on the same RTX 3080 Ti (68 TFLOP/s
consumer GA102 FP16+FP32 Tensor Core peak) isolated four remaining bottlenecks:

| Routine | SushiBLAS | cuBLAS 12.6 | Verified SASS / runtime cause |
| --- | --- | --- | --- |
| `gemm` HALF 4096 (RM / CM) | 39.79 / 33.61 TFLOP/s | 59.87 / 49.51 TFLOP/s | Intel LLVM lowers `joint_matrix_load` to a device call (`CALL.REL.NOINC __spirv_GenericCastToPtrExplicit_ToLocalPvi`) and four generic 32-bit `LD.E` loads per fragment instead of `LDSM`, at 153 regs and 4 warps/SM |
| `gemm` HALF 2048 (RM / CM) | 32.69 / 31.53 TFLOP/s | 57.09 / 57.27 TFLOP/s | Same `joint_matrix_load` lowering, 2-stage `wait_group 0` stall, and 4 warps/SM |
| `symm` FP32 4096 CM | 14.76 TFLOP/s | 11.44 TFLOP/s | `FastFloatTiledKernel` runs scalar `SymmetricAccess::at` on every tile even though 96.9% of `128x16` tiles at `N = 4096` do not touch the diagonal (`PUBLIC_SEAM` phase 21) |
| `gemm` FP32 4096 RM / CM | 20.40 / 20.14 TFLOP/s | 20.76 / 24.42 TFLOP/s | `FastFloatTiledKernel` issues four `LDS.128` loads right before dependent FFMAs with no register double-buffering, recomputes 64-bit `IMAD.WIDE` addresses per K-tile, and `choose_gemm_tile` selects `128x128` `Large` even when tiles `< compute_units` |
| `trsm r=n` FP32 4096 CM | 16.29 ms (4.22 TFLOP/s) | 6.39 ms (10.75 TFLOP/s) | `SubstitutionLaneSolve` reads `B` and writes `X` at stride `4096` (32-way uncoalesced) on every step with a scalar inner loop, and the 16 leaf `128x4096x128` `ProductUpdate` GEMMs run `Large` with only 32 CTAs on 80 SMs |

### Off-diagonal vectorized `SymmetricAccess` (completes phase 21)

In `gemm_local_tiled.hpp`, `FastFloatTiledKernel::load_a` and `load_b` test once per K-tile whether
the `K_BM x K_TK` (or `K_TK x K_BN`) tile lies strictly in the stored triangle or strictly in the
mirrored triangle. Strictly off-diagonal aligned tiles read 128-bit `Vec4` vectors along the
contiguous stored axis (directly into SMEM or transposed through `pref_a`/`pref_b`), leaving scalar
`at()` only for diagonal-straddling tiles.

### Native Ampere `ldmatrix` + `mma.sync.m16n8k16` Tensor Core path (phase 29)

Under `K_HAS_CP_ASYNC` (SM 8.0+), replace the `joint_matrix` inner loop in `gemm_joint_matrix.hpp`
with native Ampere PTX `ldmatrix.sync.aligned.m8n8.x4[.trans].shared.b16` and
`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`, keeping the portable SYCL `joint_matrix` path
for non-Ampere devices. Use a `128x128x32` CTA (`2x4` or `4x2` = 8 warps, 256 threads, `64x32` or
`32x64` per warp, 64 float accumulators/thread), XOR-swizzled shared memory (zero padding, zero
bank conflicts), a multi-stage `cp.async` pipeline (`wait_group`), register-fragment
double-buffering across the two 16-deep K halves, and a direct register-to-`Store` epilogue that
needs no shared-memory staging buffer or warp barriers.

### `FastFloatTiledKernel` address hoisting, register double-buffering, and tile-fill guard (phase 30)

In `gemm_local_tiled.hpp`, eliminate redundant stride-1 multiplies in the K-loop and double-buffer
the SMEM-to-reg fragments (`kk` vs `kk + 1`) on `Dense` and `Large TN` where `ptxas` holds `<= 128`
registers per thread and zero spills. In `product_update.hpp`, route under-filled FP32 leaf
`ProductUpdate` GEMMs (`k <= 256` and `Large` tile count `< compute_units`) to `Dense` (`64x64`),
leaving `choose_gemm_tile` unchanged for existing unit-test expectations.

### Coalesced SMEM-tiled `SubstitutionLaneSolve` (phase 31)

In `substitution_lane_solve.hpp` and `lane_solve.hpp`, when `cache_x` is enabled and `B` is stored
with contiguous steps (`rhs.step_stride == 1`, ColMajor Left or RowMajor Right), cooperatively load
the `width x lanes` tile of `B` into padded `local_x` (`pitch_x = lanes + 1`) in coalesced
32-thread chunks before the substitution loop, run the block solve in `local_x` with a strict-order
4-way unrolled inner accumulation, and write `local_x` back to `X` coalesced at the end. Adapt
`lanes` to `32` when vectors fill the device or a 64-lane cache exceeds local memory (enabling
`cache_x` for `FLOAT64` as well).

### Measured results after phases 21 and 29 to 31 (RTX 3080 Ti, 2026-12-14)

All 5,662 affected GPU tests (`sushiblas_kernels_tests` and `sushiblas_blas_tests`) pass in Release.
Full side-by-side numbers against cuBLAS 12.6 live in [the benchmarks reference](../../reference/BENCHMARKS.md):

- **Phase 29 (`built`):** `gemm HALF 4096` reached 73.62 TFLOP/s (ColMajor, 1.867 ms) and 71.70
  TFLOP/s (RowMajor, 1.917 ms), beating cuBLAS 12.6 (60.66 and 60.55 TFLOP/s) by 18 to 21%.
  `HALF 2048` reached 51.87 TFLOP/s (ColMajor) and 53.44 TFLOP/s cool (RowMajor). `gemm deep HALF
  K=184832` rose to 25.22 TFLOP/s (RowMajor, short of the 28 TFLOP/s gate).
- **Phase 21 (`building`):** `syrk` (21.91 TFLOP/s) and `syr2k` (22.88 TFLOP/s) beat cuBLAS 12.6
  (19.98 and 19.96 TFLOP/s) on ColMajor 4096; `symm` rose to 17.24 TFLOP/s (RowMajor) and 12.26
  TFLOP/s (ColMajor, beating cuBLAS 11.43 TFLOP/s, still short of the 15 TFLOP/s gate). `yolov4 dW
  27x32x739328` reached 0.380 ms (passing `< 0.412 ms`).
- **Phase 30 (`built`):** `FP32 4096` held 20.35 TFLOP/s (RowMajor) and 20.12 TFLOP/s (ColMajor);
  `yolov4` 15-shape sum held 5.791 ms (short of the 21.5 TFLOP/s and 5.3 ms gates).
- **Phase 31 (`built`):** `trsm r=n 4096` FP32 dropped from 26.22 / 26.13 ms to 16.56 / 17.47 ms
  (1.58x faster, short of the 10.5 ms gate); `trsm r=n 4096` FP64 reached 159.49 ms (95.9% of
  cuBLAS 152.92 ms).

## Known gaps and next targets (phases 32, 33 and 35)

Benchmarking against cuBLAS 12.6 on RTX 3080 Ti (2026-12-14) and against AMD rocBLAS 10.1.0 on the
AMD Ryzen 5 7600X integrated Radeon Graphics GPU (gfx1036, 2026-12-15,
[benchmarks](../../reference/BENCHMARKS.md)) identified three Level 3 gaps that require new kernel
shapes or staging orientations rather than further tuning of existing loops:

### Batched diagonal-block inversion and fused panel sweep (phase 32)

At `N = 4096` FP32 on RTX 3080 Ti, `trsm r=n` takes 16.56 to 17.47 ms against cuBLAS's 6.68 ms, and
`trsv` takes 4.99 ms against cuBLAS's 0.27 ms. On AMD Radeon Graphics (gfx1036) at `N = 1024` FP32,
`trsm r=n` takes 34.65 to 37.12 ms against rocBLAS's 4.62 ms (and 108.02 to 110.94 ms vs 39.18 ms
in FP64). Both remain bound by sequential host-submitted panel stages and serial 128-row diagonal
substitutions inside `SubstitutionLaneSolve`:

- For `trsm`, batch-invert all `N / B` diagonal triangular blocks in parallel into scratch (via
  blocked triangular inversion at `B = 128` or `256`), then replace each diagonal panel solve with a
  high-throughput `GEMM` over the inverted block so both diagonal solves and trailing updates run at
  full SIMT throughput.
- For `trsv`, fuse the diagonal block solve and trailing column update into a single device-side
  dependency-tracked launch (using atomic-free block completion flags in scratch), eliminating
  per-block host submission latency across 32 to 64 panels.

### Rectangular FP32 SIMT tiles and `64x64x32` Ampere Tensor Core CTA (phase 33)

FP32 `gemm` at 4096 reaches 20.35 TFLOP/s against cuBLAS's 24.43 TFLOP/s, and the 15-shape YOLOv4
FP32 sum takes 5.79 ms against cuBLAS's 4.32 ms, with most of the gap on rectangular `F` and `dX`
shapes. On Tensor Cores, `HALF 1024` reaches 19.38 TFLOP/s against cuBLAS's 40.10 TFLOP/s and `deep
HALF K=184832` reaches 25.22 TFLOP/s against cuBLAS's 28.88 TFLOP/s because the single `128x128x32`
Ampere CTA produces fewer than `2 * compute_units` tiles on small-M or small-N shapes:

- In `gemm_local_tiled.hpp`, add `128x64` and `64x128` `FastFloatTiledKernel` shapes (`<= 128`
  registers per thread, full register double-buffering) and select them when rectangular dimensions
  under-fill `128x128` or leave wave tails on the device.
- In `gemm_joint_matrix.hpp`, add a `64x64x32` 4-warp Ampere `ldmatrix` + `mma.sync` CTA variant
  (18,432 B 3-stage XOR-swizzled shared memory, 4 blocks per SM) and select it when `128x128` output
  tiles fall below `2 * profile.compute_units` (including skinny depth-sliced `HALF` shapes).

### AMD RDNA2 packed dual-rate FP16 and unit-stride transpose staging (phase 35)

Profiling against rocBLAS 10.1.0 on AMD Radeon Graphics (gfx1036, 1 WGP / 2 CUs, 2200 MHz, 16 KiB
L1, 64 KiB LDS, 33 GB/s unified memory) isolated two non-CUDA GEMM bottlenecks:

| Routine (gfx1036) | SushiBLAS | rocBLAS 10.1.0 | Measured cause |
| --- | --- | --- | --- |
| `gemm` HALF 1024 / 2048 (CM) | 372.1 / 367.9 GFLOP/s | 825.7 / 793.3 GFLOP/s | Non-CUDA `HALF` path promotes each `sycl::half` to scalar `float` FMA instead of packing adjacent K-pairs into RDNA2 dual-rate FP16 dot-product instructions |
| `syrk` / `syr2k` FP32 1024 (CM) | 26.3 / 26.8 GFLOP/s | 275.2 / 82.7 GFLOP/s | RowMajor reaches 294.4 / 325.4 GFLOP/s on the same GPU; ColumnMajor `A * A^T` steps along non-contiguous rows when loading the transposed operand, thrashing the 16 KiB L1 cache |
| `gemm deep` FP32 K=46208 (RM) | 20.5 GFLOP/s | n/a (223.1 GFLOP/s in CM) | RowMajor `A^T * B` loads `A` along the strided `K` axis instead of coalescing across the contiguous `M` axis before transposing through LDS |

Phase 35 closes both gaps in `gemm_local_tiled.hpp` and `gemm_staging.hpp`:

- Under AMDGCN device compilation (RDNA2, RDNA3 and CDNA targets that support packed FP16
  dot-product), stage `HALF` tiles in local memory as packed 2-element half pairs along `K` and
  accumulate into `float` registers via paired FP16 dot-product FMA (keeping scalar promotion on
  targets without packed FP16 dot2).
- Orient the cooperative global-to-LDS tile loader in `gemm_local_tiled.hpp` and `gemm_staging.hpp`
  from each operand's unit-stride axis (`row_stride == 1` vs `col_stride == 1`) so every warp load
  coalesces 128-bit or 32-bit contiguous transactions from memory and performs any required
  transpose through bank-padded LDS, eliminating the 11x drop on ColumnMajor `syrk`/`syr2k` and
  RowMajor `A^T * B` deep GEMM without altering numerical accumulation order.
