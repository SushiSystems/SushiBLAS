# The public seam

**Status:** Open — phases 8, 9, 21, 29, 30, 33-37, 39, 41-51, 53, 55, 58-60 to be verified
**About:** Three properties of the public interface depart from the house C++ style: SYCL types in the interface, exceptions where the style asks for statuses, and kernel headers that are installed.
**Modules:** modules/kernels

## Problem

Three properties of the public interface depart from the house C++ style: SYCL types in the
interface, exceptions where the style asks for statuses, and kernel headers that are installed.
The estate audit of 2026-10-05 asked for each to be recorded with its reason (findings C15 and
C21 of the estate audit report in the version history).

## Solution

The owner decided each case on 2026-10-09:

- SYCL types stay part of the interface, because the dispatch seams inline a caller's functor
  into a SYCL kernel.
- A failure is an exception, except for a file, which is a returned `IOStatus`.
- A kernel is installed only when a dispatch seam inlines a caller's functor into it.
- `Tensor::storage` stays a public field.

The owner ruled on 2026-12-10, for SushiEngine's native lane:

- SushiBLAS builds without SYCL. Its reference and host kernels form a SYCL-free host tier that a
  stock compiler builds, and the operation families keep their SYCL interface. This reverses the
  ruling of 2026-10-20 that SushiBLAS "gains no build without SYCL" (LAYERED_EXECUTION).
- The host tier has an immediate form: a call that runs at once, on the calling thread, over host
  memory, for a caller on no task graph, such as an audio block (`audio`), an asset cook
  (`animation` RBF/PCA/biharmonic solves), an offline optical PSF FFT (`RENDERER` physical camera),
  or an offline EOS/potential table bake (`CONTINUUM`).
- Narrow float isolation: `arithmetic/narrow.hpp` stops exposing `sycl::half` and `sycl::bit_cast`
  in public headers so consumer adapter headers (such as SushiEngine's BLAS seam) compile cleanly
  without pulling `<sycl/sycl.hpp>` into caller translation units.
- SushiBLAS knows no physics. Only general numerical algorithms enter it: the FFT, LU, GMRES,
  conjugate gradient with or without a preconditioner, Cholesky, eigensolvers, convolution and
  folds. A physical solver, model or constraint stays in the caller; where a caller's solver is
  generic (such as `CONTINUUM` IMEX pressure solves, reduced modal bodies, or cell-local linear
  solves), the generic kernel enters SushiBLAS and the assembly of the physical system stays.

The owner ruled on 2026-12-14:

- Depth-sliced GEMM stores `HALF` partials in `float` (`Accumulator<T>*`) so `HALF` joins depth
  slicing with single final rounding (phase 10).
- Implementation waves run in parallel by disjoint module ownership once foundation bricks land.
- `window_dot_weights_backward` may reduce spatial windows in parallel across fixed split-extent
  chunks (phase 22), matching the `reduce_1d` phase 5 ruling: repeated device runs match bit for
  bit and stay within the Higham forward bound of the serial host reference.

The owner handed the open choices of phases 32 to 44 to the work's engineering judgment on
2026-12-15. Decided that day:

- Phase 32 is withdrawn. Inverted diagonal blocks are not backward stable and overflow on the
  tests' exact data; phases 36 and 38 reach its targets in the order of subtraction the solves keep.
- Work-groups of one launch may wait on groups that drew a smaller ticket, where the launch is
  guaranteed to progress ([kernel shapes](KERNEL_SHAPES.md), the ruling).
- `her2` and `her` form their row factors once a row, in the SYCL and the reference kernels
  together (phase 42). It is the order of the reference BLAS.
- GMRES orthogonalises by CGS2 (phase 43): two block reductions a step where MGS run twice takes
  `2j` dependent ones, at the same order of lost orthogonality.
- The normal fill keeps its streams: `sincos` replaces the separate calls only if the fill tests
  show the same bits, and the `sinpi` form is set aside (phase 44). A training run seeded today
  must draw the same values next release.
- An analysis worth keeping is an object the caller holds, as a cuFFT plan or a cuSPARSE SpSV
  descriptor is: the FFT plan (phase 44), the transposed view and the triangular level schedule
  (phase 34). A call made without one builds what it needs in scratch for that call. Nothing is
  cached behind the caller, so no key goes stale when a buffer is reused.
- Phase 40 comes before phase 33, so the smaller Tensor Core tile is measured against a plan that is
  not over-sliced.

## Literature review

| Source | Taken | Set aside, and why |
| --- | --- | --- |
| Volkov & Demmel (SC 2008); CUTLASS 2.x/3.x SIMT and Tensor Core GEMM (NVIDIA, 2020 to 2024) | 2-D register tiling, `K_TILE_K = 16` coalesced 128-bit staging, padded shared-memory strides, register double-buffering, cooperative shared-memory staging for `joint_matrix`, and split-K with FP32 accumulation for FP16 | Inline PTX `cp.async` and TMA pipelines: CUDA-only and breaks SYCL portability to AMD HIP wave64 and OpenCL CPU |
| Stockham / Bailey (1990), *FFTs in External or Hierarchical Memory*; Volkov & Kazian (2008), *Fitting FFT onto G80* | Work-group local-memory radix-2 and radix-4 fused FFT for `N <= 2048/4096` and inner stages of larger `N` | Mixed-radix Bluestein rewrite: out of scope for power-of-two launch overhead |
| Bell & Garland (SC 2009), *Implementing Sparse Matrix-Vector Multiplication on Throughput-Oriented Processors*; Naumov (NVIDIA, 2011), *Parallel Solution of Sparse Triangular Linear Systems* | Sub-group-per-row CSR SpMV, `nrhs`-vectorized CSR SpMM, and Kahn DAG level-set scheduling for `sptrsv` | Format conversion to SELL-C-sigma or HYB inside `spmv`: duplicates caller-owned CSR storage |
| Osama, Merrill, Cecka, Garland & Owens (PPoPP 2023), *Stream-K*; CUTLASS 3 stream-K scheduler | Hybrid stream-K: whole waves data-parallel, the rest shared by K iterations, a fixup that adds partials in ascending segment order (phase 39) | Atomic accumulation of partials into C: its order follows timing, so repeated runs would differ |
| Yan, Long & Zhang (PPoPP 2013), *StreamScan*; Merrill & Garland (NVIDIA 2016), *Single-pass Parallel Prefix Scan with Decoupled Look-back* | Work-groups ordered by a ticket drawn as they start, waiting only on smaller tickets, for the chained solve sweeps and the stream-K fixup (phases 36 and 39) | Relying on launch order of work-groups: no API promises it |
| Giraud, Langou & Rozložník (2005), *The loss of orthogonality in the Gram-Schmidt orthogonalization process* | CGS2 as the GMRES Arnoldi option, two block reductions a step (phase 43, the owner's choice) | Single-pass CGS: loses orthogonality with the condition number |
| AMD RDNA 1/2/3/3.5/4 ISA Guides (2019 to 2025) and hipBLASLt / rocWMMA; Intel Xe-HPG, Xe-HPC and Xe2 Architecture Guides and oneAPI XeTLA (2022 to 2025) | Per-ISA inner-product and staging policy types behind one `MatrixGemmDriver` and `StageCopyPolicy` seam (`v_dot2c_f32_f16` on `gfx1011`+/RDNA 2, Wave32 `v_wmma_f32_16x16x16_f16` 8-VGPR on RDNA 3/3.5 and 4-VGPR on RDNA 4, Wave64 MFMA on CDNA 2/3, SLM-staged `SIMD8` XMX on Arc Alchemist, LSC 2-D block-load `SIMD16` XMX on Xe2/PVC/Xe3, and `m16n8k8` on Turing `sm_75`), leaving generation cache and SMEM differences in `K_GEMM_TILE_TABLE` and `Profile` (phases 45 to 48) | Separate full kernels per GPU model (multiplies `-fsycl-targets` compile cost for zero ISA difference across RTX 30/40/50 or RDNA 3/3.5), and Turing/RDNA 1 FP16-accumulated `HFMA2` / `v_pk_fma_f16` (violates `Accumulator<sycl::half> = float` Higham bounds) |

## Design

### SYCL types are part of the interface

| Where | SYCL type |
| --- | --- |
| `Tensor::device()` | `sycl::device` |
| The task bodies a `TaskRecorder` records | `sycl::queue&` and `std::vector<sycl::event>` in, `sycl::event` out |
| The `SushiBLAS::Dispatch` seams | The caller's functor is inlined into a SYCL kernel |

A record call on a view returns a `TaskHandle`, not a `sycl::event`.

The reason is the dispatch seams. A caller that fuses its own arithmetic into a kernel hands the
library a functor, and that functor has to be compiled as device code in the caller's
translation unit. A seam that hid SYCL could not take it.

What it costs a consumer is in [the integration guide](../../guides/INTEGRATION.md), section 1:
every translation unit that includes a SushiBLAS header needs the SYCL toolchain's compiler and
headers, and a unit that hands a functor to a seam compiles with the options of
`SushiBLAS::device_code`.

### A failure is an exception, except for a file

A record call throws before a task reaches the graph. The four types and what throws each are
in [the architecture, section 11](../../architecture/EXCEPTIONS.md).

The house style asks for a `[[nodiscard]]` status where an operation fails for a reason outside
the program, and for no exception across a module's public surface:

| Failure | Mechanism | Reason |
| --- | --- | --- |
| A wrong operand, flag or scalar | `std::invalid_argument` | A programmer error the style would assert on. A record call cannot abort the caller's process over an operand it was handed, and the exception names the operation and the operand |
| A file that is missing, damaged or of another shape | `IOStatus`, returned | A failure outside the program, which a caller handles on every call |
| Tensor creation: a rule of the shape, or a failed allocation | `std::runtime_error` | Every record call already throws, so a status here would give one caller two mechanisms, and each of the tree's 1 120 creation calls would unwrap a result to catch the one outside failure, an exhausted device |

### Some kernels are installed and the rest are private

| Folder | Installed | Holds |
| --- | --- | --- |
| `modules/kernels/blas_seam_kernels/include/SushiBLAS/blas_seam_kernels/` | yes | The GEMM kernels, reference and SYCL, their epilogues, the packed product, and the access bricks of the BLAS operands |
| `modules/kernels/` | no | Every other kernel |

`Dispatch::execute_gemm` takes an epilogue, a functor applied to each element of the product
inside the kernel. The GEMM kernel is therefore a template the consumer's compiler has to see,
and so is every header it includes. A kernel that takes no caller functor is compiled into the
library and stays private.

The rule for a new kernel follows: it goes under `modules/kernels/` unless a dispatch seam inlines a
caller's functor into it.

`tools/layering/check_tier_contents.py` holds the include direction: a kernel includes neither
`Engine`, `engine/` nor the tensor header.

### Members that stay public

`Tensor::storage`, a `SushiRuntime::sushi_ptr<Storage>`, stays a public field: `Tensor` is a
value type that carries plain data, and the kernels and SushiAI read the field directly.

### Kernel shapes

Which launch shapes the level 2 and level 3 bricks gain is on its own page:
[kernel shapes](KERNEL_SHAPES.md). Level 3 throughput upgrades for depth-slicing, `K_TILE_K = 16`,
shared-memory `joint_matrix`, and `trsm` panels (phases 10 to 13) live on
[GEMM, depth-slicing, Tensor Cores, and TRSM](GEMM_AND_TC.md). Level 2 and domain kernel upgrades
across `blas_kernels`, `spatial_kernels`, `blend_kernels`, `random_kernels`, `signal_kernels`,
`index_kernels`, and `sparse_kernels` (phases 14 to 19) live on
[level 2 and domain kernel throughput](DOMAIN_KERNELS.md).

The gaps the benchmarks of 2026-12-15 leave each have a page:

| Page | Phases | Holds |
| --- | --- | --- |
| [Solve sweeps](SOLVE_SWEEPS.md) | 36 to 38, 49 to 51, 53, 54 | One-launch chained solves, the band sweep, the diagonal block solve for many vectors, the transposed sparse solve |
| [GEMM decomposition](GEMM_DECOMPOSITION.md) | 39 to 41, 55 to 57 | Stream-K, Tensor Core tiles at every shape, the fast tiles at ragged extents, the weighed depth split, the convolution over an image, the rated tiles |
| [Level 2 arithmetic](LEVEL2_ARITHMETIC.md) | 42 and 52 | Row-fixed rank-2 factors, complex products in FMA, whole-wave `gemv` blocks, `sbmv` in one kernel |
| [Dense solvers, transforms and fills](SOLVERS_AND_SIGNAL.md) | 43 and 44 | Blocked LU, GMRES on the whole group, the two-pass FFT, `conv1d` and the normal fill |
| [Multi-vendor kernel policies](KERNEL_POLICIES.md) | 45 and 58 | The matrix-unit driver and its policy contract, one stage per operand, sub-group layouts, the host choice of a policy and the order of the work |
| [NVIDIA and AMD kernels](NVIDIA_AMD_KERNELS.md) | 33, 35, 46 and 47 | The AMD register bound, packed `HALF`, rectangular `FLOAT32` tiles, `mma.sync` for `sm_75` and `sm_80` and newer, WMMA and MFMA |
| [Intel Xe kernels](INTEL_XE_KERNELS.md) | 48 | The pinned `SIMD16` tile, XMX through local memory and through 2-D block loads, and the sub-group widths under test |

## Phases

| Id | Phase | State |
| --- | --- | --- |
| 1 | Record the three properties and their reasons | verified |
| 2 | Rows in tiles (KERNEL_SHAPES.md). Done when: one selector chooses the row shape and tpmv, gemv and trmv with rows not contiguous run on TiledRows. | verified |
| 3 | A mirrored product that reads the triangle once. Done when: symv and spmv read each stored element once and match the reference. | verified |
| 4 | Block solve for many vectors and staged panels. Done when: the exact tests of trsm pass unchanged for both layouts and 32 or more vectors. | verified |
| 5 | A solve and its update in one launch. Done when: trsv of 32 blocks submits 32 kernels and the exact tests pass unchanged. | verified |
| 6 | A recursive solve over the product executor. Done when: trsm matches the reference on exact data and within tolerance on random data. | verified |
| 7 | A product split in depth by tile. Done when: a product with fewer tiles than units takes the split and matches the reference. | verified |
| 8 | The SYCL-free host tier and its immediate host form: `arithmetic/narrow.hpp` stops including `<sycl/sycl.hpp>` (its `sycl::half` and `sycl::bit_cast` move behind a SYCL-free narrow-float type so consumer adapter headers never leak SYCL), and the reference and host kernels of the folds, scan, counting sort, segmented reduce, convolution, blend, FFT, LU and GMRES form a target a stock compiler builds, each callable at once on the calling thread over host memory (serving SushiEngine's `audio`, `animation` cooks, `RENDERER` offline PSF FFT, and `CONTINUUM` bakers; a host kernel is added where only a SYCL kernel exists). Acceptance: with a stock compiler and no SYCL toolchain, the host-tier target and its reference tests, which call every kernel through the immediate host form, build and pass. | planned |
| 9 | General solvers SushiEngine's `CONTINUUM` and domain modules hand over, with no physics in them: Jacobi-preconditioned CG over a sparse symmetric matrix (IMEX pressure solves), dense Cholesky, the lowest-mode symmetric eigensolver (reduced modal bodies), and device-callable small routines (pivoted LU solve, Thomas tridiagonal sweep) in both the host tier and the SYCL tier, matching 256-tile fixed fold order across lanes. Acceptance: each kernel's reference test passes on the host tier and agrees bit for bit with its SYCL form where the fold order is fixed. | planned |
| 10 | Scratch-budgeted depth-slice policy, FP32 Accumulator<T>* partials enabling HALF (ruled by the owner on 2026-12-14), and FastDivisor32 vectorized fold (GEMM_AND_TC.md). Done when: yolov4 15-shape FP32 sum drops below 24.44 ms (targeting <= 7.30 ms) and HALF deep GEMM drops below 22.31 ms within reference tolerance. | verified |
| 11 | Large tile K_TILE_K = 16, register double-buffering reg_a[2]/reg_b[2], and complete K_GEMM_TILE_TABLE for FP64, Half, and Complex (GEMM_AND_TC.md). Done when: RowMajor syrk, symm, and syr2k at 4096 close the gap to ColMajor (~15 TFLOP/s) and all dtype/layout GEMM tests pass. | verified |
| 12 | Cooperative padded shared-memory staging and 128x128x32 block in gemm_joint_matrix, plus depth-sliced TC path (GEMM_AND_TC.md). Done when: HALF 2048 GEMM exceeds 21.3 TFLOP/s and matches FP32-accumulated reference on aligned and unaligned shapes. | verified |
| 13 | Local panel padding (width + 1) in substitution_lane_solve and trsm verification with K_TILE_K = 16 trailing updates (GEMM_AND_TC.md). Done when: exact integer and random trsm tests pass for both layouts and 4096 RowMajor/ColMajor beat 44.87 and 27.36 ms. | verified |
| 14 | Padded K_EDGE + 1 local tiles, 128-thread multi-warp blocks, and band-clamped sbmv grid in mirrored_tiles (DOMAIN_KERNELS.md). Done when: symv, spmv, and sbmv match reference within tolerance and beat 444 GB/s and 0.184 ms. | verified |
| 15 | Host-precomputed BilinearScale and hoisted taps in upsample_bilinear_backward, plus FastDivisor32 in im2col_index (DOMAIN_KERNELS.md). Done when: upsample_bilinear_backward beats 86 and 19.9 GB/s and matches host reference within tolerance. | verified |
| 16 | Specialized TransformShape<3,4> and TransformShape<4,4> with 128-bit loads in blend_transforms (DOMAIN_KERNELS.md). Done when: blend 4x4 closes the gap from 238 GB/s toward 516 GB/s and matches serial reference. | verified |
| 17 | Coalesced 128-bit interior stores in Philox fill (DOMAIN_KERNELS.md). Done when: output matches existing Philox bytes bit for bit on aligned, unaligned, and tail lengths and uniform beats 411 GB/s. | verified |
| 18 | Work-group local-memory radix-2 and radix-4 fused FFT in signal_kernels (DOMAIN_KERNELS.md). Done when: fft 256 drops below 224.3 us and matches reference FFT within tolerance across power-of-two sizes. | verified |
| 19 | Row-blocked deterministic add_rows, sub-group CSR spmv, nrhs-vectorized spmm, scratch-budgeted row_blocks, and Kahn level-set sptrsv (DOMAIN_KERNELS.md). Done when: add_rows beats 7.26 GB/s, benchmark_sparse completes without stalling in sptrsv, and every routine matches reference within tolerance. | verified |
| 20 | Native-layout double-buffered 128x64x32 joint_matrix CTA with L2 swizzle (GEMM_AND_TC.md). Done when: HALF 2048 GEMM beats 21.3 TFLOP/s in both RowMajor and ColMajor and matches FP32-accumulated reference. | verified |
| 21 | Register-budgeted Large GEMM tile (<=128 regs/thread), predicated 128-bit row vector staging in gemm_staging, and FastDivisor32 depth-slice fold (GEMM_AND_TC.md). Done when: ColMajor syrk/symm/syr2k recover >=15 TFLOP/s while keeping RowMajor gains and yolov4 dW 27x32x739328 beats 0.412 ms. | building |
| 22 | FastDivisor32 + 128-bit channel-vectorized im2col and upsample_bilinear_backward, and coalesced 2D split-extent window_dot_weights (DOMAIN_KERNELS.md). Done when: im2col FP32 beats 418 GB/s, bilin dx FP32 beats 86 GB/s, wdot dw FP64 beats 49.7 GB/s, and all match reference. | verified |
| 23 | 128-bit vectorized take_rows, influences==4 blend_transforms, and zero-copy 1D local FFT input load (DOMAIN_KERNELS.md). Done when: take_rows, blend 4x4, and fft 256 beat 460 GB/s, 596 GB/s, and 59 us while matching reference. | verified |
| 24 | Tensor Core depth-sliced HALF GEMM routing gemm_depth_sliced through gemm_joint_matrix_stored over float partials (GEMM_AND_TC.md, Tier 2). Done when: gemm deep HALF K=184832 beats 6.90 TFLOP/s and matches FP32-accumulated reference. | verified |
| 25 | Ampere cp.async multi-stage SMEM, 4x8 warp tiling, and CTA L2 swizzling in gemm_local_tiled (GEMM_AND_TC.md, Tier 2). Done when: FP32 4096 GEMM beats 14.73 TFLOP/s toward 22+ TFLOP/s and passes all GEMM tests. | verified |
| 26 | Recursive divide-and-conquer blocked TRSM with SMEM-cached lane solves and spill-free trailing updates (GEMM_AND_TC.md, Tier 2). Done when: trsm r=n 4096 drops below 21.91 ms and matches exact and random tests. | verified |
| 27 | Deterministic stable inverted-index gather for add_rows (DOMAIN_KERNELS.md, Tier 2). Done when: add_rows FP32 8192x384 beats 26.32 GB/s toward 450+ GB/s with bit-exact ascending index order. | verified |
| 28 | Padded-SMEM radix-4 Stockham and Bailey 4-step 2D FFT for N>4096 (DOMAIN_KERNELS.md, Tier 2). Done when: fft 256, 4096, and 65536 beat 59 us, 115 us, and 3.07 ms within reference tolerance. | verified |
| 29 | Native Ampere ldmatrix.x4 + mma.sync.m16n8k16 Tensor Core kernel with XOR-swizzled multi-stage cp.async SMEM and direct register epilogue in gemm_joint_matrix (GEMM_AND_TC.md). Done when: HALF 2048 and 4096 GEMM exceed 50 TFLOP/s in both layouts, gemm deep HALF K=184832 exceeds 28 TFLOP/s, and all HALF GEMM tests pass. | built |
| 30 | FastFloatTiledKernel pointer-stepped K-loop, <=128-reg register double-buffering, and compute-unit tile-fill guard on leaf ProductUpdate GEMMs (GEMM_AND_TC.md). Done when: FP32 4096 GEMM beats 21.5 TFLOP/s, yolov4 15-shape FP32 sum drops below 5.3 ms, and all GEMM tests pass. | built |
| 31 | Coalesced SMEM-tiled B load/store and 4-way unrolled inner substitution in SubstitutionLaneSolve (GEMM_AND_TC.md). Done when: trsm r=n 4096 FP32 drops below 10.5 ms and all exact and random TRSM tests pass in both layouts. | verified |
| 32 | Batched diagonal-block inversion for trsm and fused single-launch dependency-tracked panel sweep for trsv (GEMM_AND_TC.md). Done when: trsm r=n 4096 FP32 drops below 9.0 ms, trsv 4096 FP32 drops below 1.0 ms, and all exact and random triangular tests pass in both layouts. | withdrawn |
| 33 | Rectangular FLOAT32 tile roles DenseTall (128x64) and DenseWide (64x128) with a register admission rule, and a 64x64x32 block of the Ampere Tensor Core policy (NVIDIA_AMD_KERNELS.md). Done when: HALF 1024 exceeds 35 TFLOP/s, gemm deep HALF K=184832 exceeds 28 TFLOP/s, yolov4 15-shape FP32 sum drops below 5.0 ms, and all GEMM tests pass. | built |
| 34 | Scratch CSC transpose gather for spmv_t and spmm_t, the sptrsv level analysis moved out of the kernel into a schedule type, and the spmv row gate by mean row length in sparse_kernels (DOMAIN_KERNELS.md). Done when: spmv_t 1M FP32 exceeds 100 GB/s, spmm_t 1M FP32 drops below 50 ms, spmv 131K FP32 exceeds 400 GB/s, and all sparse tests pass within tolerance. | building |
| 35 | AMD register bound: a bounded K unroll that ends the VGPR spills behind the slow gfx1036 layouts, and the packed FP16 dot2 inner product for HALF (NVIDIA_AMD_KERNELS.md). Done when: HALF 1024 and 2048 GEMM exceed 650 GFLOP/s on gfx1036, ColMajor syrk and syr2k FLOAT32 1024 exceed 250 GFLOP/s, RowMajor deep A^T * B FLOAT32 K=46208 exceeds 180 GFLOP/s, and all GEMM and symmetric tests pass on both CUDA and HIP. | built |
| 36 | One-launch chained block sweep for trsv, tpsv and trsm below 32 vectors: groups ordered by ticket, sub-group diagonal solves, gated on parallel work-group progress (SOLVE_SWEEPS.md). Done when: trsv FLOAT32 4096 RowMajor takes at most 0.35 ms on the RTX 3080 Ti and every exact triangular test passes unchanged. | built |
| 37 | Band sweep in 32-row windows for tbsv and for sptrsv whose levels near its rows (SOLVE_SWEEPS.md). Done when: tbsv FLOAT32 8192 takes at most 0.5 ms and sptrsv FLOAT32 1M at most 60 ms on the RTX 3080 Ti, and every triangular and sparse test passes unchanged. | building |
| 38 | Register-blocked diagonal block solve for 32 or more vectors in the recursive trsm (SOLVE_SWEEPS.md). Done when: trsm r=n FLOAT32 4096 takes at most 9.0 ms in both layouts on the RTX 3080 Ti and every exact and random trsm test passes unchanged. | verified |
| 39 | Deterministic hybrid stream-K as a schedule type beside data-parallel and depth-sliced, gated on parallel work-group progress (GEMM_DECOMPOSITION.md). Done when: the yolov4 15-shape FP32 sum takes at most 4.8 ms on the RTX 3080 Ti, repeated runs agree bit for bit, and every GEMM test passes. | built |
| 40 | HALF plans sized from the Tensor Core tile, and zero-filled edge tiles so any M, N and K keep the Tensor Cores (GEMM_DECOMPOSITION.md). Done when: gemm deep HALF 512x2304x2888 takes at most 0.30 ms and gemm HALF 1024 RowMajor at most 0.075 ms on the RTX 3080 Ti, and every HALF GEMM test passes. | verified |
| 41 | Staging width from the lead dimension in the fast FLOAT32 kernel, and a COMPLEX32 tile with the FLOAT32 register budget (GEMM_DECOMPOSITION.md). Done when: yolov4 dX 4608x722x1024 FP32 takes at most 0.55 ms and hemm COMPLEX32 1024 at most 0.75 ms on the RTX 3080 Ti, and every GEMM and complex test passes. | built |
| 42 | Row-fixed rank-2 factors, complex products through multiply_add_parts, whole-wave gemv blocks and sbmv in one kernel (LEVEL2_ARITHMETIC.md); packed spmv waits on B-218. Done when: her2 COMPLEX64 4096 takes at most 0.45 ms, gemv COMPLEX64 4096 at most 0.40 ms and sbmv FLOAT32 8192 at most 0.022 ms on the RTX 3080 Ti, every Level 2 test passing. | built |
| 43 | Blocked LU with a group-wide pivot search, and GMRES with sub-group rows and group-wide dot products (SOLVERS_AND_SIGNAL.md). Done when: lu_factor FLOAT32 256 batch 8 takes at most 0.5 ms with its bits unchanged and gmres FLOAT32 1024 at most 0.5 ms on the RTX 3080 Ti, every linalg test passing. | built |
| 44 | Two-pass FFT with its plan kept, conv1d with taps and halo in local memory, and the normal fill through sincos (SOLVERS_AND_SIGNAL.md). Done when: fft 65536 (64 rows) takes at most 0.35 ms, conv1d 65536 at most 0.06 ms and normal 16M at most 0.105 ms on the RTX 3080 Ti, every signal and random test passing. | building |
| 45 | Level 3 GEMM kernels split into one stage type per operand, sub-group tile layouts for 16, 32 and 64 lanes, inner-product types and a MatrixGemmDriver over one policy header per instruction set, chosen on the host by unit, compiled image and verified flag (KERNEL_POLICIES.md). Done when: gemm_joint_matrix.hpp and gemm_local_tiled.hpp hold no inline asm and no vendor #if, RTX 3080 Ti throughput stays within 2% of baseline, and all GEMM and package tests pass. | built |
| 46 | NVIDIA matrix policies: mma.sync m16n8k8 for sm_75, the shared m16n8k16 policy for sm_80 to sm_120 with a swizzle strip read from the L2 size, and the joint_matrix policy for the rest (NVIDIA_AMD_KERNELS.md). Done when: each policy compiles under its target guard, host chooser tests cover sm_70 to sm_120 cards against each compiled image, and HALF and FLOAT32 GEMM match ForceReference within Higham bounds. | built |
| 47 | AMD matrix policies: Wave32 WMMA of gfx11 and of gfx12 and Wave64 MFMA of gfx908 to gfx942, over one shared wave type (NVIDIA_AMD_KERNELS.md). Done when: AMDGCN codegen passes across gfx1010, gfx1030, gfx1100, gfx1200 and gfx942, and every active target matches ForceReference within Higham bounds with bitwise run-to-run repeatability. | built |
| 48 | Intel Xe policies: a SIMD16-pinned tiled GEMM for Xe-LP to Xe3, SIMD8 XMX staged through local memory for Arc Alchemist and Arrow Lake-H, SIMD16 XMX on checked 2-D block loads for Ponte Vecchio, Battlemage, Lunar Lake and Panther Lake, and sub-group tests at 8, 16, 32 and 64 lanes (INTEL_XE_KERNELS.md). Done when: SPIR-V device compilation succeeds with all three Intel policies, the sub-group tests pass at every width, and GEMM epilogue tests pass. | built |
| 49 | Unrolled register batches in the chained sweep, the strip solve and the sparse sweep, whose staging loads the compiler left serial (SOLVE_SWEEPS.md). Done when: no built entry point of the three kernels holds a stack frame for its load batch, trsv FLOAT32 4096 takes at most 0.8 ms and trsm r=n FLOAT32 4096 at most 7.0 ms on the RTX 3080 Ti, and every triangular and sparse test passes unchanged. | built |
| 50 | Chained sweep handing over a sub-group chunk at a time in blocks of 128 rows, with pivots prepared once and band triangles through it (SOLVE_SWEEPS.md). Done when: trsv FLOAT32 4096 takes at most 0.35 ms, trsm r=8 FLOAT64 4096 at most 1.8 ms and tbsv FLOAT32 8192 with 512 off-diagonals at most 1.0 ms on the RTX 3080 Ti, and every exact triangular test passes unchanged. | built |
| 51 | Transposed sptrsv swept over a column view, and the next window's entries loaded while a window solves (SOLVE_SWEEPS.md). Done when: sptrsv_t FLOAT32 1M takes at most 150 ms and sptrsv FLOAT32 1M at most 100 ms on the RTX 3080 Ti, a transposed solve gives the one-item solve's bits, and every sparse test passes. | built |
| 52 | Fused products in GroupRows and PaddedGroupRows (LEVEL2_ARITHMETIC.md). Done when: gemv Trans COMPLEX64 4096 ColumnMajor takes at most 0.50 ms on the RTX 3080 Ti and every Level 2 test passes. | verified |
| 53 | Rounds of the chained sweep that wait once: the next square's loads issued a round early, one flag asked for a round and read by an acquiring load (SOLVE_SWEEPS.md). Done when: the built kernel runs no device fence in a round of earlier blocks, trsv FLOAT32 8192 takes at most 0.8 ms and tbsv FLOAT32 8192 with 512 off-diagonals at most 1.0 ms on the RTX 3080 Ti, and every exact triangular test passes unchanged. | built |
| 54 | Block rows, vectors a group and the widest band of the window sweep taken from the device's local memory, group limit and FLOAT64 rate (SOLVE_SWEEPS.md). Done when: the plan's tests give each size for a larger local memory, a smaller group limit and a card with fast FLOAT64 units, and the RTX 3080 Ti keeps blocks of 128 and 64 rows. | verified |
| 55 | Depth split of a FLOAT32 product taken only where it beats the tile the product would launch, by the products the busiest compute unit computes (GEMM_DECOMPOSITION.md). Done when: without scratch F 722x1024x4608 takes at most 0.70 ms, 256x1152x11552 at most 0.60 ms and 128x1152x11552 at most 0.50 ms on the RTX 3080 Ti, the four products with K of 184832 and above keep the split, and every GEMM test passes. | built |
| 56 | A convolution as the tiled product over the windows of an image it does not copy, with its two gradients (GEMM_DECOMPOSITION.md). Done when: on the RTX 3080 Ti a 3 x 3 FLOAT32 convolution of 16 images of 160 x 160 x 64 takes less time than `im2col` and `gemm` together, and the exact tests of the three operations pass on the host and the device. | verified |
| 57 | A FLOAT32 product weighs the tile roles by the elements their blocks cover over a measured rate (GEMM_DECOMPOSITION.md). Done when: on the RTX 3080 Ti a product of 409600 x 32 x 27 takes at most two thirds of its time on the `Large` tile, and the six products stream-K takes keep it. | verified |
| 58 | FLOAT32 factors rounded to 11 bits on the NVIDIA matrix units, for a caller that asks (KERNEL_POLICIES.md). Done when: the rounded tiles give the exact product of small integers, and a 4096 product takes less time than on the exact tile of the RTX 3080 Ti. | building |
| 59 | A HALF convolution and its two gradients on the matrix units, over operands whose runs lie at computed offsets (GEMM_DECOMPOSITION.md). Done when: on the RTX 3080 Ti the three calls on 16 images of 160 x 160 x 64 take at most 0.6 of their FLOAT32 time, and the tests of the three operations pass in HALF. | built |
| 60 | The shape of the depth slices weighed by the elements its blocks cover over a measured rate (GEMM_DECOMPOSITION.md). Done when: on the RTX 3080 Ti the weight gradient of a 3 x 3 convolution of 32 to 32 channels on 16 images of 80 x 80 takes at most half its time on `Compact`, and no gradient of `benchmark_convolution_gradients` takes longer than before. | built |

### Work

<!-- work:begin -->
- [2026_12_15_KERNEL_GAPS](../../agent/2026_12_15_KERNEL_GAPS/PLAN.md): 34, 36, 37, 38, 39, 40, 41, 42, 43, 44
- [2026_12_22_MULTI_VENDOR_GPU_KERNELS](../../agent/2026_12_22_MULTI_VENDOR_GPU_KERNELS/SPEC.md): 33, 35, 45, 46, 47, 48
<!-- work:end -->

## Open questions

- These phases pass their tests and miss a speed target on the RTX 3080 Ti, phase 35 on the gfx1036;
  the numbers are in [the benchmarks](../../reference/BENCHMARKS.md). Each stays `built` or `building`
  until a change reaches its target or the owner moves it:

  | Phases | Missed |
  | --- | --- |
  | 30 | FLOAT32 GEMM at 4096 |
  | 33, 39 | the sum of the fifteen convolution shapes |
  | 29 | the deep HALF product of K = 184832 in ColumnMajor; HALF at 4096 has no benchmark row |
  | 36, 50, 53 | `trsv` FLOAT32 at 4096 and 8192 |
  | 49 | `trsm` FLOAT32 at 4096 with as many sides |
  | 37, 51 | `tbsv` at 8192 of band 8, `sptrsv` in both directions |
  | 34 | `spmv_t` |
  | 35 | HALF GEMM at 2048 in RowMajor |
  | 41, 42 | `hemm` COMPLEX32, `her2` and `gemv` COMPLEX64 |
  | 43, 44 | `lu_factor`, `fft`, `conv1d` and `normal` |
