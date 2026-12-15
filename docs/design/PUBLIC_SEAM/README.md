# The public seam

**Status:** Open — phases 1-9, 21, 29-35 to be verified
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
  memory, for a caller on no task graph, such as an audio block or an asset cook.
- SushiBLAS knows no physics. Only general numerical algorithms enter it: the FFT, LU, GMRES,
  conjugate gradient with or without a preconditioner, Cholesky, eigensolvers, convolution and
  folds. A physical solver, model or constraint stays in the caller; where a caller's solver is
  generic, the generic kernel enters SushiBLAS and the assembly of the physical system stays.

The owner ruled on 2026-12-14:

- Depth-sliced GEMM stores `HALF` partials in `float` (`Accumulator<T>*`) so `HALF` joins depth
  slicing with single final rounding (phase 10).
- Implementation waves run in parallel by disjoint module ownership once foundation bricks land.
- `window_dot_weights_backward` may reduce spatial windows in parallel across fixed split-extent
  chunks (phase 22), matching the `reduce_1d` phase 5 ruling: repeated device runs match bit for
  bit and stay within the Higham forward bound of the serial host reference.

## Literature review

| Source | Taken | Set aside, and why |
| --- | --- | --- |
| Volkov & Demmel (SC 2008); CUTLASS 2.x/3.x SIMT and Tensor Core GEMM (NVIDIA, 2020 to 2024) | 2-D register tiling, `K_TILE_K = 16` coalesced 128-bit staging, padded shared-memory strides, register double-buffering, cooperative shared-memory staging for `joint_matrix`, and split-K with FP32 accumulation for FP16 | Inline PTX `cp.async` and TMA pipelines: CUDA-only and breaks SYCL portability to AMD HIP wave64 and OpenCL CPU |
| Stockham / Bailey (1990), *FFTs in External or Hierarchical Memory*; Volkov & Kazian (2008), *Fitting FFT onto G80* | Work-group local-memory radix-2 and radix-4 fused FFT for `N <= 2048/4096` and inner stages of larger `N` | Mixed-radix Bluestein rewrite: out of scope for power-of-two launch overhead |
| Bell & Garland (SC 2009), *Implementing Sparse Matrix-Vector Multiplication on Throughput-Oriented Processors*; Naumov (NVIDIA, 2011), *Parallel Solution of Sparse Triangular Linear Systems* | Sub-group-per-row CSR SpMV, `nrhs`-vectorized CSR SpMM, and Kahn DAG level-set scheduling for `sptrsv` | Format conversion to SELL-C-sigma or HYB inside `spmv`: duplicates caller-owned CSR storage |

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

## Phases

| Id | Phase | State |
| --- | --- | --- |
| 1 | Record the three properties and their reasons | built |
| 2 | Rows in tiles (KERNEL_SHAPES.md). Done when: one selector chooses the row shape and tpmv, gemv and trmv with rows not contiguous run on TiledRows. | planned |
| 3 | A mirrored product that reads the triangle once. Done when: symv and spmv read each stored element once and match the reference. | planned |
| 4 | Block solve for many vectors and staged panels. Done when: the exact tests of trsm pass unchanged for both layouts and 32 or more vectors. | planned |
| 5 | A solve and its update in one launch. Done when: trsv of 32 blocks submits 32 kernels and the exact tests pass unchanged. | planned |
| 6 | A recursive solve over the product executor. Done when: trsm matches the reference on exact data and within tolerance on random data. | planned |
| 7 | A product split in depth by tile. Done when: a product with fewer tiles than units takes the split and matches the reference. | planned |
| 8 | The SYCL-free host tier and its immediate host form: `arithmetic/narrow.hpp` stops including `<sycl/sycl.hpp>` (its `sycl::half` and `sycl::bit_cast` move behind a SYCL-free type), and the reference and host kernels of the folds, scan, counting sort, segmented reduce, convolution, blend, FFT, LU and GMRES form a target a stock compiler builds, each callable at once on the calling thread over host memory (a host kernel is added where only a SYCL kernel exists). Acceptance: with a stock compiler and no SYCL toolchain, the host-tier target and its reference tests, which call every kernel through the immediate host form, build and pass. | planned |
| 9 | General solvers SushiEngine hands over, with no physics in them: Jacobi-preconditioned CG over a sparse symmetric matrix, dense Cholesky, the lowest-mode symmetric eigensolver, and device-callable small routines (pivoted solve, tridiagonal sweep) in both the host tier and the SYCL tier. Acceptance: each kernel's reference test passes on the host tier and agrees bit for bit with its SYCL form where the fold order is fixed. | planned |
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
| 31 | Coalesced SMEM-tiled B load/store and 4-way unrolled inner substitution in SubstitutionLaneSolve (GEMM_AND_TC.md). Done when: trsm r=n 4096 FP32 drops below 10.5 ms and all exact and random TRSM tests pass in both layouts. | built |
| 32 | Batched diagonal-block inversion for trsm and fused single-launch dependency-tracked panel sweep for trsv (GEMM_AND_TC.md). Done when: trsm r=n 4096 FP32 drops below 9.0 ms, trsv 4096 FP32 drops below 1.0 ms, and all exact and random triangular tests pass in both layouts. | planned |
| 33 | Rectangular FP32 SIMT tiles (128x64 and 64x128) in gemm_local_tiled and 64x64x32 Ampere Tensor Core CTA in gemm_joint_matrix (GEMM_AND_TC.md). Done when: HALF 1024 exceeds 35 TFLOP/s, gemm deep HALF K=184832 exceeds 28 TFLOP/s, yolov4 15-shape FP32 sum drops below 5.0 ms, and all GEMM tests pass. | planned |
| 34 | Scratch CSC transpose gather for spmv_t and spmm_t and single-launch device-side level-set sptrsv in sparse_kernels (DOMAIN_KERNELS.md). Done when: spmv_t 1M FP32 exceeds 100 GB/s, spmm_t 1M FP32 drops below 50 ms, sptrsv 1M FP32 drops below 200 ms, and all sparse tests pass within tolerance. | planned |
| 35 | AMD RDNA2 packed dual-rate FP16 dot2 path in gemm_local_tiled and unit-stride coalesced SMEM staging for non-contiguous transpose operands (GEMM_AND_TC.md). Done when: HALF 1024 and 2048 GEMM exceed 650 GFLOP/s on gfx1036, ColMajor syrk and syr2k FLOAT32 1024 exceed 250 GFLOP/s, RowMajor deep A^T * B FLOAT32 K=46208 exceeds 180 GFLOP/s, and all GEMM and symmetric tests pass on both CUDA and HIP. | planned |

### Work

<!-- work:begin -->
No open work.
<!-- work:end -->

## Open questions

None.
