# NVIDIA and AMD kernels

A page of [public seam](README.md). It holds phases 46 and 47 and the parts of phases 33 and 35 they
build on: the matrix-unit policies of NVIDIA and AMD, the rectangular `FLOAT32` tiles, the AMD
register bound and the packed `HALF` inner product. The seams these plug into are on
[multi-vendor kernel policies](KERNEL_POLICIES.md).

## The AMD register bound (phase 35)

The two slow layouts measured on the `gfx1036` on 2026-12-15, ColumnMajor `syrk` and `syr2k` (26.3
and 26.8 GFLOP/s) and the RowMajor deep `A^T * B` (20.5 GFLOP/s), were put down to strided loads
that thrash the L1 cache. The staging of `FastFloatTiledKernel` already read every operand along its
unit-stride axis on the day of that run, so strided loads are not the cause.

The kernel metadata inside the Release library of 2026-12-17 names it. For the `gfx1036` image,
`FastFloatTiledKernel` with the `Large` tile (256 B of accumulators per item) reads:

| Operand A / operand B contiguous along | K-steps unrolled | VGPRs | Spilled VGPRs | Measured on that layout |
| --- | --- | --- | --- | --- |
| depth / depth | 1 | 113 to 115 | 0 | 294.4 GFLOP/s (`syrk` RowMajor) |
| depth / edge | 2 | 112 | 0 | 408 GFLOP/s (`gemm` 1024 RowMajor) |
| edge / depth | 2 | 114 | 0 | 408 GFLOP/s (`gemm` 1024 ColumnMajor) |
| edge / edge | 16 | 128 | 311 to 413 | 26.3, 26.8 and 20.5 GFLOP/s |

The one spilling layout pair is the one both slow rows run. Spilled registers live in scratch
memory, which on this device is system memory at 33 GB/s. The run below, without the spill, confirms
that it was the cause.

Every AMD kernel of the library carries `.max_flat_workgroup_size: 1024`, and LLVM derives the
registers of a lane from the largest work-group a kernel admits. On RDNA 2, 1,024 items are 32
waves, 8 on each of the 4 SIMDs of a WGP, and 1,024 VGPRs shared by 8 waves are 128. A kernel of 256
items has 2 waves per SIMD and could address all 256, but SYCL gives it no way to say so (compiler
`d5f649b`):

- `[[sycl::reqd_work_group_size]]`, `[[intel::max_work_group_size]]` and the `work_group_size`
  property reach the metadata as `.reqd_workgroup_size` at most and leave the 1,024 as it is.
- `amdgpu_flat_work_group_size` is refused on a functor's `operator()`: it "only applies to kernel
  functions".
- `--gpu-max-threads-per-block` is read for HIP alone.

A kernel therefore gets 64 VGPRs on `gfx908`, 128 on `gfx90a`, `gfx942`, `gfx1036`, `gfx1102` and
`gfx1103`, and 192 on `gfx1100` and `gfx1200`, read from the metadata of the matrix kernels and of
the library. `private_bytes_per_item` holds these limits.

**The K unroll of `TiledKernel` is bounded per pass** (`K_PASS_UNROLL`). Unrolling 16 steps pays on
NVPTX, where it hides `cp.async` latency. `K_PASS_MOST_UNROLL` is 2 in an AMDGCN pass, the depth both
spill-free layouts use. The bound ends the spill: the edge / edge layout spills 2 registers in two of its
stores and none in the others. Medians on the `gfx1036`, taken on 2026-12-22:

| Product, `FLOAT32` | 16 steps, 2026-12-15 | 2 steps | Phase 35 asks |
| --- | --- | --- | --- |
| `syrk` 1024 ColumnMajor | 26.3 GFLOP/s | 357 to 361 GFLOP/s | 250 |
| `syr2k` 1024 ColumnMajor | 26.8 GFLOP/s | 356 to 365 GFLOP/s | 250 |
| deep `A^T * B`, K = 46208, RowMajor | 20.5 GFLOP/s | 350 GFLOP/s | 180 |

502 of the 9,674 AMD kernels of the library still spill: 380 generic tiled kernels, 258 of them of
the `GemmCalledFetch` shapes, 58 packed kernels (up to 56 registers), 48 of stream-K (19), the 8 tiles
above, 4 of `LuBlockedFactor` (up to 83) and 4 of `ChainedSweepKernel` (3). No measurement says what
these cost.

## Packed `HALF` inner product (phase 35)

`Dot2InnerProduct` (`policies/amd_dot2_inner_product.hpp`) serves `HALF` where
`supports_packed_fp16_dot2` holds. The host asks the card, and a card may run the code of its family, so
the body is there in every such code: `gfx10-3-generic` has the instruction, and `gfx10-1-generic`, which
also serves `gfx1010`, writes the same sum with plain arithmetic. `__builtin_amdgcn_fdot2(a, b, c, false)` returns
`a.x * b.x + a.y * b.y + c` in `float`, two K-steps per instruction. LLVM 21 offers it with
`dot10-insts`: `gfx906` and every CDNA target, `gfx1011`, `gfx1012`, `gfx1030` to `gfx1036`,
`gfx11xx` and `gfx12xx`. `gfx1010` and `gfx1013` lack it and keep the generic kernel; no emulation is written.

- **Tile unit.** Local memory holds K pairs of halves, 4 bytes each, so the tile kernel stages,
  addresses and pads them as it does floats. A 16-deep `HALF` tile is 8 pairs deep.
- **Staging.** `HalfPairFetch` (`policies/half_pair_fetch.hpp`) reads the runs that
  `RegisterPrefetchStage` holds and writes. A depth-contiguous operand is read as 8 halves, four pairs, and written as four
  4-byte stores. An edge-contiguous operand is read as two 8-byte loads at K-steps `2p` and `2p + 1`
  and written as one interleaved 16-byte fragment.
- **Preconditions**, checked on the host: both operands unit-stride along one axis, lead and batch
  strides and base addresses aligned to the load, and depth slices of whole pairs. Any other product
  keeps the generic kernel. Extents are free: past an edge the stage writes zeros.
- **Accuracy.** The instruction flushes `float` denormals. A product of two finite halves is a
  multiple of 2^-48, so no partial sum of finite `HALF` inputs is a `float` denormal.
- **Order.** K-steps still add in ascending pairs, so runs repeat bit for bit. The pair is summed
  before it meets the accumulator, so the bits differ from the generic kernel's and stay inside its
  `gamma_k` bound.

`gemm_half_pairs_stored` (`gemm_half_pairs.hpp`) launches it, and `half_pairs_fit` holds the
preconditions. `K_DOT2_VERIFIED` is true since `Large_GemmHalfPairs` matched the generic kernel on the
`gfx1036` on 2026-12-22. The packed kernel spills no register, and the card measured:

| `HALF` product | Generic kernel | Packed pairs |
| --- | --- | --- |
| 1024 ColumnMajor | 376 GFLOP/s | 680 to 749 GFLOP/s |
| 1024 RowMajor | 370 GFLOP/s | 720 to 724 GFLOP/s |
| 2048 ColumnMajor | 368 GFLOP/s (2026-12-15) | 726 to 732 GFLOP/s |
| 2048 RowMajor | 236 GFLOP/s (2026-12-15) | 518 to 669 GFLOP/s |

Each range is two or three runs. Phase 35 asks 650 GFLOP/s at both orders. RowMajor 2048 passed it
in one run of three, and what slows that layout is not measured.

### Phase 35 gate

On the `gfx1036`: `.vgpr_spill_count` is 0 for every `TiledKernel` of the `Large` and `Dense`
shapes, 2 registers in the edge / edge layout excepted; the phase's throughput figures hold; every
GEMM and symmetric test passes on CUDA and HIP. The operation tests ask for shared USM, which the
`gfx1036` lacks, so on HIP the kernel tests alone have run.

## Rectangular `FLOAT32` tiles (phase 33)

| Role | Block | Items | Accumulators per item | Local memory |
| --- | --- | --- | --- | --- |
| `Dense` | 64x64x16 | 16x16 | 4x4 | 17,408 B |
| `DenseTall` | 128x64x16 | 16x16 | 8x4 | 25,600 B |
| `DenseWide` | 64x128x16 | 16x16 | 4x8 | 25,600 B |
| `Large` | 128x128x16 | 16x16 | 8x8 | 33,792 B |

The two new roles have their own shape for `FLOAT32` and the `Dense` shape for every other dtype, so they
add kernels for one type only. They sit beside `Wide`, which keeps its name and its shape. The
table counts one stage; `TiledKernel` keeps two, and `hosts_double_tile` asks the device for both.

`admits_gemm_tile` gains the register rule: twice a shape's accumulator bytes must fit
`private_bytes_per_item`. `K_GEMM_TILE_TABLE` holds measured rows alone. On the RTX 3080 Ti neither
rectangle earns one: over fifteen YOLOv4 products `DenseWide` leads one, by 2 %, and `Dense` or
`Large` leads the rest, so the card reaches the two roles only through `SB_GEMM_TILE`. A card without
a row is answered by the model. No row is written for a family nobody has measured.

On Turing the 64 KiB of an SM hold one `Large` group but two of either rectangle. Whether the model should prefer a
tile that fits twice is an open question, settled by a Turing run.

On the RTX 3080 Ti the throughput figures of the phase do not hold. A `HALF` 1024 call reaches 18 to
22 TFLOP/s against the 35 asked, while its kernel alone reaches 32 to 35. Deep `HALF` at K = 184832
passed 28 in one series of nine runs, in RowMajor alone. The YOLOv4 `FLOAT32` sum was 4.68 ms in one
series and 5.22 and 5.24 ms in two others, against 5.0. [Benchmarks](../../reference/BENCHMARKS.md) holds the rows.

## NVIDIA matrix policies (phase 46)

`NvptxMmaWarp` (`policies/nvptx_mma_warp.hpp`) holds what both `mma.sync` policies share: the
`ldmatrix.x4` loads, plain for a depth-contiguous tile and transposed for an edge-contiguous one,
the overlap of the next A load with the current row of products, and the register epilogue.

| Policy | Multiply per 16 K-steps | Stage | Local memory, 128x64 and 64x64 |
| --- | --- | --- | --- |
| `NvptxMmaSm80` | one `mma.sync.aligned.m16n8k16` | `NvptxCpAsyncStage`, 3 stages | 36 KiB, 24 KiB |
| `NvptxMmaSm75` | two `mma.sync.aligned.m16n8k8` | `PrefetchStage`, 2 stages | 24 KiB, 16 KiB |
| `NvptxJointMatrix` | SYCL `joint_matrix` 16x16x16 | `PrefetchStage`, 2 stages | 30 KiB, 20 KiB |

- **Lane maps.** `ldmatrix.x4` returns the four 8x8 tiles lanes 0, 8, 16 and 24 point at. For
  `m16n8k16` registers 0 and 1 hold K-steps 0 to 7 of the upper and lower 8 rows, 2 and 3 hold
  K-steps 8 to 15, so `m16n8k8` takes `(a0, a1, b0)` and then `(a2, a3, b1)`. A lane ends with rows
  `lane >> 2` and `(lane >> 2) + 8` and columns `2 * (lane & 3)` and one more.
- **`sm_75`** has `ldmatrix` and `mma.sync` and no `cp.async`. A GTX 16 board reports the same
  capability and no query separates it from an RTX 20 board, so both run one path.
- **`sm_80` to `sm_120`** share one policy. The generations differ in the swizzle strip, 8 blocks on
  RTX 30 and 16 on RTX 40, RTX 50, A100 and H100, and in the groups an SM holds, which the depth
  planner reads from the profile. `sm_90` `wgmma` is not used.
- **The 64x64 block** serves products whose 128x64 blocks number fewer than two per SM: `HALF` 1024
  has 128 of them for the 80 SMs of the RTX 3080 Ti. `benchmark_matrix_blocks` ran both blocks in
  turn on that card on 2026-12-22, twice. The kernel with 64x64 blocks took 0.75 to 0.92 of the time
  of the 128x64 block at orders 128 to 768 and 0.97 to 1.03 at 1024.

### Phase 46 gate

`ptxas` accepts the `sm_75` and `sm_86` images with no spill byte in a policy kernel; the chooser
tests cover `sm_70` to `sm_120` cards against images 750, 860 and both; on the RTX 3080 Ti the
128x64 block repeats today's bits, and the 64x64 block and an `sm_75` image each match
`ForceReference`, which sets their flags. Turing and Ada flags wait for such a card.

## AMD matrix policies (phase 47)

`AmdMatrixWave` (`policies/amd_matrix_wave.hpp`) holds what the three AMD policies share: the grid of
waves over the block, the fragment loop and the epilogue. Each policy adds its instruction type and
nothing else. All stage both operands depth-contiguous, since each lane loads a run of K-steps, and
run 128 items in 30,720 B (128x64) or 20,480 B (64x64) of LDS.

| Instruction | Lanes | A lane loads | A lane's accumulators `e` |
| --- | --- | --- | --- |
| `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` | 32 | line `lane & 15`, K-steps 0 to 15 | row `2 * e + (lane >> 4)`, column `lane & 15`, 8 values |
| `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12` | 32 | line `lane & 15`, 8 K-steps from `8 * (lane >> 4)` | row `8 * (lane >> 4) + e`, column `lane & 15`, 8 values |
| `__builtin_amdgcn_mfma_f32_16x16x16f16` | 64 | line `lane & 15`, 4 K-steps from `4 * (lane >> 4)` | row `4 * (lane >> 4) + e`, column `lane & 15`, 4 values |

A line is a row of `op(A)` or a column of `op(B)`. The signatures are those of LLVM 21's
`BuiltinsAMDGPU.def`; the lane maps come from the AMD ISA guides and IREE's and Composable Kernel's
use of the same instructions, and no run here has confirmed them.

- **Waves.** Four Wave32 waves in a 2x2 grid, or two Wave64 waves one above the other. Either way an
  item of the 128x64 block holds 64 accumulators, one of the 64x64 block 32.
- **No `joint_matrix`.** The `matrix-unified.hpp` of the toolchain stops at a `static_assert` on
  every AMD target but `gfx90a`, so these headers call the builtins and never include it.
- **VOPD.** RDNA 3 pairs independent FMAs into one dual-issue instruction. LLVM 21 schedules for that pairing after
  register allocation, so the source order of the accumulators is left as it is.
- **RDNA 1 and 2** have no matrix unit. Their `HALF` path is the packed inner product above.

### Phase 47 gate

Each header compiles for its targets and the assembly holds its instruction. `Large_AmdMatrixWave`
runs the wave, the stages and the store with a software multiply that spreads its sums over the lanes
as `gfx11` and `gfx12` do, on any `HALF` device of 32-lane sub-groups; it proves the arithmetic around
the instruction and nothing about the instruction. A policy's flags turn true with a run of the `HALF` GEMM tests on a card of its unit; none is at this workstation.

The registers above are too few for the 128x64 block. With the device libraries left unlinked, `llc`
counts 10 to 68 spilled VGPRs in the WMMA kernels on `gfx1100` and `gfx1200`, 48 to 219 on `gfx1102`
and 63 to 413 in the MFMA kernels on `gfx90a` and `gfx942`. A flag waits for a kernel without a spill
as well.
