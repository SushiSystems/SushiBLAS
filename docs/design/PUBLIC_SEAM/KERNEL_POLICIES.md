# Multi-vendor kernel policies

A page of [public seam](README.md). It holds phase 45: the decomposition of the Level 3 SYCL GEMM
kernels in `modules/kernels/blas_seam_kernels` into staging, sub-group layout, inner-product and
matrix-unit policies, and the plan that carries phases 33, 35 and 45 to 48 out in hierarchy order.
The vendor policies are specified on [NVIDIA and AMD kernels](NVIDIA_AMD_KERNELS.md) and
[Intel Xe kernels](INTEL_XE_KERNELS.md); the device facts they read on
[device architectures](../GPU_VALIDATION/DEVICE_ARCHITECTURES.md).

## Why per-model kernels are rejected

A full kernel per GPU series fails on three counts:

1. **Bandwidth-bound families gain nothing.** Elementwise, broadcast, nonlinear, logic, Level 1
   and reduction kernels reach 740 to 820 GB/s on the RTX 3080 Ti (816 GB/s DRAM ceiling) and 32 to
   34 GB/s on the `gfx1036` (33 GB/s unified memory ceiling) with the `Launch` primitives.
2. **Generations share instruction sets.** `sm_80` to `sm_120` run one `cp.async`, `ldmatrix` and
   `mma.sync.m16n8k16` pipeline; RDNA 3 and 3.5 share the `gfx11` WMMA. Within an instruction set the
   L2 size, the scratchpad per unit and the best tile aspect differ, and those are data.
3. **Compile cost multiplies.** Every target of `-fsycl-targets` compiles every instantiated kernel
   type, so `T` targets times `M` kernel types is `T x M` backend passes.

The unit of specialisation is the instruction set, one policy header each. The unit of tuning is a
row of data.

## SOLID breaches this phase removes

- `sycl/level3/gemm_joint_matrix.hpp` held a three-stage inline-PTX pipeline and a portable
  two-stage `joint_matrix` pipeline in one `operator()`. Each new target would have been one more
  branch in the function that carries the 50 TFLOP/s Ampere path.
- `sycl/level3/gemm_local_tiled.hpp` chose `cp.async`, symmetric and prefetched loads by `if
  constexpr` inside `load_a` and `load_b`, once per operand, and wrote 32 lanes into its index math
  (`tid >> 5`, `tid & 31`).
- `launch/device_policy.hpp` answered a kernel-tier question, whether a CUDA image compiled the
  matrix kernel, in `foundation/launch`.
- `level3/product_plan.hpp` planned every kernel kind in one function. `plan_product` runs
  `ProductStepOrder`, a list of types under `level3/product_steps/`, and each writes the fields of
  the plan it owns.
- `gemm_accessed` without scratch launched through `run_product`, so an epilogue the library does
  not prebuild compiled the packed, stream-K and sliced kernels too. It launches through
  `run_unscratched_product`, and `prebuilt_products.hpp` lists what the library compiles of both.

## One coordinate system for both operands

Both operands of a product are staged in tile coordinates `(e, k)`: `e` counts along the block edge
the operand spans, M for `op(A)` and N for `op(B)`, and `k` along the depth. `op(B)` enters as its
transpose, `OperandAccess::transposed()`, whose `index(e, k)` is the integer `index(k, e)` of
`op(B)`. One stage type then serves both operands, and a stage is written and tested once. An operand
is **depth-contiguous** when neighbouring `k` are adjacent in memory and **edge-contiguous** when
neighbouring `e` are.

## The matrix-unit family

`MatrixGemmDriver<PolicyT, Block, OrderA, OrderB, Out, Store>` (`policies/matrix_gemm_driver.hpp`)
owns everything the instruction set does not change: the batch entry and depth slice, the swizzled
block order, `Store::wants`, local memory, the K loop and the epilogue. `MatrixPolicy<PolicyT, Block,
OrderA, OrderB>` (`policies/matrix_policy.hpp`) owns one work-group's block, and a policy header
specialises it for one type of `MatrixPolicyCatalog`:

| Member of a policy | Contract |
| --- | --- |
| `K_COMPILED` | Whether this device pass compiles the body; `false` leaves `operator()` empty |
| `kernel_properties()` | The launch properties: a sub-group size, or none |
| `Group` | Built from the item, a `Local` and a `MatrixBlockTask` |
| `Group::Local` | The local memory one group stages in, at most the bytes the policy states in `K_FACTS` |
| `Group::Registers` | What an item keeps between calls: its sums and its share of the next tile |
| The calls | `open(held)`, `fetch_ahead(k0, held)`, `multiply(k0, held)`, `advance(k0, held)`, `finish(held, emit)` |

`Registers` is an object of the driver's body and is passed by reference, so the compiler promotes it
to registers whatever the group object holds. `finish` calls `emit(row, col, sum)` once for each
element of the block an item holds, inside C or not; `MatrixBlockEmitter` drops what lies outside.

Every policy runs 128 work-items. One that stages in local memory names its group as
`StagedMatrixGroup<Block, Stage, Unit>` (`policies/staged_matrix_group.hpp`), which orders the
barriers and lays the windows of the epilogue over the stages. The stages:

- `NvptxCpAsyncStage` (`policies/nvptx_cp_async_stage.hpp`): three stages, native swizzled tiles,
  zero fill past the edges, filled by `cp.async`.
- `PrefetchStage` (`policies/prefetch_stage.hpp`): two stages; each item holds its 16-byte share of
  the next tile in registers while the group multiplies. A tile type per operand writes that share:
  `NativeTile` as it lies in global memory, `PairedTile` as pairs of K-steps, so a unit that wants
  depth-contiguous or VNNI-packed operands gets them from either global layout.

The units are `NvptxMmaWarp`, `AmdMatrixWave` and `JointMatrixSubGroup`. The last takes a shape type
(`NvptxJointMatrixShape`, `IntelXmxSlmShape`) with the fragment sizes and the `joint_matrix` layouts.

| Policy header | `MatrixUnit` | Compiled for | Stage |
| --- | --- | --- | --- |
| `nvptx_joint_matrix_policy.hpp` | every NVIDIA unit | `__SYCL_CUDA_ARCH__ >= 700` | `PrefetchStage`, padded `NativeTile` |
| `nvptx_mma_sm75_policy.hpp` | `NvidiaMmaSm75` | `__SYCL_CUDA_ARCH__ >= 750` | `PrefetchStage`, swizzled `NativeTile` |
| `nvptx_mma_sm80_policy.hpp` | `NvidiaMmaSm80` | `__SYCL_CUDA_ARCH__ >= 800` | `NvptxCpAsyncStage`, swizzled tiles |
| `amd_wmma_gfx11_policy.hpp` | `AmdWmmaGfx11` | `__GFX11__` | `PrefetchStage`, depth-contiguous `PairedTile` |
| `amd_wmma_gfx12_policy.hpp` | `AmdWmmaGfx12` | `__GFX12__` | `PrefetchStage`, depth-contiguous `PairedTile` |
| `amd_mfma_wave64_policy.hpp` | `AmdMfmaWave64` | `gfx908`, `gfx90a`, `gfx940` to `gfx942` | `PrefetchStage`, depth-contiguous `PairedTile` |
| `intel_xmx_slm_policy.hpp` | `IntelXmxSimd8` | SPIR-V | `PrefetchStage`, `PairedTile` with B packed |
| `intel_xmx_block2d_policy.hpp` | `IntelXmxSimd16` | SPIR-V | None: checked 2-D block loads |

The SYCL-free part of each policy is a host-tested header under `level3/`:

| Header | Holds |
| --- | --- |
| `gemm_joint_matrix_tile.hpp` | `GemmMatrixBlock<M, N>`, `GemmJointMatrixTile` (128x64), `GemmJointMatrixSmallTile` (64x64), `uses_small_matrix_block` |
| `matrix_tile_layout.hpp` | Where a chunk or a K pair of a staged tile lies: `PaddedTileLayout`, `SwizzledTileLayout`, `DepthPairLayout`, `PackedPairLayout`, and the share one item fetches |
| `matrix_fragment_layout.hpp` | Which line and K-steps a lane loads, and which `(row, col)` an accumulator holds, per instruction |
| `matrix_policy_catalog.hpp` | `MatrixPolicies`, one type a policy, `MatrixPolicyCatalog`, the list of them, and `K_MATRIX_POLICIES`, the table it gives |
| `matrix_policy_facts.hpp`, `matrix_policy_list.hpp` | `MatrixPolicyFacts` and `MatrixPolicyUnit`, what a policy states, and `MatrixPolicyList`, which numbers the policies and builds the table |
| `matrix_policy_choice.hpp` | `MatrixProduct`, `choose_matrix_policy`, `matrix_policy_is_launched` |
| `tile_order.hpp` | `TileOrder`, the axis along which a staged operand is contiguous |

### Blocks

`GemmJointMatrixTile` is 128x64 and `GemmJointMatrixSmallTile` 64x64, both 32 deep. `uses_small_matrix_block` takes
the small one when the 128x64 blocks of the batch number fewer than two per compute unit; depth
slices always cut 128x64. A 128x128 block is not built: it needs 256 items and 48 KiB of
shared memory for the same 64 accumulators per item, and no measurement asks for it.

### Choosing a policy on the host

A policy is a type in `matrix_policy_catalog.hpp`. Its `K_FACTS` holds the oldest NVPTX image whose
pass compiles its body, its local bytes for each block and whether it loads by 2-D blocks. Its
`K_UNITS` holds the matrix units it serves, each with one verified flag per block.
`MatrixPolicyCatalog` lists the types, and the number of a policy, the table `K_MATRIX_POLICIES` and
the launches `visit_matrix_policy` tries all come from that list. A new instruction set for a unit
`device_architecture.hpp` names is one type in the catalog, one policy header and its line in
`matrix_policies.hpp`, which the host's catalog cannot include because it holds device code.
`compile_matrix_policies.cpp` does not compile while a listed type has no body.

`choose_matrix_policy` reads a `MatrixProduct`, the extents, orders and leads of one
product, and takes the first row that serves the device's unit, that the image the driver will load
compiled, and whose block is verified:

1. On NVIDIA the image is `Profile::nvptx_image_arch`, the highest of `SB_NVPTX_IMAGE_ARCHS` not
   above the card's architecture (`BUILD_THROUGHPUT` phase 6). On DPC++ that list has one entry, the
   oldest card of the build. An `sm_75` image on an RTX 3080 Ti
   therefore runs `NvptxJointMatrix`, never the empty body of `NvptxMmaSm80`. A build that states no
   image reads 0 and runs no NVPTX policy.
2. A small block that is not verified falls to the large block, a large block that is not verified to
   the next row, and no row to `gemm_local_tiled`.

**A flag is true only after a recorded test run on a card of that unit.** `NvptxMmaSm80` carries it
for 128x64 and for 64x64, both run on the RTX 3080 Ti. `NvptxJointMatrix` carries it for 128x64 because it was the `HALF` path of the RTX
3080 Ti from 2026-10-19 until `cp.async` replaced it; its rows for Turing and Volta keep it so those
cards run what they ran before this phase. Every other flag is false.

`ProductSteps::product_matrix_policy`, which the slicing and the matrix-unit step of the planner share,
asks `choose_matrix_policy`, and so does the launcher, so the planner and the launcher cannot disagree. A launcher that finds no policy throws.

`matrix_policy_is_launched` folds the same choice over every known architecture at compile time. The
library instantiates only the policies it names, so a policy whose flags are false adds no kernel to
the build. `gemm_matrix_policy_stored` launches a named policy without asking; the tests use it to
run a policy whose flag is still false.

## The SIMT family

`TiledKernel<Shape, StagingA, StagingB, Product, KUnroll, Out, Store>` in `tiled_kernel.hpp` is the
prefetched tile kernel. It owns the swizzled block order, the K loop, the register double-buffer and
the store, and delegates:

- **A staging per operand** (`policies/tiled_operand_stage.hpp`): `FloatStaging`, `SymmetricStaging`
  and `HalfPairStaging` each name the stage of the current pass, `AsyncCopyStage` (`cp.async`, NVPTX
  `sm_80` and newer), `RegisterPrefetchStage` or `SymmetricStage`. A stage has `K_TRANSFER`, `load`
  and `store` over `(e, k)`, so `load_a`, `store_a`, `load_b` and `store_b` become one pair. The
  kernel is a template over the staging, whose name is the same in every pass; over the stage, the
  host and the `sm_86` pass would name two kernels, and the runtime finds a kernel by its name.
- **An inner product** (`policies/simt_inner_product.hpp`): `FmaInnerProduct` for `FLOAT32`,
  `Dot2InnerProduct` (`policies/amd_dot2_inner_product.hpp`) for `HALF`. It names the 4-byte unit
  the tile stores, one `float` or a K pair of halves, and how many K-steps a unit spans.
- **A sub-group layout** (`level3/gemm_sub_group_layout.hpp`): `SubGroupTileLayout<Lanes, Rows,
  Cols>` maps an item to its block of the tile.

| Lanes | Pass | Lane sub-tile |
| --- | --- | --- |
| 16 | Intel, pinned | `2 x 8` |
| 32 | NVPTX, AMD RDNA, any other | `4 x 8` |
| 64 | AMD CDNA (`__GFX9__`) | `8 x 8` |

Each row keeps 8 neighbouring column lanes, which read two adjacent 16-byte fragments and store one
32-byte line. The map is a bijection over the work-group, so a sub-group width it did not expect
costs local-memory conflicts and never a wrong element. The lane count is a constant of the device
pass, so it adds no kernel type. A narrower Intel width needs a launch property and is one wrapper
type, on [Intel Xe kernels](INTEL_XE_KERNELS.md).

`StageTransfer`, the value of `K_TRANSFER`, tells the kernel when to load: copies are waited for,
registers are written after the barrier, a symmetric operand writes its tile as it reads.
`gemm_fast_float.hpp` and `gemm_half_pairs.hpp` hold the host checks and the launch of each product.

The generic kernel, which takes every dtype and every stride, stays one kernel, the functor
`GenericTiledKernel` (`generic_tiled_kernel.hpp`), so that a work-group bound can be attached to it.

`GemmTileShape` gains a last parameter, the row aspect of the item block, for the roles `DenseTall`
(128x64) and `DenseWide` (64x128) of phase 33.

### Rounded FLOAT32 factors

The NVIDIA matrix units of `sm_80` and newer multiply FLOAT32 factors of 11 significant bits. That changes results, so
no plan takes it unless the caller sets `Core::ProductPrecision::TensorFloat32` on the recorder. `TensorFloatKernel`
wraps a FLOAT32 `TiledKernel` and replaces the inner product alone: its stages also serve the windows of a
convolution, which the HALF family cannot load. `TensorFloatTile<Shape>` carries the choice through the launch as a
type, and its `Exact` names the shape the generic kernel and the narrow loads are compiled for, so neither is compiled
twice. Factors are rounded to the nearest value by `cvt.rna.tf32.f32` before the product, because the instruction
drops the low bits and would shift every sum towards zero. An implementation without the 11-bit element of the matrix
extension, such as SushiSYCL, compiles no rounded tile, and `DrawPrecision` grants none there.

The option buys no time on the RTX 3080 Ti: a 4096 product takes 7.0 ms on the exact tile and 10.3 ms on the rounded one
(`benchmark_gemm`, medians of 6 runs, 2027-01-01), and no role reverses that order, so phase 58 stays open. NVIDIA's
GA102 paper gives the RTX 3090, of the same family, one peak of 35.6 TFLOPS for FLOAT32 on the lanes and for dense TF32
on the matrix units; twice that is the figure for sparse matrices. The A100, an `sm_80` card, has a TF32 peak eight
times its FLOAT32 one, and none has been measured.

## Rules every policy keeps

1. **One functor layout in every pass.** The host pass and every device pass see the same members.
   Drivers hold extents, strides, raw pointers, `OperandAccess`, `Store`, `DepthSlices` and
   `int swizzle_width`. A pass that does not compile a policy's body compiles `(void)item;`.
2. **Deterministic K order.** Every policy adds in a fixed, input-independent order with no float
   atomics, so a repeated run gives the same bits and the error stays within Higham's `gamma_k`.
3. **`HALF` accumulates in `float`.** `HFMA2` and `v_pk_fma_f16` are refused.
4. **The epilogue runs from values.** `Store` receives `(C, row, col, sum)` for each element, so a
   caller's epilogue fuses unchanged.
5. **C++17 headers**, compiled at C++17 and C++20 by `sb test --package`.
6. **Vendor code stays in `policies/`.** `gemm_joint_matrix.hpp`, `gemm_local_tiled.hpp`,
   `tiled_kernel.hpp` and the driver hold no inline `asm` and no vendor `#if`. A pass
   reaches them as a constant of `policies/device_pass.hpp` that names no vendor: `K_PASS_TILE_LANES`,
   the sub-group width it lays tiles out for, and `K_PASS_MOST_UNROLL`, the most K-steps a lane has
   registers to unroll. The headers of `level3/` hold no vendor `#if`.
7. **One kernel name in every pass.** What differs between passes is chosen inside a type, never in
   the template arguments of the kernel.

## Sub-group widths outside GEMM

The kernels that share work inside a sub-group already read its width: `Reduce::SubGroupTailEnding`
from `sg.get_max_local_range()`, `Indexing::csr_row_lanes` from the width its caller passes,
`BandSweepKernel` and `ChainedSweepKernel` from the profile. `SubstitutionLaneSolve` uses no
sub-group operation. No source of theirs changes; phase 48 adds the missing cases for 8, 16 and 64
lanes to their tests.

## Implementation plan

The steps follow the hierarchy: device facts and build edges, the shared seams, the move of today's
NVIDIA code, then the vendor policies. One build and one test run follow the last step.

| Step | Phase | Acceptance |
| --- | --- | --- |
| 1 | `GPU_VALIDATION` 15 | The test list of [device architectures](../GPU_VALIDATION/DEVICE_ARCHITECTURES.md) |
| 2 | `BUILD_THROUGHPUT` 6 | The phase text of `BUILD_THROUGHPUT` |
| 3 | 45 | The maps of `level3/` are bijections; the chooser answers every row, image and flag of its table |
| 4 | 33, 45 | Seven roles are listed; admission refuses `Large` at 256 B per item; a unit with no verified row plans `Tiled` |
| 5 | 45 | Rule 6 holds; every GEMM test on the RTX 3080 Ti gives today's bits and `sb bench gemm` stays within 2 % |
| 6 | 33, 46 | The phase 46 gate of [NVIDIA and AMD kernels](NVIDIA_AMD_KERNELS.md) |
| 7 | 35, 47 | The phase 35 and phase 47 gates of the same page |
| 8 | 48 | The GEMM gate of [Intel Xe kernels](INTEL_XE_KERNELS.md) |
| 9 | 48 | The sub-group gate of the same page |
| 10 | all | Every checker of `AGENTS.md` passes and every page names what the source holds |

The file list of each step is in the work folder's plan.

## The gate after step 10

It needs the owner's leave to build:

1. Compile each policy header for its target to assembly and find its instruction:
   `mma.sync.aligned.m16n8k16` (`sm_86`), `m16n8k8` (`sm_75`), `v_dot2c_f32_f16` or
   `v_dot2_f32_f16` (`gfx1036`), `v_wmma_f32_16x16x16_f16` (`gfx1100`, `gfx1200`) and
   `v_mfma_f32_16x16x16_f16` (`gfx942`). Compile the Intel policies for `spir64`.
2. Build once, and read the register notes of the result: `ptxas -v` for spill bytes on NVIDIA, the
   `.vgpr_spill_count` of each AMD kernel's metadata on `gfx1036`.
3. Test once, plain and with `--package`, on the RTX 3080 Ti, the `gfx1036` and the CPU device.
4. Measure `sb bench gemm`, `triangular` and `sparse` against [benchmarks](../../reference/BENCHMARKS.md).

A phase is `verified` only for the cards that ran it. A policy whose card is not at hand ends at
`built` with its flag false.
