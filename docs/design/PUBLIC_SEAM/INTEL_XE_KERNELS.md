# Intel Xe kernels

A page of [public seam](README.md). It holds phase 48: the pinned SIMT tile and the two XMX policies
for Intel GPUs from Xe-LP to Xe3, and the sub-group widths the other kernel families are tested at.
The seams are on [multi-vendor kernel policies](KERNEL_POLICIES.md), the device facts on
[device architectures](../GPU_VALIDATION/DEVICE_ARCHITECTURES.md).

## What an Xe thread gives a work-item

A hardware thread owns 128 registers of 32 B on Xe-LP, Xe-LPG and Xe-HPG. The compiler divides them
by the sub-group width: at `SIMD32` a work-item has 128 B, at `SIMD16` 256 B. Xe-HPC, Xe2 and Xe3
have registers of 64 B, twice as much. The GEMM tile `Large` holds 256 B of accumulators per item,
so a launch the compiler widens to `SIMD32` spills on the first three families and has no room for
anything else on the others.

The matrix units come in two forms. Xe-HPG runs its systolic array at `SIMD8` and has no 2-D block
load, so a load from global memory gathers. Xe-HPC, Xe2 and Xe3 run it at `SIMD16`
and load a 2-D block with a bounds check in one message.

## The pinned SIMT tile

`SubGroupPinned<Lanes, Kernel>` (`policies/sub_group_pinned.hpp`) wraps a tiled kernel and returns
`sub_group_size<Lanes>` from `get(properties_tag)`. It runs the wrapped kernel's `run<Lanes>(item)`, so the kernel's lane map
matches the width the property fixes. Its body compiles in the SPIR-V pass alone, which keeps the
extra kernel type free of NVPTX and AMDGCN code.

`gemm_local_tiled_at<16, ...>` launches the wrapper, and `gemm_local_tiled_stored` calls it when
`pins_tile_lanes` holds: the device is an Intel GPU whose `tiled_sub_group_size` is 16 and
`K_SIMD16_TILE_VERIFIED` is true (`tiled_launch.hpp`). The flag starts false. The CPU
device of a workstation runs the same SPIR-V image, so a device test launches the wrapper there and
checks the lane map against the reference; it proves the arithmetic and nothing about an Xe GPU.

The register rule of `admits_gemm_tile` picks the shape. 256 B per item refuses the three shapes
with 256 B of accumulators, `Large`, `Balanced` and `Wide`, and admits `Dense`, `Compact`,
`DenseTall` and `DenseWide`; 512 B admits all seven.

## XMX through local memory (`IntelXmxSlm`, `SIMD8`)

Serves Arc Alchemist (`acm_g10`, `acm_g11`, `acm_g12`) and Arrow Lake-H.

- **Geometry.** 128 items are 16 sub-groups in a 4x4 grid. Each holds `4 x 2` products of
  `8x8x16` on the 128x64 block and `2 x 2` on the 64x64 block: 64 and 32 accumulators per item.
- **Staging.** `PrefetchStage` with a `PairedTile` for each operand writes A depth-contiguous and B packed: K-steps `2p` and
  `2p + 1` of one column lie side by side, the `ext_intel_packed` order the unit reads. Loading B
  row-major instead would make each `joint_matrix_load` repack it. The host plans 30,720 B or
  20,480 B of local memory; the packed B needs no padding, so the group takes 29,184 B or 18,944 B.
- **Epilogue.** SPIR-V gives no portable coordinates for an accumulator, so each `8x8` fragment is
  stored to a 64-float window of the sub-group in the staging memory, after a group barrier, and
  handed to `Store` from there.

## XMX through 2-D block loads (`IntelXmxBlock2d`, `SIMD16`)

Serves Ponte Vecchio, Arc Battlemage, Lunar Lake and Panther Lake. A thread holds 4 KiB of
accumulators and 1.25 KiB of fragments in its 8 KiB, so the 256-register mode, which halves the
threads, is not requested.

- **No staging.** Each sub-group loads its fragments with `joint_matrix_load_checked` straight from
  global memory. The load returns zeros past the extents and packs a row-major B itself, so the K
  loop has no local memory and no barrier. The fragments two K-tiles ahead are
  prefetched to L1 where they lie wholly inside the operand.
- **Geometry.** 128 items are 8 sub-groups in a 4x2 grid. Each holds `4 x 2` products of `8x16x16`
  on the 128x64 block and `2 x 2` on the 64x64 block.
- **Layouts.** The load needs both operands row-major. A product whose operands are both
  column-major runs as its transpose, `C^T = op(B)^T op(A)^T`: the group swaps the roles of the
  operands and emits through `TransposedEmitter`, which swaps the coordinates back.
- **Preconditions** from the extension's hardware table: K and the column extent even, lead a
  multiple of 4 halves, `lead * 2` at most 2^24 bytes, base 4-byte aligned. `joint_matrix_operand`
  covers alignment; `block_2d_product_fits` adds the rest and the layout rule. A product
  outside them runs the tiled kernel.
- **Epilogue.** Each fragment passes through a 128-float window of its sub-group; the eight windows
  take 4,096 B.

The extension lists the checked load for `pvc`, `bmg_g21`, `lnl_m`, `ptl_h` and `ptl_u`. `bmg_g31`
and `wcl` share the instruction set but are not on that list, which a run would have to settle.

## Sub-group widths of the other families

The review of 2026-12-22 read every kernel that uses a sub-group and found none that assumes 32
lanes:

| Kernel | Where its width comes from |
| --- | --- |
| `Reduce::SubGroupTailEnding` (`reduce_1d`, `reduce_axis`, `row_reduction`) | `sg.get_max_local_range()` in the kernel |
| `spmv`, `spmm` | `Indexing::csr_row_lanes(nnz, rows, sub_group)`, which never exceeds `sub_group` |
| `BandSweepKernel`, `ChainedSweepKernel` | `Profile::sub_group_size`; a width above 64 is refused |
| `SubstitutionLaneSolve` | No sub-group operation; its lanes are the work-group's items |

The work is therefore tests, at widths 8, 16, 32 and 64.

### GEMM gate

The three headers compile for `spir64`; the pinned tile passes the device tests on the CPU device;
the host tests pin the fragment maps, the packed layout, the transposed emitter and
`block_2d_product_fits`. The flags turn true with a run of the GEMM tests on a card of each form;
none is at this workstation.

### Sub-group gate

`csr_row_lanes` never exceeds the width it is given and the sub-group fold gives the serial sum at
widths 8, 16, 32 and 64.
