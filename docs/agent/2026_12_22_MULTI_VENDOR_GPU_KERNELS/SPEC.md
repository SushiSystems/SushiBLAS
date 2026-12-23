# Multi-vendor GPU kernels: specification

**Status:** Open — built and tested on 2026-12-23 on the RTX 3080 Ti, the `gfx1036` and the CPU; the matrix policies of Turing, AMD and Intel wait for a card, and the last invariant below is not measured
**Implements:** BUILD_THROUGHPUT phase 6, GPU_VALIDATION phase 15, PUBLIC_SEAM phase 33, PUBLIC_SEAM phase 35, PUBLIC_SEAM phase 45, PUBLIC_SEAM phase 46, PUBLIC_SEAM phase 47, PUBLIC_SEAM phase 48
**Designs:** KERNEL_THROUGHPUT

## Scope

The Level 3 GEMM kernels and the device probe become multi-vendor. The design is on five pages, and
this file only names them:

| Part | Page |
| --- | --- |
| Architectures, matrix units, sub-group widths, register budgets | [DEVICE_ARCHITECTURES.md](../../design/GPU_VALIDATION/DEVICE_ARCHITECTURES.md) |
| Target presets and `SB_NVPTX_IMAGE_ARCHS` | [BUILD_THROUGHPUT](../../design/BUILD_THROUGHPUT/README.md), phase 6 |
| The seams, the host choice of a policy, the order of the steps and the gate | [KERNEL_POLICIES.md](../../design/PUBLIC_SEAM/KERNEL_POLICIES.md) |
| AMD register bound, packed `HALF`, rectangular tiles, NVIDIA and AMD matrix policies | [NVIDIA_AMD_KERNELS.md](../../design/PUBLIC_SEAM/NVIDIA_AMD_KERNELS.md) |
| Intel policies and the sub-group tests | [INTEL_XE_KERNELS.md](../../design/PUBLIC_SEAM/INTEL_XE_KERNELS.md) |

## What the review of the first design changed

- The slow `gfx1036` layouts spill 311 to 413 VGPRs; strided loads are not their cause.
- One role name per rectangle: `DenseTall` and `DenseWide`. The pages used three sets of names.
- No query separates a GTX 16 board from an RTX 20 board, so there is no runtime split.
- Xe-HPC and newer have 64 B registers, so the tiles fit without the 256-register mode. Neither a
  device-link option nor a kernel property asks for it.
- A policy runs only when the loaded image compiled it and a recorded run verified it. Backend
  macros alone would have launched an empty kernel body on an `sm_75` image.
- `gfx1013` has no `dot10-insts`. `gfx1010` and `gfx1013` keep the generic `HALF` kernel.
- LLVM 21 already pairs FMAs for VOPD, so no source ordering is written.
- No unmeasured row enters `K_GEMM_TILE_TABLE`, and no family lookup is added.
- The sub-group kernels outside GEMM already read their width; only tests are missing.
- The 128x128 Tensor Core block is dropped, and the MFMA group has 128 items, not 256.

## Invariants

- Every installed header compiles at C++17 and at C++20.
- A caller's epilogue fuses unchanged on every policy.
- A kernel functor has the same members in every compilation pass.
- `HALF` accumulates in `float`, with no float atomics, and a repeated run gives the same bits.
- The RTX 3080 Ti runs every product on the kernel it ran before, except a `HALF` product of few
  blocks, which takes the 64x64 block. The bits of every product stay the same.
