# GPU validation checklist

**Status:** Open — phases 3, 7 to be verified
**About:** What was made for a GPU before one was at hand, what a card has confirmed since, and what no measurement covers yet.
**Modules:** modules/foundation/launch

## Problem

Several changes in this repository and in SushiAI were made for a GPU by argument and by arithmetic
while a CPU was the only device at hand. A CPU takes none of the GPU-shaped paths, so nothing had
checked them. A functional suite that passes on a card shows that those paths give the expected
values. It measures no bank conflict and no register spill.

## Solution

This page separates what a card confirmed from what is still believed. The card is an NVIDIA GeForce
RTX 3080 Ti, the runtime's first device on the development machine, so every medium test there runs
on it. The speeds are in [the benchmarks](../../reference/BENCHMARKS.md).

- A build that does not reach the card stops the checklist. Report the driver error; do not work
  around it.
- A determinism regression that fails on a GPU is reported with the test and the byte. The
  expectation is not re-recorded.
- A constant named below as the first thing to change is changed only after a measurement on the
  card.

## Literature review

| Source | Taken | Set aside, and why |
| --- | --- | --- |
| Granlund & Montgomery (PLDI 1994), *Division by Invariant Integers using Multiplication* | Host-precomputed `(multiplier, shift)` `FastDivisor32` and `FastDivisor64` replacing runtime 64-bit integer divisions in coordinate decoding | 16-bit magic tables: tensor element indices exceed `2^16` |

## Design

### What the card confirmed

| Claim | Confirmed by |
| --- | --- |
| The build reaches the card with an image it can load | `Medium_DevicePolicySm86.ASm86CUDADeviceRunsAnImageItCanLoad` |
| `Device::Profile` reads the card as the kernels assume | `Medium_DevicePolicySm86`, and the device facts of a hardware report: no CPU, 80 compute units, sub-groups of 32, 99 KiB of dedicated local memory a work-group |
| The 128-bit vector path covers every element, its scalar tail included | `Medium_LaunchWidePass`, `Medium_LaunchFusedUpdate` |
| The grid-stride launch visits every element once | `Medium_LaunchShapes.TheGridStrideLoopVisitsEveryElementOnce` |
| Two identical training runs of SushiAI agree byte for byte | SushiAI's `Medium_DeterminismRun`, `Medium_DeterminismReplay` and `Medium_DeterminismInitialisation` |

### A build for the card

[Building](../../getting_started/BUILDING.md) says how a build chooses its targets. `spir64` stays in
the list so that the same binary reaches the CPU device. The SPIR-V image never reaches an NVIDIA
GPU, because NVIDIA's OpenCL driver does not implement `clCreateProgramWithIL`. The compiler is an
intel-llvm built with `--cuda`: a stock oneAPI release has no CUDA backend and rejects the triple.

### The device profile

Every architecture decision in this library goes through `SushiBLAS::Device::Profile`
(`modules/foundation/launch/include/SushiBLAS/launch/device_policy.hpp`).
`has_dedicated_local_memory` gates the tiled GEMM and the grid-stride launch shape. If it read false
on a GPU, everything would run the CPU shape without saying so.

### Bank conflicts and register spill of the tiled GEMM (phase 3)

The tiles of `gemm_tile_shape.hpp` pad the leading dimensions of their staged operands, so that the
lanes of a sub-group reach different banks of local memory. How fast each tile runs is measured. How
many conflicts are left is not; `ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared`
counts them.

A block that spills its accumulator to local memory loses most of what blocking buys. The compiler
prints the registers and spills of each kernel:

```bash
sb build --type release -D SB_SYCL_TARGETS=nvidia_gpu_sm_86 -D SB_SYCL_DEVICE_FLAGS="-Xcuda-ptxas;-v"
```

A spill count above zero on a GEMM kernel means its tile is too wide for the architecture, and the
byte budget of `register_block_dim` comes down.

### When an axis reduction changes its shape (phase 5)

`Reduce::plan_axis` chose between one work-item and one work-group for each segment at a crossover
nobody had measured. Phases 7 to 9 of [kernel
throughput](../KERNEL_THROUGHPUT/REDUCTION_TAIL_AND_AXIS.md) replaced the rule, added a sub-group
for each segment and measured it, so phase 5 is withdrawn.

### The occupancy of a grid-stride launch

On a CPU the library takes a flat `range<1>`, which measured about 19 % faster there at 1 million
elements. A GPU takes the grid-stride `nd_range` with `K_WAVES_PER_COMPUTE_UNIT` (8) as its
occupancy target. If elementwise operations underperform, that constant is the first thing to change.

### The determinism claim

SushiBLAS links `sushiruntime_deterministic_fp` `PUBLIC`, and its guarantee is byte-for-byte
equality for the same binary on the same device. SushiAI's regression tests compare two identical
training runs as raw bytes, with no tolerance, and pass on the card.

Three decisions keep them passing:

- Gradient accumulation uses no float atomics. It accumulates through the graph's ordered
  edges, because the hardware chooses the combination order of a float atomic.
- Reductions do not use `sycl::reduction`. They run a hand-written fold whose order the launch
  shape alone decides ([kernel throughput](../KERNEL_THROUGHPUT/README.md)). The SYCL specification
  gives no deterministic combination order for an operator that is not associative, such as
  floating-point addition.
- The axis reductions follow the same rule and use no `reduce_over_group`.
  `Medium_AxisReductionStability` compares repeated runs of every shape as bytes.

One limit was found on the CPU. With compensation removed, the sequential `single_task` fallback
returned a wrong but reproducible answer, because the OpenCL CPU JIT vectorised and reassociated the
loop. The same binary on the same device still gives the same bits, so the contract holds, but one
work-item does not mean index order.

### Full validation run (phase 7)

```bash
sb test --type release     # SushiBLAS
sa test --type release     # SushiAI
sa demo mlp
```

Both suites pass on the card. The demo must report `compiles: 1`, a loss that falls from `ln C`
toward zero and 100 % accuracy on the synthetic problem. `compiles: 1` means one lowering, one
compile and N replays, which is what the architecture assumes. Its time per step on the card is
recorded nowhere yet.

### Foundation launch bricks (phases 10 to 13)

Caching `supports_device_scope_fold` in `Device::Profile`, adding the SYCL-free `FastDivisor` brick,
and vectorizing contiguous or broadcast inner axes in `strided_map` are on their own page:
[foundation launch bricks](LAUNCH_BRICKS.md).

### Forward progress between work-groups (phase 14)

The chained solve sweeps and the stream-K GEMM of `PUBLIC_SEAM` (phases 36 and 39) order
work-groups by a ticket inside one launch, which is safe only where a work-group that has begun
keeps running. `sycl_ext_oneapi_forward_progress` names that guarantee. `probe` asks the device for
`info::device::work_group_progress_capabilities<execution_scope::root_group>` once, as it reads
`supports_device_scope_fold`, into a profile field that is true when the answer holds `parallel` or
`concurrent`. A device or a compiler that does not answer reads false.

The RTX 3080 Ti lists neither with the installed compiler, so the field reads false there. A
ticketed launch then runs no more groups than the device holds at once, root-synchronised
(`Launch::plan_ticketed_launch`), and a device that cannot count them takes the path without tickets.

### Device architectures and multi-vendor capabilities (phase 15)

Extending `Device::Architecture` and `Device::ArchitectureFamily` across NVIDIA Turing to
Blackwell, AMD RDNA 1 to 4 and CDNA 1 to 3, and Intel Xe-LP to Xe3, replacing the CUDA-only
matrix probe with vendor-neutral `MatrixUnit`, `dot2`, `cp.async`, and 2-D block-IO facts,
separating 1-D, tiled, and matrix sub-group widths, and deriving CTA L2 swizzle width from
`Profile::cache_bytes` are on their own page:
[device architectures and capabilities](DEVICE_ARCHITECTURES.md).

## Phases

| Id | Phase | State |
| --- | --- | --- |
| 1 | A CUDA-capable build reaches the card | verified |
| 2 | Confirm the device profile on the card | verified |
| 3 | Measure the tiled GEMM's bank conflicts and register spill | planned |
| 4 | Run the 128-bit vector path and the grid-stride launch on the card | verified |
| 5 | Measure where an axis reduction switches to a work-group per segment. Replaced by phases 7 to 9 of KERNEL_THROUGHPUT | withdrawn |
| 6 | Run SushiAI's determinism regressions on the card | verified |
| 7 | Run both suites and SushiAI's demo on the card. Missing: the demo's time per step | building |
| 8 | The reference sums in double or compensated, after the SYMV parity failure | verified |
| 9 | Log-softmax with a per-row shift | verified |
| 10 | Cache supports_device_scope_fold in Device::Profile (LAUNCH_BRICKS.md). Done when: profile_of(dev).supports_device_scope_fold matches staged_fold_of(dev) on CPU and GPU with zero get_info calls inside reduce_1d. | verified |
| 11 | SYCL-free FastDivisor32 and FastDivisor64 wired into CoordinateSplit (LAUNCH_BRICKS.md). Done when: FastDivisor::divmod matches integer division across edge values and compiles without SYCL headers. | verified |
| 12 | Contiguous-inner-axis and broadcast 128-bit vectorization in strided_map (LAUNCH_BRICKS.md). Done when: aligned, unaligned, broadcast, and tail shapes match host reference bit for bit and raise channel_affine, broadcast_spatial, and take_rows bandwidth. | verified |
| 13 | Hardware device mul_hi_u64 in fast_divisor.hpp and FastDivisor32 fast path in strided_map WideInnerLoop (LAUNCH_BRICKS.md). Done when: FastDivisor64 emits hardware mul.hi on NVPTX, WideInnerLoop uses FastDivisor32 below 2^32 steps, and broadcast/affine exceed 650 GB/s on RTX 3080 Ti. | verified |
| 14 | `Device::Profile` records whether work-groups make parallel or concurrent forward progress at root-group scope, from `sycl_ext_oneapi_forward_progress`, false where the query is absent. Done when: the field equals the device's own list, and a device without the guarantee runs its resident groups | verified |
| 15 | Architecture taxonomy from NVIDIA Volta to Blackwell, AMD RDNA 1 to 4 and CDNA 1 to 3 and Intel Xe-LP to Xe3 in a SYCL-free header, the vendor-neutral MatrixUnit, the packed FP16 dot product, the tiled sub-group width, the register budget of a work-item and the swizzle strip read from the cache size (DEVICE_ARCHITECTURES.md). Done when: unit tests verify every mapped architecture, the Blackwell fallback, sub-group widths, register budgets, scratchpad sizes and swizzle widths with no kernel-tier assumption in foundation/launch. | verified |

### Work

<!-- work:begin -->
- [2026_12_15_KERNEL_GAPS](../../agent/2026_12_15_KERNEL_GAPS/PLAN.md): 14
- [2026_12_22_MULTI_VENDOR_GPU_KERNELS](../../agent/2026_12_22_MULTI_VENDOR_GPU_KERNELS/SPEC.md): 15
<!-- work:end -->

## Open questions

None.
