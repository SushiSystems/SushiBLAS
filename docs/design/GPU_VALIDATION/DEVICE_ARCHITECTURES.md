# Device architectures and capabilities

A page of [GPU validation](README.md). It holds phase 15: the multi-vendor architecture taxonomy,
the hardware capability probe, workload-specific sub-group widths, the per-item register budget and
cache-scaled tile swizzle geometry in `device_architecture.hpp` and `device_policy.hpp` of
`modules/foundation/launch`, together with the plan that carries the phase out.

## The gaps this phase closes

Four defects of `Device::Profile` and its readers kept multi-vendor tuning out:

1. `Device::Architecture` named nine targets beside `Unknown` (`NvidiaSm70` through `NvidiaSm90`,
   `AmdGfx90a`, `AmdGfx942` and `IntelPVC`). Every AMD RDNA GPU (`gfx1010` through `gfx1201`),
   every Intel Arc and Core Ultra GPU (`tgllp` through `wcl`), NVIDIA Orin (`sm_87`) and NVIDIA
   Blackwell (`sm_100`, `sm_120`) read `Architecture::Unknown` and missed every per-architecture
   table, the benchmarked RDNA 2 `gfx1036` included.
2. The planner asked a `Profile` field for `HALF` matrix units, which read `false` whenever
   `d.get_backend()` is not `sycl::backend::ext_oneapi_cuda`, with the comment "the HALF matrix
   kernel is compiled for NVPTX alone". That is a build fact of `blas_seam_kernels`, an upper
   tier, written inside `foundation/launch`, and it hid Intel XMX, AMD WMMA and AMD MFMA units
   from every planner.
3. `Detail::resolve_sub_group_size` picks the widest width the device lists, and no other was
   kept. On Intel Xe GPUs (`{8, 16, 32}`) the widest width suits 1-D maps and shuffle reductions,
   but a register-tiled kernel compiled at `SIMD32` on a 128-GRF (4,096 B) hardware thread has 128
   B, 32 four-byte registers, per work-item. XMX DPAS runs at `SIMD8` on Arc Alchemist and at
   `SIMD16` on Arc Battlemage, Lunar Lake, Ponte Vecchio and Panther Lake.
4. The Level 3 kernels walked an 8-group CTA swizzle strip on every device, calibrated on the 6
   MiB L2 of the GA102 in the RTX 3080 Ti. The L2 sizes of the targeted GPUs span 1 MiB (TU117) to
   96 MiB (GB202).

## Architecture and family taxonomy

`Device::Architecture` keeps its first ten enumerators, `Unknown` included, at their current
values and appends the new ones after `IntelPVC`, so every existing `uint8_t` value, `to_string`
spelling, `K_GEMM_TILE_TABLE` row and test reads the same. A companion
`Device::ArchitectureFamily` groups targets that share one compute microarchitecture, so a
selector matches a generation without a switch over chips.

| Vendor | `ArchitectureFamily` | `Architecture` enumerators | `device_architecture.def` targets and hardware |
| --- | --- | --- | --- |
| NVIDIA | `NvidiaVolta` | `NvidiaSm70` | `nvidia_gpu_sm_70` (V100) |
| NVIDIA | `NvidiaTuring` | `NvidiaSm75` | `nvidia_gpu_sm_75` (RTX 20-series, GTX 16-series, T4) |
| NVIDIA | `NvidiaAmpere` | `NvidiaSm80`, `NvidiaSm86`, `NvidiaSm87` | `sm_80` (A100), `sm_86` (RTX 30-series, A2 to A40), `sm_87` (Orin) |
| NVIDIA | `NvidiaAda` | `NvidiaSm89` | `nvidia_gpu_sm_89` (RTX 40-series, L4, L40S) |
| NVIDIA | `NvidiaHopper` | `NvidiaSm90` | `nvidia_gpu_sm_90`, `nvidia_gpu_sm_90a` (H100, H200) |
| NVIDIA | `NvidiaBlackwell` | `NvidiaSm100`, `NvidiaSm120` | `sm_100` (B100, B200), `sm_120` (GeForce RTX 50-series) |
| AMD | `AmdCdna` | `AmdGfx908`, `AmdGfx90a`, `AmdGfx942` | `gfx908` (MI100), `gfx90a` (MI200), `gfx940` to `gfx942` (MI300) |
| AMD | `AmdRdna1` | `AmdGfx1010`, `AmdGfx1011` | `gfx1010` (Navi 10: RX 5700, RX 5600) and `gfx1013`, without `dot10-insts`; `gfx1011` and `gfx1012` (Navi 12 and 14: RX 5500), with it |
| AMD | `AmdRdna2` | `AmdGfx1030`, `AmdGfx1036` | `gfx1030` to `gfx1035` (RX 6000 discrete, Rembrandt), `gfx1036` (Raphael iGPU) |
| AMD | `AmdRdna3` | `AmdGfx1100`, `AmdGfx1150` | `gfx1100` to `gfx1103` (RX 7000, Radeon 780M), `gfx1150`, `gfx1151` (RDNA 3.5: Ryzen AI 300, Strix Halo) |
| AMD | `AmdRdna4` | `AmdGfx1200` | `gfx1200`, `gfx1201` (RX 9060 XT, RX 9070, RX 9070 XT) |
| Intel | `IntelXeLp` | `IntelXeLp` | `intel_gpu_tgllp`, `rkl`, `adl_s`, `adl_p`, `adl_n`, `dg1` |
| Intel | `IntelXeLpg` | `IntelXeLpg` | `intel_gpu_mtl_u`, `intel_gpu_mtl_h` (Core Ultra Series 1, no XMX) |
| Intel | `IntelXeHpg` | `IntelArcAlchemist` | `intel_gpu_acm_g10`, `acm_g11`, `acm_g12`, `intel_gpu_arl_h` (`SIMD8` XMX) |
| Intel | `IntelXeHpc` | `IntelPVC` | `intel_gpu_pvc`, `intel_gpu_pvc_vg` (Data Center GPU Max, `SIMD16` XMX, 2-D block IO) |
| Intel | `IntelXe2` | `IntelArcBattlemage` | `intel_gpu_bmg_g21`, `bmg_g31`, `intel_gpu_lnl_m` (Arc B-series, Lunar Lake, `SIMD16` XMX, 2-D block IO) |
| Intel | `IntelXe3` | `IntelXe3` | `intel_gpu_ptl_h`, `intel_gpu_ptl_u`, `intel_gpu_wcl` (Panther Lake, Wildcat Lake) |

An exact chip whose tuning differs from its family keeps its own enumerator (`AmdGfx1010` for the
missing `dot10-insts`, which LLVM 21 also leaves out of `gfx1013`; `AmdGfx1036` for the measured
iGPU). Every other target maps to the
enumerator its row names first, so the enumeration grows by instruction set and never by board.

### Toolchain gap fallback for Blackwell

The pinned `intel-llvm` 21 `device_architecture.def` stops at `nvidia_gpu_sm_90a`, while the
compiler's NVPTX backend accepts `sm_100` and `sm_120` with CUDA 12.8 or newer. When the oneAPI
architecture query answers `unknown` on `Vendor::Nvidia`, `probe` reads the CUDA compute
capability from `info::device::version` (`"major.minor"`) and the pure function
`nvidia_architecture_of_capability(major, minor)` maps `10.0` to `NvidiaSm100`, `12.0` to
`NvidiaSm120`, and anything it does not list to `Architecture::Unknown`. The same function maps
every older capability too, so the test on the RTX 3080 Ti proves that it reads the field the
query reads: both must answer `NvidiaSm86` there.

## Vendor-neutral capability descriptors

`foundation/launch` reports what the hardware offers and never which kernel headers an upper tier
compiled. `Device::MatrixUnit` names the matrix instruction class of the hardware:

| `MatrixUnit` | Hardware | Instruction and shape (FP16 in, FP32 accumulate) |
| --- | --- | --- |
| `None` | Every device below, CPUs, Intel Xe-LP and Xe-LPG, AMD RDNA 1 and 2 | No matrix unit |
| `NvidiaMmaSm70` | `NvidiaSm70` | `wmma` `16x16x16` |
| `NvidiaMmaSm75` | `NvidiaSm75` | `wmma` `16x16x16` and `mma.sync` `m16n8k8`, no `cp.async` |
| `NvidiaMmaSm80` | `NvidiaSm80` to `NvidiaSm120` | `mma.sync` `m16n8k16`, `ldmatrix`, `cp.async` |
| `AmdMfmaWave64` | `AmdCdna` | `v_mfma_f32_16x16x16_f16`, Wave64 |
| `AmdWmmaGfx11` | `AmdRdna3` | `v_wmma_f32_16x16x16_f16`, Wave32, 8-VGPR multiplicands |
| `AmdWmmaGfx12` | `AmdRdna4` | `v_wmma_f32_16x16x16_f16`, Wave32, 4-VGPR multiplicands |
| `IntelXmxSimd8` | `IntelXeHpg` | DPAS `8x8x16` at `SIMD8` |
| `IntelXmxSimd16` | `IntelXeHpc`, `IntelXe2`, `IntelXe3` | DPAS `8x16x16` at `SIMD16` |

`Profile::supports_packed_fp16_dot2` sits beside it: one instruction adds two `half` products into a
`float` (`v_dot2c_f32_f16`) on `AmdGfx1011`, `AmdRdna2`, `AmdRdna3`, `AmdRdna4` and `AmdCdna`, and
not on `AmdGfx1010`. `cp.async`, the 2-D block loads of Xe-HPC and its 256-register mode get no
field of their own: a matrix unit implies them, and no kernel asks for one alone.

The source of each fact differs by vendor:

- **NVIDIA.** The unit comes from the architecture. `info::device::matrix_combinations` on the CUDA
  backend answers per architecture, so it cannot tell a TU116 or TU117 board (GTX 16-series,
  without Tensor Cores) from a TU102 to TU106 board (RTX 20-series). CUDA defines `wmma` and
  `mma.sync` on every compute capability 7.5 device, so both read `NvidiaMmaSm75` and both run the
  matrix path correctly; the speed of that path on a GTX 16 board is not measured.
- **Intel.** `probe` asks `matrix_combinations` for an `fp16 x fp16 -> fp32` combination and takes
  `IntelXmxSimd8` or `IntelXmxSimd16` from the family. A device that lists none stays at `None`.
- **AMD.** `matrix_combinations` on the HIP backend lists only the `gfx90a` combinations that
  `matrix-hip.hpp` implements, so `probe` takes the unit from the architecture when `supports_fp16`
  holds.

Which `MatrixUnit` has a compiled kernel policy in the running binary is decided in
`blas_seam_kernels` ([kernel policies](../PUBLIC_SEAM/KERNEL_POLICIES.md)), never here.

## Sub-group widths by workload

One `sub_group_size` cannot serve both 1-D bandwidth kernels and register-blocked kernels on
Intel GPUs. `Device::Profile` records two widths:

| Field | NVIDIA | AMD RDNA | AMD CDNA | Intel Xe-LP, Xe-LPG | Intel Xe-HPG | Intel Xe-HPC, Xe2, Xe3 | CPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `sub_group_size` (1-D maps, reductions) | 32 | 32 | 64 | widest listed | widest listed | widest listed | widest listed |
| `tiled_sub_group_size` (2-D SIMT tiles, TRSM) | 32 | 32 | 64 | 16 | 16 | 16 | `sub_group_size` |

The width of a matrix instruction is fixed by the instruction, so the policy that issues it holds it.

`resolve_tiled_sub_group_size(vendor, is_cpu, widths)` returns `16` on an Intel GPU that lists 16,
and `resolve_sub_group_size(widths)` everywhere else. An Intel CPU reports `Vendor::Intel` too, so
the rule tests `is_cpu` first.

## Private register budget per work-item

`private_bytes_per_item` is the register file a work-item of a tiled kernel may fill before the
compiler spills, a hard limit like `local_mem_bytes`. `blas_seam_kernels` admits a tile only when
its accumulator takes at most half of it, leaving the other half for staged fragments, addresses
and loop state.

| Family | Derivation | `private_bytes_per_item` |
| --- | --- | --- |
| NVIDIA, every family | 255 four-byte registers per thread | 1,020 B |
| AMD RDNA 1 to 4 (Wave32) | 128 VGPRs per lane, the least a part of a family leaves | 512 B |
| AMD CDNA (Wave64) | 128 VGPRs per lane, 64 on `gfx908` | 512 B, 256 B on `gfx908` |
| Intel Xe-LP, Xe-LPG, Xe-HPG at `SIMD16` | 128 registers x 32 B / 16 lanes | 256 B |
| Intel Xe-HPC, Xe2, Xe3 at `SIMD16` | 128 registers x 64 B / 16 lanes | 512 B |
| CPU | No register file limit the kernel can see | `SIZE_MAX` |

LLVM gives no AMD kernel all 256 VGPRs, because it reserves occupancy for a group of 1,024 items and
SYCL has no way to state a smaller one ([NVIDIA and AMD kernels](../PUBLIC_SEAM/NVIDIA_AMD_KERNELS.md),
phase 35). `gfx1100` and `gfx1200` leave 192, `gfx1102` and `gfx1103` 128, and the row keeps the lower.

`private_bytes_per_item_of(architecture, tiled_sub_group_size)` is the pure function, 0 for an
architecture it does not know. The register sizes are those of the Intel graphics compiler (`getGRFSize`: 64 B from
Xe-HPC on). The 256-register mode of those families is not requested: it halves the threads of an
execution unit, and the largest tile fits without it.

## Scratchpad capacities, WGP accounting and swizzle width

`local_mem_per_compute_unit_of(architecture, local_mem_bytes)` covers every mapped architecture:

- **NVIDIA:** 96 KiB (`NvidiaSm70`), 64 KiB (`NvidiaSm75`), 164 KiB (`NvidiaSm80`, `NvidiaSm87`),
  100 KiB (`NvidiaSm86`, `NvidiaSm89`, `NvidiaSm120`) and 228 KiB (`NvidiaSm90`, `NvidiaSm100`).
  The `NvidiaSm120` figure is the lower bound taken from `sm_89`; no source that states its
  capacity was found, and a value too small only admits fewer groups.
- **AMD:** 64 KiB per CU on `AmdCdna`. On RDNA one Workgroup Processor (WGP) holds 128 KiB of LDS
  shared by its two CUs, and one work-group allocates at most 64 KiB. The HIP backend reports
  `max_compute_units` as the WGP count in the default WGP mode, so the function returns 128 KiB for
  RDNA while `admits_gemm_tile` keeps clamping one work-group to `local_mem_bytes`. The phase's run
  on the `gfx1036` confirms the reported count; the RDNA rows wait on it.
- **Intel:** 64 KiB (`IntelXeLp`) and 128 KiB (`IntelXeLpg`, `IntelArcAlchemist`, `IntelPVC`,
  `IntelArcBattlemage`, `IntelXe3`).

`cta_swizzle_width(cache_bytes)` replaces the fixed strip of 8 output tiles. `cache_bytes` is
`info::device::global_mem_cache_size`, which reports the L2:

| `cache_bytes` | Strip width | Devices |
| --- | --- | --- |
| below 2 MiB | 4 | GTX 16-series (1 to 1.5 MiB), small iGPUs |
| 2 MiB to below 16 MiB | 8 | RTX 20 and RTX 30 (2 to 6 MiB), discrete RDNA L2 (4 to 8 MiB), Lunar Lake (8 MiB), `gfx1036` |
| 16 MiB and above | 16 | RTX 40 (24 to 72 MiB), RTX 50 (32 to 96 MiB), A100 (40 MiB), H100 (50 MiB), Arc B580 and B570 (18 MiB) |

The HIP backend reports the RDNA L2 alone; the 16 to 128 MiB Infinity Cache behind it is not in
`cache_bytes`, so discrete RDNA cards read a strip of 8 by this rule. Whether they gain from 16 is
an open question of the topic, settled by a run on such a card.

## Implementation plan

### Files

| File | Change |
| --- | --- |
| `modules/foundation/launch/include/SushiBLAS/launch/device_architecture.hpp` | New and SYCL-free: `Architecture`, `ArchitectureFamily`, `MatrixUnit` and the pure functions of an architecture |
| `modules/foundation/launch/include/SushiBLAS/launch/device_policy.hpp` | Includes it; `matrix_unit`, `nvptx_image_arch`, `supports_packed_fp16_dot2`, `tiled_sub_group_size` and `private_bytes_per_item` on `Profile`; the mapping from the oneAPI query and `probe` filling them |
| `tests/foundation/launch/test_device_architecture.cpp` | New: one row of facts per architecture |
| `tests/foundation/launch/test_device_policy.cpp` | The `Small_` cases of the pure functions and the device cases below |
| `modules/foundation/launch/README.md` | The new fields, functions and enumerations |

`modules/foundation/launch/source/device_policy.cpp` holds the profile cache and `host_profile`,
which fill no architecture field; it does not change.

### Pure functions

Each is `constexpr`, takes plain values and is tested without a device:

| Function | Answers |
| --- | --- |
| `family_of(Architecture)` | The family of an architecture |
| `Detail::architecture_of_target(architecture)` | The enumerator of a oneAPI `architecture` value (`amd_gpu_gfx1031` to `AmdGfx1030`) |
| `nvidia_architecture_of_capability(int, int)` | The enumerator of a CUDA compute capability |
| `cuda_arch_of(Architecture)` | The capability as `__SYCL_CUDA_ARCH__` spells it, 860 for `sm_86` |
| `nvptx_image_arch_of(int, images)` | The newest compiled NVPTX image not newer than a card, 0 for none |
| `has_packed_fp16_dot2(Architecture)` | Whether LLVM gives the target `dot10-insts` |
| `matrix_unit_of(Architecture, bool fp16, bool lists_intel_combination)` | The matrix unit |
| `Detail::resolve_tiled_sub_group_size(Vendor, bool, widths)` | The tiled width |
| `private_bytes_per_item_of(Architecture, std::size_t)` | The register budget |
| `local_mem_per_compute_unit_of(Architecture, std::size_t)` | The scratchpad per unit (extended) |
| `cta_swizzle_width(std::size_t)` | The swizzle strip |

`probe` keeps its one call per device; the profile cache of `device_policy.cpp` keeps every kernel
launch free of `get_info` calls.

### Rules the change keeps

1. The header compiles at `-std=c++17` (library) and `-std=c++20` (`sb test --package`).
2. Existing enumerator values do not move, and `to_string` spells each new one as its name.
3. `matrix_unit` is the one field that answers for `HALF` matrix units, on every vendor.
4. No field names a kernel, a tile or a policy.

### Tests

`Small_DeviceArchitecture` and `Small_DevicePolicy` gain, with no device:

- `architecture_of_target` for the targets of the taxonomy table, and `Unknown` for an unlisted
  one.
- `family_of` for every enumerator, and `to_string` round trips.
- `nvidia_architecture_of_capability` for `7.0` to `12.0`, and `Unknown` for `13.0`.
- `architecture_of_target` of `amd_gpu_gfx1013` to `AmdGfx1010`.
- `matrix_unit_of`: `AmdGfx1010` and `AmdGfx1036` to `None`, `AmdGfx1100` to `AmdWmmaGfx11`,
  `AmdGfx1200` to `AmdWmmaGfx12`, `AmdGfx942` to `AmdMfmaWave64`, `IntelXeLp` to `None`,
  `IntelArcAlchemist` with a listed combination to `IntelXmxSimd8`, `IntelArcBattlemage` to
  `IntelXmxSimd16`, and any unit to `None` without FP16.
- `resolve_tiled_sub_group_size`: `{8, 16, 32}` on an Intel GPU to 16, on an Intel CPU to 32,
  `{32}` on NVIDIA to 32, `{64}` on CDNA to 64.
- `private_bytes_per_item_of` for every row of its table.
- `local_mem_per_compute_unit_of` for every row of its list.
- `cta_swizzle_width` at 1 MiB, 2 MiB, 6 MiB, 16 MiB and 96 MiB.

On a device, one test per available device pins what `probe` reads: the RTX 3080 Ti reads
`NvidiaSm86`, `NvidiaMmaSm80`, a tiled width of 32 and 1,020 B of registers; the `gfx1036` reads `AmdGfx1036`, `MatrixUnit::None`,
`supports_packed_fp16_dot2` and its WGP count; the OpenCL CPU device reads `is_cpu`,
`MatrixUnit::None` and `SIZE_MAX`.

### Acceptance

The phase moves to `built` when the files above hold the change and the repository's check command
passes, and to `verified` after the one build and test run that follows the whole plan
([kernel policies](../PUBLIC_SEAM/KERNEL_POLICIES.md), the gate) records every case above passing
on the three devices of this workstation.
