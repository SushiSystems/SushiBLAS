# Gpu validation

| ID | Pri | State | Title | Done when | Blocked by | Source | Origin | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-23 | P2 | unmeasured | Confirm the device profile on the card | `Device::Profile` reports `has_dedicated_local_memory = true` on the RTX 3080 Ti |  | `docs/design/GPU_VALIDATION/README.md` |  | 2026-10-19 |
| B-24 | P2 | unmeasured | Measure the tiled GEMM's bank conflicts and register spill | the bank conflicts and the spill of the 8x8 block are measured |  | `docs/design/GPU_VALIDATION/README.md` |  | 2026-10-19 |
| B-25 | P2 | unmeasured | Run the 128-bit vector path and the grid-stride launch | both shapes of `launch_1d.hpp` have run on a GPU |  | `docs/design/GPU_VALIDATION/README.md` |  | 2026-10-19 |
| B-26 | P2 | unmeasured | Measure where an axis reduction switches to one work-group per segment | the switch point is measured on a GPU |  | `docs/design/GPU_VALIDATION/README.md` |  | 2026-10-19 |
| B-27 | P2 | unmeasured | Run SushiAI's determinism regressions on the GPU | the regressions have passed on the card |  | `docs/design/GPU_VALIDATION/README.md` |  | 2026-10-19 |
| B-28 | P2 | unmeasured | Run the group-per-row GEMV and SYMV paths | both paths have run on a device that chooses them; on the CPU only a 4 x 16384 GEMV reaches them and SYMV never does |  | `docs/design/GPU_VALIDATION/README.md` |  | 2026-10-19 |
| B-29 | P2 | unmeasured | Confirm the device memory alignment on a run | `Storage` is seen to receive 128-byte aligned memory on CUDA, and on Level Zero when a machine with it is at hand |  | `docs/design/GPU_VALIDATION/README.md` |  | 2026-10-19 |
| B-30 | P2 | unmeasured | Measure the weight gradient of `window_dot` | the cost of its two 64-bit divisions per term is measured |  | `docs/design/GPU_VALIDATION/README.md` |  | 2026-10-19 |
| B-162 | P2 | open | Pass the two medium tests that fail on the CI CPU device | ADeviceSizedLaunchStopsAtItsLiveWidth and ALevelOneLeaseIsThePlannedPartialsTimesThePartialBytes pass on the Linux CI job |  | `tests/support/primitive_recorder_contract.hpp` |  | 2026-11-14 |
| B-215 | P2 | open | Measure the cause of each gfx1036 gap the benchmarks leave unexplained | symv and trmv RowMajor, FP64 GEMM 2048, im2col FP32 128 and the kept sub-group width of 64 each have a counter-measured cause on gfx1036 |  | `docs/reference/BENCHMARKS.md` |  | 2026-12-15 |
| B-239 | P2 | open | End the VGPR spills of the AMD kernels outside the tiled GEMM | vgpr_spill_count is 0 for the stream-K, LuBlockedFactor, PackedProductKernel and ChainedSweepKernel kernels of the gfx1036 image. |  | `docs/design/PUBLIC_SEAM/NVIDIA_AMD_KERNELS.md` |  | 2026-12-22 |
| B-243 | P2 | open | Device tests fail on a GPU without shared USM, as the gfx1036 under HIP | The GEMM, syrk, syr2k and symm tests pass on the gfx1036 with ONEAPI_DEVICE_SELECTOR=hip:gpu |  | `modules/foundation/host_device` |  | 2026-12-22 |
| B-245 | P3 | blocked | An AMD kernel gets half a lane's registers, as SYCL cannot state its group size | The metadata of a kernel with reqd_work_group_size(1, 16, 16) reads .max_flat_workgroup_size 256 on gfx1036 | external: the fix from the toolchain | `docs/design/PUBLIC_SEAM/NVIDIA_AMD_KERNELS.md` | toolchain | 2026-12-22 |
