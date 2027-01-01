# Changelog

The entries dated before 2026-09-07 were reshaped to one line each on 2026-10-05, and their
original text is frozen in the changelog document in the version history.

## Unreleased

- 2027-01-01 — deps: Changed the pinned SushiRuntime to v0.14.0, whose CLI builds with SushiSYCL by default and names a build tree after its toolchain (`sushistack.deps.toml`).
- 2027-01-01 — nonlinear: Added `NonLinearOps::mish` and `mish_backward`, one kernel each (`nonlinear.hpp`).
- 2027-01-01 — arithmetic: Added `Math::mish` and `Math::mish_slope` (`mish.hpp`).
- 2027-01-01 — geometry: Added `ActivationKind::Mish`, which a convolution applies before its store (`convolution_activation.hpp`).
- 2027-01-01 — blas_seam_kernels: Changed `choose_slice_shape` and `choose_slice_tile` to take a `GemmTileProduct` and to weigh the roles by their measured rates (`gemm_tile_choice.hpp`).
- 2027-01-01 — spatial: Added HALF to `SpatialOps::convolution` and its two gradients; the Tensor Cores of an NVIDIA GPU sum them (`spatial.hpp`).
- 2027-01-01 — blas_seam_kernels: Added matrix-unit products over operands whose runs lie at computed offsets, such as the windows of an image (`gemm_joint_matrix.hpp`, `operand_tile_orders.hpp`).
- 2027-01-01 — spatial: Added `SpatialOps::convolution`, `convolution_backward` and `convolution_weights_backward`, which read an image where a product read its im2col matrix (`spatial.hpp`).
- 2027-01-01 — spatial_kernels: Added the convolution kernels, the tiled GEMM over the windows of an image and over its stride phases (`sycl/convolution.hpp`, `window_access.hpp`).
- 2027-01-01 — blas_seam_kernels: Changed `GemmOperandTraits::K_VECTOR_FETCH` to `K_RUNS`, a breaking change for an operand type that states its own traits (`operand_runs.hpp`).
- 2027-01-01 — engine: Added `set_product_precision` to `Engine` and `TaskRecorder`; `TensorFloat32` lets a device round each FLOAT32 factor to 11 bits (`product_precision.hpp`).
- 2027-01-01 — blas_seam_kernels: Added the rate of a role to `GemmTileEntry`; `choose_gemm_tile` takes the least covered elements over it (`gemm_tile_table.hpp`).
- 2027-01-01 — engine: Added `TaskRecorder::set_expects_command_graph`; a product recorded so is never stream-K, which a command graph refuses (`task_recorder.hpp`).
- 2027-01-01 — engine: Raised the scratch the recorded bodies of a device may hold from 256 MiB to 1 GiB (`scratch_recorded_hold.hpp`).
- 2027-01-01 — reduction: Changed `plan_axis_split` to give every lane of a group terms when the segments are fewer than a sub-group (`reduce_axis.hpp`).
- 2026-12-31 — cli: Changed the default SYCL toolchain from `intel-llvm` to `sushisycl`, which `sb setup` installs; `sb toolchain intel-llvm` keeps the former one (`BUILDING.md`).
- 2026-12-31 — cli: Changed the name of a build tree from `default-<type>` to `<toolchain>-<type>` and its flags, such as `sushisycl-release-asan`; a tree with the old name is used on (`tree_choice.py`).

## v0.8.0 — 2026-12-31

- 2026-12-31 — ci: Named the kernel cache of a runner after the processor's features and the runner image as well as the processor (`restore-kernel-cache/action.yml`).
- 2026-12-31 — blas_kernels: Chose between the staged and the stored solution once per row of a triangular solve with many right sides, not at each step (`substitution_lane_solve.hpp`).
- 2026-12-31 — linalg_kernels: Moved the panel steps of the blocked LU into one function and forced `finish_panel` and `solve_upper_rows` inline, which leaves the device kernel without a stack (`lu_blocked.hpp`).
- 2026-12-31 — index_kernels: Changed `outranks` to take whether the first value comes first in place of two positions, and split the loop of `is_in_top_k` so that the compiler tests the ranked value for a NaN once (`selection.hpp`).
