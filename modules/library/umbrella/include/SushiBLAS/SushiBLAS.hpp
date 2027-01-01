/**************************************************************************/
/* SushiBLAS.hpp                                                          */
/**************************************************************************/
/*                          This file is part of:                         */
/*                                SushiBLAS                               */
/*                https://github.com/SushiSystems/SushiBLAS               */
/*                         https://sushisystems.io                        */
/**************************************************************************/
/* Copyright (c) 2026-present Mustafa Garip & Sushi Systems               */
/*                                                                        */
/* Licensed under the Apache License, Version 2.0 (the "License"); you    */
/* may not use this file except in compliance with the License. You may   */
/* obtain a copy of the License at                                        */
/*                                                                        */
/*     https://www.apache.org/licenses/LICENSE-2.0                        */
/*                                                                        */
/* Unless required by applicable law or agreed to in writing, software    */
/* distributed under the License is distributed on an "AS IS" BASIS,      */
/* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or        */
/* implied. See the License for the specific language governing           */
/* permissions and limitations under the License.                         */
/**************************************************************************/

/**
 * @file SushiBLAS.hpp
 * @brief Includes every public header of SushiBLAS.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>
#include <SushiBLAS/arithmetic/device_math.hpp>
#include <SushiBLAS/arithmetic/multiply_add.hpp>
#include <SushiBLAS/arithmetic/narrow.hpp>
#include <SushiBLAS/arithmetic/no_contraction.hpp>
#include <SushiBLAS/arithmetic/mish.hpp>
#include <SushiBLAS/arithmetic/safe_math.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/errors.hpp>
#include <SushiBLAS/core/export.hpp>
#include <SushiBLAS/core/log_port.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/core/product_precision.hpp>
#include <SushiBLAS/core/sparse_types.hpp>
#include <SushiBLAS/core/sushilog_port.hpp>
#include <SushiBLAS/core/traits.hpp>
#include <SushiBLAS/core/version.hpp>
#include <SushiBLAS/cost/composite_cost.hpp>
#include <SushiBLAS/cost/cost.hpp>
#include <SushiBLAS/cost/cost_shape.hpp>
#include <SushiBLAS/cost/cost_table.hpp>
#include <SushiBLAS/geometry/interpolation.hpp>
#include <SushiBLAS/geometry/matrix4.hpp>
#include <SushiBLAS/geometry/quaternion.hpp>
#include <SushiBLAS/geometry/convolution_activation.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/geometry/transform.hpp>
#include <SushiBLAS/geometry/vector3.hpp>
#include <SushiBLAS/graph_primitives/combiners.hpp>
#include <SushiBLAS/graph_primitives/counting_sort.hpp>
#include <SushiBLAS/graph_primitives/fixed_order_fold.hpp>
#include <SushiBLAS/graph_primitives/fixed_order_reduce.hpp>
#include <SushiBLAS/graph_primitives/fixed_order_scan.hpp>
#include <SushiBLAS/graph_primitives/host_buffer.hpp>
#include <SushiBLAS/graph_primitives/invalid_graph.hpp>
#include <SushiBLAS/graph_primitives/prefix_scan.hpp>
#include <SushiBLAS/graph_primitives/primitive_options.hpp>
#include <SushiBLAS/graph_primitives/primitive_recorder.hpp>
#include <SushiBLAS/graph_primitives/radix_plan.hpp>
#include <SushiBLAS/graph_primitives/reduce.hpp>
#include <SushiBLAS/graph_primitives/runtime_primitive_recorder.hpp>
#include <SushiBLAS/graph_primitives/segmented_reduce.hpp>
#include <SushiBLAS/launch/coordinate_split.hpp>
#include <SushiBLAS/launch/device_architecture.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/element_view.hpp>
#include <SushiBLAS/launch/fast_divisor.hpp>
#include <SushiBLAS/launch/indexed_view.hpp>
#include <SushiBLAS/launch/kernel_variant.hpp>
#include <SushiBLAS/launch/recording_queue.hpp>
#include <SushiBLAS/launch/split_maps.hpp>
#include <SushiBLAS/launch/strided_map_split.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/orthonormal/orthonormal_sweep.hpp>
#include <SushiBLAS/reduction/leaf_term_reads.hpp>
#include <SushiBLAS/reference/reference_accumulator.hpp>
#include <SushiBLAS/reference/serial_1d.hpp>
#include <SushiBLAS/reference/serial_reduce.hpp>
#include <SushiBLAS/sparse_assembly/sparse_assembly.hpp>
#include <SushiBLAS/substitution/running_solution.hpp>
#include <SushiBLAS/sparse_storage/sparse_builder.hpp>
#include <SushiBLAS/sparse_storage/sparse_matrix.hpp>
#include <SushiBLAS/sparse_storage/sparse_vector.hpp>
#include <SushiBLAS/tensor/block_maker.hpp>
#include <SushiBLAS/tensor/host_block.hpp>
#include <SushiBLAS/tensor/host_data_type.hpp>
#include <SushiBLAS/tensor/owner_queue.hpp>
#include <SushiBLAS/tensor/planned_block.hpp>
#include <SushiBLAS/tensor/runtime_block.hpp>
#include <SushiBLAS/tensor/storage.hpp>
#include <SushiBLAS/tensor/storage_block.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/tensor/tensor_factory.hpp>
#include <SushiBLAS/blas_seam_kernels/band_access.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/blas_seam_kernels/givens.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/channel_bias_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/packed_product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/plan_product.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_kernels.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_split.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/settle_product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/stream_k_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/stream_k_schedule.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tensor_float_support.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tensor_float_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/modified_givens.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/packed_access.hpp>
#include <SushiBLAS/blas_seam_kernels/reference/level3/gemm.hpp>
#include <SushiBLAS/blas_seam_kernels/row_cursor.hpp>
#include <SushiBLAS/blas_seam_kernels/symmetric_access.hpp>
#include <SushiBLAS/blas_seam_kernels/symmetric_row.hpp>
#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/graph_task_sink.hpp>
#include <SushiBLAS/engine/host_graph_sink.hpp>
#include <SushiBLAS/engine/host_mode_admission.hpp>
#include <SushiBLAS/engine/host_node_buffer_source.hpp>
#include <SushiBLAS/engine/host_scratch_source.hpp>
#include <SushiBLAS/engine/host_task_sink.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/engine/kernel_run.hpp>
#include <SushiBLAS/engine/kernel_sink.hpp>
#include <SushiBLAS/engine/mode_admission.hpp>
#include <SushiBLAS/engine/node_buffer_source.hpp>
#include <SushiBLAS/engine/operand_part.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operation_options.hpp>
#include <SushiBLAS/engine/part_binding.hpp>
#include <SushiBLAS/engine/part_kernel.hpp>
#include <SushiBLAS/engine/part_kernel_table.hpp>
#include <SushiBLAS/engine/part_parameters.hpp>
#include <SushiBLAS/engine/rng_stream.hpp>
#include <SushiBLAS/engine/runtime_mode_admission.hpp>
#include <SushiBLAS/engine/runtime_node_buffer_source.hpp>
#include <SushiBLAS/engine/runtime_scratch_source.hpp>
#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/scratch_block_return.hpp>
#include <SushiBLAS/engine/scratch_block_source.hpp>
#include <SushiBLAS/engine/scratch_event_state.hpp>
#include <SushiBLAS/engine/scratch_lease_counters.hpp>
#include <SushiBLAS/engine/scratch_lending.hpp>
#include <SushiBLAS/engine/scratch_pending_returns.hpp>
#include <SushiBLAS/engine/scratch_pool.hpp>
#include <SushiBLAS/engine/recorded_scratch.hpp>
#include <SushiBLAS/engine/scratch_recorded_hold.hpp>
#include <SushiBLAS/engine/scratch_shelf.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/engine/profile_plans.hpp>
#include <SushiBLAS/engine/placement_label.hpp>
#include <SushiBLAS/engine/node_stamp.hpp>
#include <SushiBLAS/engine/scratch_work_watcher.hpp>
#include <SushiBLAS/engine/shelf_scratch_lending.hpp>
#include <SushiBLAS/engine/sycl_work_watcher.hpp>
#include <SushiBLAS/engine/work_sharing.hpp>
#include <SushiBLAS/engine/work_sharing_switch.hpp>
#include <SushiBLAS/engine/host_work_sharing_switch.hpp>
#include <SushiBLAS/engine/task.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/engine/task_handle.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/engine/task_sink.hpp>
#include <SushiBLAS/functor_map/functor_binding.hpp>
#include <SushiBLAS/functor_map/map_operand.hpp>
#include <SushiBLAS/functor_map/read_binding.hpp>
#include <SushiBLAS/functor_map/scalar.hpp>
#include <SushiBLAS/functor_map/scalar_binding.hpp>
#include <SushiBLAS/functor_map/update_binding.hpp>
#include <SushiBLAS/functor_map/write_binding.hpp>
#include <SushiBLAS/operands/blas_metadata.hpp>
#include <SushiBLAS/operands/leaf_fold_bindings.hpp>
#include <SushiBLAS/operands/leaf_fold_part.hpp>
#include <SushiBLAS/operands/matrix_operand.hpp>
#include <SushiBLAS/operands/scalar.hpp>
#include <SushiBLAS/operands/scalar_result.hpp>
#include <SushiBLAS/operands/scratch_lease.hpp>
#include <SushiBLAS/operands/shared_fold.hpp>
#include <SushiBLAS/operands/vector_operand.hpp>
#include <SushiBLAS/blas/band_operand.hpp>
#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/blas/blas_task.hpp>
#include <SushiBLAS/blas/dispatch.hpp>
#include <SushiBLAS/blas/gemm_epilogue_binding.hpp>
#include <SushiBLAS/blas/gemm_epilogue_split.hpp>
#include <SushiBLAS/blas/gemm_part_parameters.hpp>
#include <SushiBLAS/blas/gemm_plan_lease.hpp>
#include <SushiBLAS/blas/level1.hpp>
#include <SushiBLAS/blas/level1_part.hpp>
#include <SushiBLAS/blas/level2.hpp>
#include <SushiBLAS/blas/level3.hpp>
#include <SushiBLAS/blas/packed_operand.hpp>
#include <SushiBLAS/blas/packed_product_scratch.hpp>
#include <SushiBLAS/blas/product_scratch.hpp>
#include <SushiBLAS/blas/rank_update_part_parameters.hpp>
#include <SushiBLAS/blas/row_product_part_parameters.hpp>
#include <SushiBLAS/blas/scalar_operand.hpp>
#include <SushiBLAS/broadcast/broadcast.hpp>
#include <SushiBLAS/broadcast/broadcast_operand.hpp>
#include <SushiBLAS/broadcast/dispatch.hpp>
#include <SushiBLAS/elementwise/dispatch.hpp>
#include <SushiBLAS/elementwise/elementwise.hpp>
#include <SushiBLAS/elementwise/wrapping_math.hpp>
#include <SushiBLAS/experimental/lapack/linalg.hpp>
#include <SushiBLAS/experimental/signal/transforms.hpp>
#include <SushiBLAS/gather/gather.hpp>
#include <SushiBLAS/gather/index_operands.hpp>
#include <SushiBLAS/io/file_remover.hpp>
#include <SushiBLAS/io/io.hpp>
#include <SushiBLAS/io/io_status.hpp>
#include <SushiBLAS/logic/dispatch.hpp>
#include <SushiBLAS/logic/logic.hpp>
#include <SushiBLAS/logic/non_zero_read.hpp>
#include <SushiBLAS/nonlinear/dispatch.hpp>
#include <SushiBLAS/nonlinear/nonlinear.hpp>
#include <SushiBLAS/random/dispatch.hpp>
#include <SushiBLAS/random/positioned_dispatch.hpp>
#include <SushiBLAS/random/positioned_random.hpp>
#include <SushiBLAS/random/random.hpp>
#include <SushiBLAS/random/rng_position_tensor.hpp>
#include <SushiBLAS/reductions/arg_axis_reduction.hpp>
#include <SushiBLAS/reductions/arg_reduction.hpp>
#include <SushiBLAS/reductions/centred_reduction.hpp>
#include <SushiBLAS/reductions/count_in_input_dtype.hpp>
#include <SushiBLAS/reductions/count_result.hpp>
#include <SushiBLAS/reductions/dispatch.hpp>
#include <SushiBLAS/reductions/finalize_width.hpp>
#include <SushiBLAS/reductions/folding_reduction.hpp>
#include <SushiBLAS/reductions/index_result.hpp>
#include <SushiBLAS/reductions/planned_partials.hpp>
#include <SushiBLAS/reductions/reduce_identity_finalize.hpp>
#include <SushiBLAS/reductions/reduce_identity_transform.hpp>
#include <SushiBLAS/reductions/reduction_lender.hpp>
#include <SushiBLAS/reductions/reduction_scratch.hpp>
#include <SushiBLAS/reductions/reduction_spans.hpp>
#include <SushiBLAS/reductions/reduction_task.hpp>
#include <SushiBLAS/reductions/reductions.hpp>
#include <SushiBLAS/reductions/scalar_reduction.hpp>
#include <SushiBLAS/reductions/span_reduction.hpp>
#include <SushiBLAS/reductions/value_result.hpp>
#include <SushiBLAS/sparse/accumulator_size.hpp>
#include <SushiBLAS/sparse/sparse.hpp>
#include <SushiBLAS/sparse/sparse_matrix_operand.hpp>
#include <SushiBLAS/sparse/sparse_vector_operand.hpp>
#include <SushiBLAS/spatial/spatial.hpp>
#include <SushiBLAS/spatial/window.hpp>
#include <SushiBLAS/spatial/window_part_parameters.hpp>
#include <SushiBLAS/signal/signal.hpp>
#include <SushiBLAS/blend/blend.hpp>
#include <SushiBLAS/index/index_ops.hpp>
#include <SushiBLAS/profile/profile.hpp>

#if SB_ENABLE_PROFILER
#include <SushiBLAS/profiling/blas_environment.hpp>
#include <SushiBLAS/profiling/ceilings.hpp>
#include <SushiBLAS/profiling/ceilings_file.hpp>
#include <SushiBLAS/profiling/ceilings_source.hpp>
#include <SushiBLAS/profiling/folder_ceilings_source.hpp>
#include <SushiBLAS/profiling/profiler_parts.hpp>
#endif

#if defined(SB_DISTRIBUTED)
#include <SushiBLAS/cluster/bound_pack.hpp>
#include <SushiBLAS/cluster/cluster_binding.hpp>
#include <SushiBLAS/cluster/cluster_node_buffers.hpp>
#include <SushiBLAS/cluster/pack_layout.hpp>
#include <SushiBLAS/cluster/remote_task.hpp>
#include <SushiBLAS/cluster/tensor_pack.hpp>
#include <SushiBLAS/cluster/worker_part_kernels.hpp>
#endif
