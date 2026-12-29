/**************************************************************************/
/* span_reduction.hpp                                                     */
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
 * @file span_reduction.hpp
 * @brief Declares the segmented reduction executors and SpanReductionTask, their task body.
 * @author Mustafa Garip
 */

#pragma once

#include <optional>
#include <vector>
#include <utility>

#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/task_handle.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/operands/scratch_lease.hpp>
#include <SushiBLAS/reduction/reduce_axis.hpp>
#include <SushiBLAS/reference/serial_reduce.hpp>

#include <SushiBLAS/reductions/axis_split_fold.hpp>
#include <SushiBLAS/reductions/finalize_width.hpp>
#include <SushiBLAS/reductions/reduction_lender.hpp>
#include <SushiBLAS/reductions/reduction_spans.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        namespace Detail
        {

            /**
             * @brief Runs one segmented fold on the host or the device, as its mode says.
             * @tparam Accum The Reduce accumulator the fold runs in.
             * @tparam Finalize Returns its value in the type it is handed: double on the host path of a sum.
             * @see modules/operations/MATH_README.md
             */
            template<template<typename> class Accum, typename T, typename Transform,
                     typename Finalize>
            class SpanReductionTask final
            {
                public:
                    /**
                     * @brief Holds everything the body needs at execute time.
                     * @param lender Lends the partials of a split extent at submit; none under
                     *        ForceReference.
                     */
                    SpanReductionTask(const Reduce::AxisSpan& span, OperandBinding in, OperandBinding out,
                                      Transform transform, Finalize finalize,
                                      std::optional<ScratchLender> lender)
                        : span_(span), in_(in), out_(out), transform_(std::move(transform)),
                          finalize_(std::move(finalize)), lender_(std::move(lender))
                    {

                    }

                    /**
                     * @brief Runs the serial host folds under ForceReference, else submits the
                     *        kernels, a strided extent split over the partials the lease holds.
                     */
                    Device::SubmittedEvents
                    operator()(const KernelPairDispatcher& pair,
                               const std::vector<sycl::event>& deps,
                               const SushiRuntime::BoundOperands& pointers) const
                    {
                        using W = Reduce::AccumulationOf<T>;
                        const T* in = operand_address<const T>(pointers, in_);
                        T* out = operand_address<T>(pointers, out_);
                        const AxisSplitLease lease = lease_axis_split<W>(lender_, pair, span_);

                        Device::SubmittedEvents done = pair.run(deps,
                            [&]
                            {
                                require_finalize_keeps_width<
                                    Finalize, typename Serial::Fold<Accum, T>::Wide>();

                                Serial::reduce_axis<Accum>(in, out, span_, transform_, finalize_);
                            },
                            [&](sycl::queue& q2, const std::vector<sycl::event>& deps2)
                                -> Device::SubmittedEvents
                            {
                                // The geometry is planned at execution time; see modules/operations/MATH_README.md.
                                return submit_axis_fold<Accum, W>(
                                    q2, span_, lease,
                                    Reduce::Detail::AxisOpen<T, W, Transform>(in, span_,
                                                                              transform_),
                                    Reduce::Detail::AxisStore<T, W, Finalize>(
                                        out, span_.out_stride, span_.extent, finalize_),
                                    deps2);
                            });
                        (void)Internal::return_scratch_after(lease.scratch, done);
                        return done;
                    }

                private:
                    /// @brief The segment geometry the fold walks.
                    Reduce::AxisSpan span_;

                    /// @brief Where the bound operands hold the input.
                    OperandBinding in_;

                    /// @brief Where the bound operands hold the result.
                    OperandBinding out_;

                    /// @brief The callable applied to each element before the fold.
                    Transform transform_;

                    /// @brief The callable applied once to each segment's fold.
                    Finalize finalize_;

                    /// @brief Lends a split extent's partials at submit; none under ForceReference.
                    std::optional<ScratchLender> lender_;
            };

            /**
             * @brief Records a segmented fold for the element type of a with_element_type arm.
             * @tparam Accum The Reduce accumulator the fold runs in.
             * @see docs/backlog/README.md
             */
            template<template<typename> class Accum, typename Transform, typename Finalize>
            struct SpanReductionArm
            {
                /** @brief Holds the recorder the task is recorded through. */
                TaskRecorder& recorder;
                /** @brief Holds the metadata the task is recorded with. */
                const TaskDescription& description;
                /** @brief Holds the operands the task declares. */
                const OperandSet& operands;
                /** @brief Holds the segment geometry the fold walks. */
                const Reduce::AxisSpan& span;
                /** @brief Holds where the bound operands hold the input. */
                OperandBinding read_T;
                /** @brief Holds where the bound operands hold the result. */
                OperandBinding write_R;
                /** @brief Holds the callable applied to each element before the fold. */
                const Transform& transform;
                /** @brief Holds the callable applied once to each segment's fold. */
                const Finalize& finalize;
                /** @brief Holds the lender of a split extent's partials, if any. */
                const std::optional<ScratchLender>& lender;
                /** @brief Receives the handle of the recorded task. */
                TaskHandle& handle;

                /** @brief Records the task for the element type named by the tag. */
                template<typename Tag>
                void operator()(Tag) const
                {
                    using T = typename Tag::type;

                    handle = recorder.record_pair(description, operands, "Axis reduction",
                        SpanReductionTask<Accum, T, Transform, Finalize>(
                            span, read_T, write_R, transform, finalize, lender));
                }
            };
        } // namespace Detail

        /**
         * @brief Records a segmented reduction over a span, one result per segment.
         * @param span The segment geometry, from axis_span_for or spatial_span_for.
         * @param finalize Callable `(auto value, std::size_t n) -> auto`, applied once per segment; value is double on the host path of a sum.
         * @throws std::invalid_argument on an operand violation; UnsupportedExecution on a device-only tensor under ForceReference or a dtype a tensor's device cannot compute in.
         * @see modules/operations/MATH_README.md
         */
        template<template<typename> class Accum, typename Transform, typename Finalize>
        TaskHandle execute_folding_span_reduction(TaskRecorder& recorder, const Tensor& t,
                                                  const Reduce::AxisSpan& span, Tensor& result,
                                                  const char* name,
                                                  SushiRuntime::OperationID op_id,
                                                  Transform transform, Finalize finalize)
        {
            require_storage(t, name, "t");
            require_device_dtype(t, name, "t");
            require_storage(result, name, "result");
            require_device_dtype(result, name, "result");
            require_dtype(result, t.dtype, name, "result");
            require_domain<Domain::Real>(t.dtype, "Axis reduction", name);

            if (result.num_elements == 0)
                return TaskHandle();

            // Operands are declared by Tensor::region(), not by data(); see modules/operations/MATH_README.md.
            OperandSet operands;
            operands.reads(t).writes(result);
            const OperandBinding read_T = operands.bind(t);
            const OperandBinding write_R = operands.bind(result);

            TaskDescription description;
            description.name = name;
            description.operation = op_id;
            description.shape = ReductionShape{t.num_elements, result.num_elements, t.dtype};
            description.submits_fixed_work = ScratchLender::K_KEEPS_RECORDED_LEASES;

            TaskHandle handle;

            // REAL only: a fold needs an ordering and an identity, and integers are not arithmetic here; see modules/operations/MATH_README.md.
            const std::optional<ScratchLender> lender = reduction_lender(recorder);
            const Detail::SpanReductionArm<Accum, Transform, Finalize> arm{
                recorder, description, operands, span, read_T, write_R, transform, finalize,
                lender, handle};
            with_element_type<Domain::Real>(t.dtype, "Axis reduction", name, arm);

            return handle;
        }

        /**
         * @brief Records a segmented reduction over one axis of a rank-2 tensor.
         * @param axis Which axis to fold away; see axis_span_for.
         * @param result Rank-1 tensor sharing t's dtype.
         * @throws std::invalid_argument for the reasons axis_span_for and execute_folding_span_reduction list.
         * @see modules/operations/MATH_README.md
         */
        template<template<typename> class Accum, typename Transform, typename Finalize>
        TaskHandle execute_folding_axis_reduction(TaskRecorder& recorder, const Tensor& t, int axis,
                                                  Tensor& result, const char* name,
                                                  SushiRuntime::OperationID op_id,
                                                  Transform transform, Finalize finalize)
        {
            require_storage(t, name, "t");
            require_device_dtype(t, name, "t");
            require_storage(result, name, "result");
            require_device_dtype(result, name, "result");
            require_dtype(result, t.dtype, name, "result");

            const Reduce::AxisSpan span = axis_span_for(t, axis, result, name);

            return execute_folding_span_reduction<Accum>(recorder, t, span, result, name, op_id,
                                                         transform, finalize);
        }
    } // namespace Dispatch
} // namespace SushiBLAS
