/**************************************************************************/
/* arg_axis_reduction.hpp                                                 */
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
 * @file arg_axis_reduction.hpp
 * @brief Declares the executor of an index reduction along one axis through the Reduce arg accumulators.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>
#include <SushiBLAS/reduction/reduce_axis.hpp>

#include <SushiBLAS/reductions/dispatch.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        namespace Detail
        {
            /**
             * @brief Pairs an element with its position along the axis, as a (value, index) candidate.
             * @see modules/operations/README.md
             */
            struct IndexAlongAxis
            {
                /** @brief Returns x with k as its index. */
                template<typename T>
                [[nodiscard]] Reduce::IndexedValue<T> operator()(const T& x,
                                                                 std::size_t k) const noexcept
                {
                    return Reduce::IndexedValue<T>{x, static_cast<std::int64_t>(k)};
                }
            };

            /**
             * @brief Finalizes a segment's winning candidate into its index.
             * @see modules/operations/README.md
             */
            struct IndexOfWinner
            {
                /** @brief Returns the index of the winning candidate. */
                template<typename P>
                [[nodiscard]] std::int64_t operator()(const P& best, std::size_t) const noexcept
                {
                    return best.index;
                }
            };

            /** @brief Names the shared opener over (value, index) candidates. */
            template<typename T>
            using IndexedAxisOpen =
                Reduce::Detail::AxisOpen<T, Reduce::IndexedValue<T>, IndexAlongAxis>;

            /** @brief Names the shared store that writes a segment's winning index as INT64. */
            template<typename T>
            using IndexedAxisStore =
                Reduce::Detail::AxisStore<std::int64_t, Reduce::IndexedValue<T>, IndexOfWinner>;


            /**
             * @brief Runs one segmented index fold on the host or the device, as its mode says.
             * @tparam Accum Reduce::RunningArgMax or Reduce::RunningArgMin.
             * @see modules/operations/README.md
             */
            template<template<typename> class Accum, typename T>
            class ArgAxisTask final
            {
                public:
                    /** @brief Holds everything the body needs at execute time. */
                    ArgAxisTask(const Reduce::AxisSpan& span, OperandBinding in, OperandBinding out)
                        : span_(span), in_(in), out_(out)
                    {

                    }

                    /** @brief Folds each segment serially under ForceReference, else submits the kernel. */
                    sycl::event operator()(const KernelPairDispatcher& pair,
                                           const std::vector<sycl::event>& deps,
                                           const SushiRuntime::BoundOperands& pointers) const
                    {
                        const T* in = operand_address<const T>(pointers, in_);
                        std::int64_t* out = operand_address<std::int64_t>(pointers, out_);

                        return pair.run(deps,
                            [&]
                            {
                                const IndexedAxisOpen<T> open(in, span_, IndexAlongAxis{});
                                const IndexedAxisStore<T> store(out, span_.out_stride,
                                                                span_.extent, IndexOfWinner{});

                                const std::size_t total = span_.total_segments();
                                for (std::size_t s = 0; s < total; ++s)
                                {
                                    const auto cursor = open(s);
                                    Accum<Reduce::IndexedValue<T>> fold;
                                    for (std::size_t k = 0; k < span_.extent; ++k)
                                        fold.accumulate(cursor(k));

                                    store(s, fold.value());
                                }
                            },
                            [&](sycl::queue& q2,
                                   const std::vector<sycl::event>& deps2) -> sycl::event
                            {
                                const Reduce::AxisPlan geometry =
                                    Reduce::plan_axis(Device::profile_for(q2),
                                                      span_.total_segments(), span_.extent,
                                                      span_.element_stride == 1);

                                return Reduce::reduce_segments<Accum, Reduce::IndexedValue<T>>(
                                    q2, span_.total_segments(), span_.extent, geometry,
                                    IndexedAxisOpen<T>(in, span_, IndexAlongAxis{}),
                                    IndexedAxisStore<T>(out, span_.out_stride, span_.extent,
                                                        IndexOfWinner{}),
                                    deps2);
                            });
                    }

                private:
                    /// @brief The segment geometry the fold walks.
                    Reduce::AxisSpan span_;

                    /// @brief Where the bound operands hold the input.
                    OperandBinding in_;

                    /// @brief Where the bound operands hold the result.
                    OperandBinding out_;
            };

            /**
             * @brief Records an index fold for the element type of a with_element_type arm.
             * @tparam Accum Reduce::RunningArgMax or Reduce::RunningArgMin.
             * @see modules/operations/README.md
             */
            template<template<typename> class Accum>
            struct ArgAxisArm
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
                /** @brief Receives the handle of the recorded task. */
                TaskHandle& handle;

                /** @brief Records the task for the element type named by the tag. */
                template<typename Tag>
                void operator()(Tag) const
                {
                    using T = typename Tag::type;

                    handle = recorder.record_pair(description, operands, "Axis reduction",
                        ArgAxisTask<Accum, T>(span, read_T, write_R));
                }
            };
        } // namespace Detail

        /**
         * @brief Records the index an arg accumulator elects along one axis of a rank-2 tensor.
         * @tparam Accum Reduce::RunningArgMax or Reduce::RunningArgMin.
         * @param result Rank-1 INT64 tensor with one element per position axis_span_for keeps.
         * @throws std::invalid_argument on an empty t or an operand violation; UnsupportedExecution on a device-only t under ForceReference.
         * @see modules/operations/README.md
         */
        template<template<typename> class Accum>
        TaskHandle execute_arg_axis_reduction(TaskRecorder& recorder, const Tensor& t, int axis,
                                              Tensor& result, const char* name,
                                              SushiRuntime::OperationID op_id)
        {
            require_storage(t, name, "t");
            require_device_dtype(t, name, "t");
            require_storage(result, name, "result");
            require_device_dtype(result, name, "result");
            require_dtype(result, Core::DataType::Int64, name, "result");
            require_domain<Domain::Real>(t.dtype, "Axis reduction", name);
            require_min_elements(t, 1, name, "t");

            const Reduce::AxisSpan span = axis_span_for(t, axis, result, name);

            // Operands are declared by Tensor::region(), not by data(); see modules/operations/MATH_README.md.
            OperandSet operands;
            operands.reads(t).writes(result);
            const OperandBinding read_T = operands.bind(t);
            const OperandBinding write_R = operands.bind(result);

            TaskDescription description;
            description.name = name;
            description.operation = op_id;
            description.shape = ReductionShape{t.num_elements, result.num_elements, t.dtype};

            TaskHandle handle;

            // REAL only: the order the candidates are compared in is the one NaN rule of argmax; see modules/operations/README.md.
            const Detail::ArgAxisArm<Accum> arm{recorder, description, operands, span, read_T,
                                                write_R, handle};
            with_element_type<Domain::Real>(t.dtype, "Axis reduction", name, arm);

            return handle;
        }
    } // namespace Dispatch
} // namespace SushiBLAS
