/**************************************************************************/
/* convert.cpp                                                            */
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
 * @file convert.cpp
 * @brief Defines ElementwiseOps::convert, which records the dtype-converting copy between real
 * tensors.
 * @author Mustafa Garip
 */

#include <vector>
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>
#include <SushiRuntime/region/buffer_region.hpp>
#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/engine/kernel_run.hpp>
#include <SushiBLAS/engine/task_handle.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/functor_map/index_task.hpp>

#include <SushiBLAS/elementwise/elementwise_log_category.hpp>
#include <SushiBLAS/elementwise/elementwise.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    namespace
    {
        /** @brief The op's name, used for the task, the log line and every message. */
        constexpr const char* K_NAME = "math.ew.convert";

        /** @brief Converts element i of a source array into a destination array of another type. */
        template<typename Src, typename Dst>
        struct ConvertElement
        {
            /** @brief Holds the source's first element. */
            const Src* source;
            /** @brief Holds the destination's first element. */
            Dst* destination;

            /** @brief Writes element i; static_cast rounds to nearest even, see modules/operations/README.md. */
            void operator()(std::size_t i) const
            {
                destination[i] = static_cast<Dst>(source[i]);
            }
        };

        /** @brief Runs the converting copy over the source and destination the task bound. */
        template<typename Src, typename Dst>
        class ConvertTask
        {
            public:
                /** @brief Holds the element count and where the two operands are bound. */
                ConvertTask(std::size_t count, const OperandBinding& source,
                            const OperandBinding& destination)
                    : count_(count), source_(source), destination_(destination)
                {

                }

                /** @brief Runs the copy over the addresses the runtime bound for this run. */
                sycl::event operator()(const KernelPairDispatcher& pair,
                                       const std::vector<sycl::event>& deps,
                                       const SushiRuntime::BoundOperands& pointers) const
                {
                    return bind(pointers)(pair, deps);
                }

                /** @brief Launches the copy over the addresses the run bound on its device. */
                void launch(KernelRun& run) const { bind(run.operands()).launch(run); }

            private:
                /**
                 * @brief Names the index loop, since Launch::map needs one element type.
                 * @see modules/operations/README.md
                 */
                using CopyLoop = Dispatch::Detail::TypedIndexTask<ConvertElement<Src, Dst>>;

                /** @brief Returns the loop over the addresses of one run. */
                [[nodiscard]] CopyLoop bind(const SushiRuntime::BoundOperands& pointers) const
                {
                    return CopyLoop(count_, ConvertElement<Src, Dst>{
                                                operand_address<const Src>(pointers, source_),
                                                operand_address<Dst>(pointers, destination_)});
                }

                /// @brief The element count.
                std::size_t count_;

                /// @brief Where the source is bound.
                OperandBinding source_;

                /// @brief Where the destination is bound.
                OperandBinding destination_;
        };

        /**
         * @brief Records the task for one concrete (source, destination) type pair.
         * @param operands Must declare and bind the source as read and the destination as written.
         * @return The handle of the recorded task.
         * @throws UnsupportedExecution under ForceReference when an operand is device-only USM.
         * @see modules/operations/README.md
         */
        template<typename Src, typename Dst>
        TaskHandle record_convert(TaskRecorder& recorder,
                                  const TaskDescription& description,
                                  const OperandSet& operands, const OperandBinding& source,
                                  const OperandBinding& destination, int64_t n)
        {
            return recorder.record_kernel(description, operands, "Elementwise operation",
                                          ConvertTask<Src, Dst>(static_cast<std::size_t>(n), source,
                                                                destination));
        }

        /**
         * @brief Selects the destination type at runtime for a fixed source type.
         * @return The handle of the recorded task.
         * @throws std::runtime_error if @p dst_dtype is outside `Domain::Real`.
         * @throws UnsupportedExecution under ForceReference when an operand is device-only USM.
         * @see modules/operations/README.md
         */
        template<typename Src>
        TaskHandle dispatch_destination(Core::DataType dst_dtype, TaskRecorder& recorder,
                                        const TaskDescription& description,
                                        const OperandSet& operands, const OperandBinding& source,
                                        const OperandBinding& destination, int64_t n)
        {
            switch (dst_dtype)
            {
                case Core::DataType::Half:
                    return record_convert<Src, sycl::half>(recorder, description, operands,
                                                           source, destination, n);
                case Core::DataType::Float32:
                    return record_convert<Src, float>(recorder, description, operands,
                                                      source, destination, n);
                case Core::DataType::Float64:
                    return record_convert<Src, double>(recorder, description, operands,
                                                       source, destination, n);
                default:
                    break;
            }

            // Unreachable after the caller's dtype check, and it still throws; see modules/operations/README.md.
            SB_THROW_IF(true, "Elementwise operation '{}' does not support destination dtype {}.",
                        K_NAME, Core::to_string(dst_dtype));
            return TaskHandle();
        }
    } // namespace

    TaskHandle ElementwiseOps::convert(const Tensor& src, Tensor& dst)
    {
        Dispatch::require_operand(Core::is_real_dtype(src.dtype), K_NAME, "src",
                                  "has dtype {}; convert reads HALF, FLOAT32 or FLOAT64",
                                  Core::to_string(src.dtype));
        Dispatch::require_operand(Core::is_real_dtype(dst.dtype), K_NAME, "dst",
                                  "has dtype {}; convert writes HALF, FLOAT32 or FLOAT64",
                                  Core::to_string(dst.dtype));

        Dispatch::require_bindable_storage(src, K_NAME, "src");
        Dispatch::require_device_dtype(src, K_NAME, "src");
        Dispatch::require_bindable_storage(dst, K_NAME, "dst");
        Dispatch::require_device_dtype(dst, K_NAME, "dst");
        Dispatch::require_contiguous(src, K_NAME, "src");
        Dispatch::require_contiguous(dst, K_NAME, "dst");
        Dispatch::require_same_shape(src, dst, K_NAME, "src", "dst");
        Dispatch::require_same_layout(src, dst, K_NAME, "src", "dst");

        if (dst.num_elements == 0)
            return TaskHandle();

        // Overlapping operands race between work-items, so they are refused; see modules/operations/README.md.
        Dispatch::require_operand(!src.region().overlaps(dst.region()), K_NAME, "dst",
                                  "overlaps the source in memory; a converting copy between "
                                  "{}-byte and {}-byte elements cannot run in place",
                                  Core::bytes_per_element(src.dtype),
                                  Core::bytes_per_element(dst.dtype));

        const int64_t n = src.num_elements;

        OperandSet operands;
        operands.reads(src).writes(dst);
        const OperandBinding source = operands.bind(src);
        const OperandBinding destination = operands.bind(dst);

        TaskDescription description;
        description.name = K_NAME;
        description.operation = "math.ew.convert"_op;
        description.shape = CopyShape{src.dtype};

        // The outer switch picks the source type; see modules/operations/README.md.
        switch (src.dtype)
        {
            case Core::DataType::Half:
                return dispatch_destination<sycl::half>(dst.dtype, recorder_, description, operands,
                                                        source, destination, n);
            case Core::DataType::Float32:
                return dispatch_destination<float>(dst.dtype, recorder_, description, operands,
                                                   source, destination, n);
            case Core::DataType::Float64:
                return dispatch_destination<double>(dst.dtype, recorder_, description, operands,
                                                    source, destination, n);
            default:
                break;
        }

        SB_THROW_IF(true, "Elementwise operation '{}' does not support source dtype {}.",
                    K_NAME, Core::to_string(src.dtype));
        return TaskHandle();
    }
} // namespace SushiBLAS
