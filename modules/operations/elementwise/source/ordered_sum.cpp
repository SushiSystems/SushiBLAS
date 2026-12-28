/**************************************************************************/
/* ordered_sum.cpp                                                        */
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
 * @file ordered_sum.cpp
 * @brief Defines ElementwiseOps::ordered_sum, which records one kernel that adds n tensors in index
 *        order.
 * @author Mustafa Garip
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/engine/dispatch.hpp>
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
#include <SushiBLAS/elementwise/ordered_sum_element.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    namespace
    {
        /** @brief Names the operation in the task, the log line and every message. */
        constexpr const char* K_NAME = "math.ew.ordered_sum";

        /** @brief Holds the capacity of the input table a kernel carries by value. */
        constexpr std::size_t K_CAPACITY = Dispatch::Detail::K_ORDERED_SUM_CAPACITY;

        /**
         * @brief Holds the bindings and weights of one recorded sum, before the element type is
         *        known.
         */
        struct SumTable
        {
            /** @brief Holds where each input is bound, in index order. */
            std::array<OperandBinding, K_CAPACITY> inputs{};
            /** @brief Holds the weight of each input as the caller gave it, in index order. */
            std::array<double, K_CAPACITY> weights{};
            /** @brief Holds where the output is bound. */
            OperandBinding output;
            /** @brief Holds the number of inputs. */
            std::size_t input_count = 0;
            /** @brief Holds the number of elements of every tensor. */
            std::size_t element_count = 0;
        };

        /** @brief Runs the sum for element type T over the addresses the runtime bound. */
        template<typename T>
        class SumTask
        {
            public:
                /** @brief Holds the bindings and weights of the sum. */
                explicit SumTask(const SumTable& table) : table_(table)
                {

                }

                /** @brief Runs the element computation of this run once per index. */
                sycl::event operator()(const KernelPairDispatcher& pair,
                                       const std::vector<sycl::event>& deps,
                                       const SushiRuntime::BoundOperands& pointers) const
                {
                    return bind(pointers)(pair, deps);
                }

                /** @brief Launches the element computation over the addresses the run bound. */
                void launch(KernelRun& run) const { bind(run.operands()).launch(run); }

            private:
                /// @brief Names what one index computes.
                using Element = Dispatch::Detail::OrderedSumElement<T>;

                /** @brief Returns the loop over the addresses of one run. */
                [[nodiscard]] Dispatch::Detail::TypedIndexTask<Element>
                bind(const SushiRuntime::BoundOperands& pointers) const
                {
                    Element element{};
                    for (std::size_t k = 0; k < table_.input_count; ++k)
                    {
                        element.inputs[k] = operand_address<const T>(pointers, table_.inputs[k]);
                        element.weights[k] =
                            static_cast<typename Element::Weight>(table_.weights[k]);
                    }
                    element.output = operand_address<T>(pointers, table_.output);
                    element.input_count = table_.input_count;
                    return Dispatch::Detail::TypedIndexTask<Element>(table_.element_count, element);
                }

                /// @brief The bindings, weights and counts of the sum.
                SumTable table_;
        };

        /**
         * @brief Records the task for one concrete element type and returns its handle.
         * @throws UnsupportedExecution under ForceReference when an operand is device-only USM.
         */
        template<typename T>
        TaskHandle record_sum(TaskRecorder& recorder, const TaskDescription& description,
                              const OperandSet& operands, const SumTable& table)
        {
            return recorder.record_kernel(description, operands, "Elementwise operation",
                                          SumTask<T>(table));
        }

        /** @brief Records the sum for the element type a with_element_type arm names. */
        struct RecordArm
        {
            /** @brief Holds the recorder the task goes to. */
            TaskRecorder& recorder;
            /** @brief Holds the name and operation of the task. */
            const TaskDescription& description;
            /** @brief Holds the reads and the write of the task. */
            const OperandSet& operands;
            /** @brief Holds the bindings and weights the kernel carries. */
            const SumTable& table;
            /** @brief Receives the handle of the recorded task. */
            TaskHandle& handle;

            /** @brief Records the task for the element type the tag names. */
            template<typename Tag>
            void operator()(Tag) const
            {
                handle = record_sum<typename Tag::type>(recorder, description, operands, table);
            }
        };
    } // namespace

    TaskHandle ElementwiseOps::ordered_sum(SushiRuntime::span<const Tensor> inputs,
                                           SushiRuntime::span<const double> weights, Tensor& out)
    {
        Dispatch::require_operand(!inputs.empty(), K_NAME, "inputs",
                                  "is empty; a sum needs at least one input");
        Dispatch::require_operand(inputs.size() <= K_CAPACITY, K_NAME, "inputs",
                                  "holds {} tensors; a sum takes at most {}", inputs.size(),
                                  K_CAPACITY);
        Dispatch::require_operand(weights.size() == inputs.size(), K_NAME, "weights",
                                  "holds {} weights for {} inputs", weights.size(), inputs.size());

        const Tensor& first = inputs[0];
        for (std::size_t k = 0; k < inputs.size(); ++k)
        {
            const std::string operand = "inputs[" + std::to_string(k) + "]";
            Dispatch::require_bindable_storage(inputs[k], K_NAME, operand.c_str());
            Dispatch::require_device_dtype(inputs[k], K_NAME, operand.c_str());
            Dispatch::require_contiguous(inputs[k], K_NAME, operand.c_str());
            Dispatch::require_dtype(inputs[k], first.dtype, K_NAME, operand.c_str());
            Dispatch::require_same_shape(inputs[k], first, K_NAME, operand.c_str(), "inputs[0]");
            Dispatch::require_same_layout(inputs[k], first, K_NAME, operand.c_str(), "inputs[0]");
        }

        Dispatch::require_bindable_storage(out, K_NAME, "out");
        Dispatch::require_device_dtype(out, K_NAME, "out");
        Dispatch::require_contiguous(out, K_NAME, "out");
        Dispatch::require_dtype(out, first.dtype, K_NAME, "out");
        Dispatch::require_same_shape(out, first, K_NAME, "out", "inputs[0]");
        Dispatch::require_same_layout(out, first, K_NAME, "out", "inputs[0]");

        if (Core::is_integer_dtype(first.dtype))
        {
            for (std::size_t k = 0; k < weights.size(); ++k)
            {
                const std::string operand = "weights[" + std::to_string(k) + "]";
                Dispatch::require_operand(weights[k] == 1.0, K_NAME, operand.c_str(),
                                          "is {}; an integer sum adds exactly and takes weight 1",
                                          weights[k]);
            }
        }

        if (out.num_elements == 0)
            return TaskHandle();

        for (std::size_t k = 0; k < inputs.size(); ++k)
        {
            const std::string operand = "inputs[" + std::to_string(k) + "]";
            Dispatch::require_operand(!inputs[k].region().overlaps(out.region()), K_NAME,
                                      "out", "overlaps '{}' in memory; the sum cannot run in place",
                                      operand);
        }

        SumTable table;
        OperandSet operands;
        for (std::size_t k = 0; k < inputs.size(); ++k)
        {
            operands.reads(inputs[k]);
            table.inputs[k] = operands.bind(inputs[k]);
            table.weights[k] = weights[k];
        }
        operands.writes(out);
        table.output = operands.bind(out);
        table.input_count = inputs.size();
        table.element_count = static_cast<std::size_t>(out.num_elements);

        TaskDescription description;
        description.name = K_NAME;
        description.operation = "math.ew.ordered_sum"_op;
        description.shape = ElementwiseShape{
            static_cast<int64_t>(inputs.size()) * out.num_elements, first.dtype};

        TaskHandle handle;
        Dispatch::with_element_type<Dispatch::Domain::All>(
            first.dtype, "Elementwise operation", K_NAME,
            RecordArm{recorder_, description, operands, table, handle});
        return handle;
    }
} // namespace SushiBLAS
