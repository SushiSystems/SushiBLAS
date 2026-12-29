/**************************************************************************/
/* scalar_reduction.hpp                                                   */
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
 * @file scalar_reduction.hpp
 * @brief Declares execute_scalar_reduction and the three executors that name its result policies.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <utility>
#include <type_traits>

#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/task_handle.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/operands/shared_fold.hpp>

#include <SushiBLAS/reductions/count_result.hpp>
#include <SushiBLAS/reductions/index_result.hpp>
#include <SushiBLAS/reductions/value_result.hpp>
#include <SushiBLAS/reductions/reduction_task.hpp>
#include <SushiBLAS/reductions/reduction_lender.hpp>
#include <SushiBLAS/reductions/planned_partials.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        namespace Detail
        {
            /**
             * @brief Records a whole-tensor reduction for the element type of a with_element_type arm.
             * @tparam Result ValueResult, IndexResult, CountResult or CountInInputDtype.
             * @tparam Dispatcher The two-path dispatcher execute_scalar_reduction was given.
             * @see modules/operations/reductions/README.md
             */
            template<typename Result, typename Dispatcher>
            struct ScalarReductionArm
            {
                /** @brief Holds the recorder the task is recorded through. */
                TaskRecorder& recorder;
                /** @brief Holds the metadata the task is recorded with. */
                const TaskDescription& description;
                /** @brief Holds the operands the task declares. */
                const OperandSet& operands;
                /** @brief Holds the dispatcher the task body calls. */
                const Dispatcher& dispatch;
                /** @brief Holds the element count of the input. */
                int64_t size;
                /** @brief Holds where the bound operands hold the input. */
                OperandBinding read_T;
                /** @brief Holds where the bound operands hold the result. */
                OperandBinding write_R;
                /** @brief Holds the lender the body leases the partials through. */
                const std::optional<ScratchLender>& lender;
                /** @brief Holds the partials the fold stages, per device Profile. */
                PlannedPartials partials;
                /** @brief Receives the handle of the recorded task. */
                TaskHandle& handle;

                /** @brief Records the task for the element type named by the tag. */
                template<typename Tag>
                void operator()(Tag) const
                {
                    using T = typename Tag::type;
                    using P = typename Result::template Partial<T>;
                    using Out = typename Result::template Out<T>;

                    // On a sharing engine the task states the shared fold beside its whole run.
                    TaskDescription stated = description;
                    OperandSet declared = operands;
                    state_shared_fold<T, P, Out>(recorder, stated, declared, dispatch, size,
                                                 std::array<LeafFoldInput, 1>{{LeafFoldInput{read_T, 1}}}, write_R);

                    handle = recorder.record_pair(stated, declared, "Reduction",
                        ReductionTask<T, P, Out, Dispatcher>(read_T, write_R, size, lender,
                                                             partials, dispatch));
                }
            };
        } // namespace Detail

        /**
         * @brief Records a whole-tensor reduction to a scalar result tensor; Result, one of ValueResult, IndexResult, CountResult or CountInInputDtype, names what differs.
         * @param result Must hold one element of Result::result_dtype(t.dtype).
         * @param dispatch Has the two paths Detail::ReductionTask names; its SYCL path must call `depends_on(deps)`.
         * @param scratch_elements The partials the body leases on the device of its queue.
         * @throws std::invalid_argument on an operand violation; UnsupportedExecution on a device-only tensor under ForceReference or a dtype a tensor's device cannot compute in.
         * @see modules/operations/reductions/README.md
         */
        template<typename Result, typename Dispatcher>
        TaskHandle execute_scalar_reduction(TaskRecorder& recorder, const Tensor& t,
                                            Tensor& result, const char* name,
                                            SushiRuntime::OperationID op_id,
                                            Dispatcher&& dispatch,
                                            PlannedPartials scratch_elements = {})
        {
            require_storage(t, name, "t");
            require_device_dtype(t, name, "t");
            require_storage(result, name, "result");
            require_device_dtype(result, name, "result");
            require_contiguous(t, name, "t");
            require_scalar(result, name, "result");
            require_dtype(result, Result::result_dtype(t.dtype), name, "result");
            require_domain<Result::K_DOMAIN>(t.dtype, "Reduction", name);
            if (Result::K_MIN_ELEMENTS > 0)
                require_min_elements(t, Result::K_MIN_ELEMENTS, name, "t");

            const int64_t size = t.num_elements;

            // Operands are declared by Tensor::region(), not by data(); see modules/operations/MATH_README.md.
            OperandSet operands;
            operands.reads(t).writes(result);
            const OperandBinding read_T = operands.bind(t);
            const OperandBinding write_R = operands.bind(result);
            recorder.require_host_reachable(operands, "Reduction", name);

            // The partials are leased at submit from the device of the body's queue.
            const std::optional<ScratchLender> lender = reduction_lender(recorder);

            TaskDescription description;
            description.name = name;
            description.operation = op_id;
            description.shape = ReductionShape{size, 1, t.dtype};
            description.submits_fixed_work = ScratchLender::K_KEEPS_RECORDED_LEASES;

            TaskHandle handle;

            const Detail::ScalarReductionArm<Result, std::decay_t<Dispatcher>> arm{
                recorder, description, operands, dispatch, size, read_T, write_R, lender,
                scratch_elements, handle};
            with_element_type<Result::K_DOMAIN>(t.dtype, "Reduction", name, arm);

            return handle;
        }

        /**
         * @brief Records a whole-tensor reduction whose result shares t's dtype.
         * @throws std::invalid_argument as execute_scalar_reduction does.
         * @see modules/operations/MATH_README.md
         */
        template<typename Dispatcher>
        TaskHandle execute_reduction(TaskRecorder& recorder, const Tensor& t, Tensor& result,
                                     const char* name, SushiRuntime::OperationID op_id,
                                     Dispatcher&& dispatch, PlannedPartials scratch_elements = {})
        {
            return execute_scalar_reduction<ValueResult>(recorder, t, result, name, op_id,
                                                         std::forward<Dispatcher>(dispatch),
                                                         scratch_elements);
        }

        /**
         * @brief Records a whole-tensor reduction whose result is an index in an INT64 scalar.
         * @throws std::invalid_argument as execute_scalar_reduction does, and on an empty t.
         * @see modules/operations/MATH_README.md
         */
        template<typename Dispatcher>
        TaskHandle execute_index_reduction(TaskRecorder& recorder, const Tensor& t, Tensor& result,
                                           const char* name, SushiRuntime::OperationID op_id,
                                           Dispatcher&& dispatch,
                                           PlannedPartials scratch_elements = {})
        {
            return execute_scalar_reduction<IndexResult>(recorder, t, result, name, op_id,
                                                         std::forward<Dispatcher>(dispatch),
                                                         scratch_elements);
        }

        /**
         * @brief Records a whole-tensor reduction that counts elements into an INT64 scalar.
         * @throws std::invalid_argument as execute_scalar_reduction does.
         * @see modules/operations/MATH_README.md
         */
        template<typename Dispatcher>
        TaskHandle execute_counting_reduction(TaskRecorder& recorder, const Tensor& t,
                                              Tensor& result, const char* name,
                                              SushiRuntime::OperationID op_id,
                                              Dispatcher&& dispatch,
                                              PlannedPartials scratch_elements = {})
        {
            return execute_scalar_reduction<CountResult>(recorder, t, result, name, op_id,
                                                         std::forward<Dispatcher>(dispatch),
                                                         scratch_elements);
        }
    } // namespace Dispatch
} // namespace SushiBLAS
