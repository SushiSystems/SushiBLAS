/**************************************************************************/
/* dispatch.hpp                                                           */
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
 * @file dispatch.hpp
 * @brief Declares the activation executors of the dispatch seam.
 * @author Mustafa Garip
 */

#pragma once

#include <complex>
#include <cstddef>
#include <type_traits>
#include <initializer_list>

#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/task_handle.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/arithmetic/safe_math.hpp>
#include <SushiBLAS/functor_map/map_part.hpp>
#include <SushiBLAS/functor_map/map_task.hpp>
#include <SushiBLAS/functor_map/map_operand.hpp>
#include <SushiBLAS/functor_map/functor_binding.hpp>
#include <SushiBLAS/functor_map/read_binding.hpp>
#include <SushiBLAS/functor_map/scalar_binding.hpp>
#include <SushiBLAS/engine/task_description.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        /**
         * @brief Records an activation's forward pass `t[i] = op(t[i])`, or nothing when t is empty.
         * @tparam Dom Defaults to Domain::Real; a wider domain needs an op_func well-formed for it.
         * @param op_func Callable `(auto x) -> auto`, or a bind_scalars or bind_reads bundle of one.
         * @throws std::invalid_argument on an operand or declared-read violation, or too many params.
         * @throws UnsupportedExecution on a device-only tensor under ForceReference, or a dtype a tensor's device cannot compute in.
         * @see modules/operations/MATH_README.md
         */
        template<Domain Dom = Domain::Real, typename Func, typename Param = double>
        TaskHandle execute_nonlinear_forward(TaskRecorder& recorder, Tensor& t, const char* name,
                                             SushiRuntime::OperationID op_id, Func&& op_func,
                                             std::initializer_list<Param> params = {})
        {
            static_assert(
                !Detail::IsWriteBound<std::decay_t<Func>>::value,
                "execute_nonlinear_forward takes no bind_writes bundle: its output is the "
                "write it declares; a functor that writes more records "
                "through IndexOps::for_each.");
            Detail::require_map_storage(t, name, "t");
            require_device_dtype(t, name, "t");
            require_contiguous(t, name, "t");
            require_domain<Dom>(t.dtype, "Nonlinear operation", name);
            Detail::require_declared_reads(op_func, t.dtype, name);

            if (t.num_elements == 0)
                return TaskHandle();

            OperandSet operands;
            operands.updates(t);
            const Detail::MapOperand operand = Detail::map_operand(operands, t);
            const auto op = Detail::declare_functor(op_func, operands, name);

            TaskDescription description;
            description.name = name;
            description.operation = op_id;
            description.shape = ElementwiseShape{t.num_elements, t.dtype};
            set_task_params(description, params, name);

            return recorder.record_kernel(description, operands, "Nonlinear operation",
                Detail::make_operand_map_task<Dom>(description, t.dtype, "Nonlinear operation",
                                                   name,
                                                   static_cast<std::size_t>(t.num_elements),
                                                   operand, op, operand));
        }

        /**
         * @brief Records an activation's backward pass `dx[i] = op(dy[i], x[i])`, or nothing when dx is empty.
         * @param x The saved forward input or output the derivative is taken against.
         * @param op_func Callable `(auto dy, auto x) -> auto`, or a bind_scalars or bind_reads bundle of one.
         * @throws std::invalid_argument on an operand or declared-read violation, or too many params.
         * @throws UnsupportedExecution on a device-only tensor under ForceReference, or a dtype a tensor's device cannot compute in.
         * @see modules/operations/MATH_README.md
         */
        template<Domain Dom = Domain::Real, typename Func, typename Param = double>
        TaskHandle execute_nonlinear_backward(TaskRecorder& recorder, const Tensor& dy,
                                              const Tensor& x, Tensor& dx, const char* name,
                                              SushiRuntime::OperationID op_id, Func&& op_func,
                                              std::initializer_list<Param> params = {})
        {
            static_assert(
                !Detail::IsWriteBound<std::decay_t<Func>>::value,
                "execute_nonlinear_backward takes no bind_writes bundle: its output is the "
                "write it declares; a functor that writes more records "
                "through IndexOps::for_each.");
            Detail::require_map_storage(dy, name, "dy");
            require_device_dtype(dy, name, "dy");
            Detail::require_map_storage(x, name, "x");
            require_device_dtype(x, name, "x");
            Detail::require_map_storage(dx, name, "dx");
            require_device_dtype(dx, name, "dx");
            require_contiguous(dy, name, "dy");
            require_contiguous(x, name, "x");
            require_contiguous(dx, name, "dx");
            require_same_shape(dy, x, name, "dy", "x");
            require_same_layout(dy, x, name, "dy", "x");
            require_same_shape(dy, dx, name, "dy", "dx");
            require_same_layout(dy, dx, name, "dy", "dx");
            require_dtype(x, dy.dtype, name, "x");
            require_dtype(dx, dy.dtype, name, "dx");

            require_domain<Dom>(x.dtype, "Nonlinear operation", name);
            Detail::require_declared_reads(op_func, x.dtype, name);

            if (dx.num_elements == 0)
                return TaskHandle();

            OperandSet operands;
            operands.reads(dy).reads(x).writes(dx);
            const Detail::MapOperand operand_dy = Detail::map_operand(operands, dy);
            const Detail::MapOperand operand_x = Detail::map_operand(operands, x);
            const Detail::MapOperand operand_dx = Detail::map_operand(operands, dx);
            const auto op = Detail::declare_functor(op_func, operands, name);

            TaskDescription description;
            description.name = name;
            description.operation = op_id;
            description.shape = ElementwiseShape{dx.num_elements, x.dtype};
            set_task_params(description, params, name);

            return recorder.record_kernel(description, operands, "Nonlinear operation",
                Detail::make_operand_map_task<Dom>(description, x.dtype, "Nonlinear operation",
                                                   name,
                                                   static_cast<std::size_t>(x.num_elements),
                                                   operand_dx, op, operand_dy, operand_x));
        }

    } // namespace Dispatch
} // namespace SushiBLAS
