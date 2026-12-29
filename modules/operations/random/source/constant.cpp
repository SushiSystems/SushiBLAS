/**************************************************************************/
/* constant.cpp                                                           */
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
 * @file constant.cpp
 * @brief Defines RandomOps::constant, which records the constant fill of a tensor.
 * @author Mustafa Garip
 */

#include <vector>
#include <complex>

#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/random_kernels/sycl/constant_transform.hpp>
#include <SushiBLAS/random_kernels/sycl/philox_counter.hpp>

#include <SushiBLAS/random/random_log_category.hpp>
#include <SushiBLAS/random/random.hpp>
#include <SushiBLAS/random/dispatch.hpp>

#include "fill_part.hpp"

namespace SushiBLAS 
{
    using namespace SushiRuntime::Literals;

    namespace
    {
        /**
         * @brief Records the fill of size elements of T with value, on the device or on the host,
         *        at the address the runtime binds for the output, and states its split.
         * @return The handle of the recorded task.
         * @throws UnsupportedExecution under ForceReference when the tensor is device-only USM.
         */
        template<typename T>
        TaskHandle record_fill(TaskRecorder& recorder, TaskDescription description,
                               const OperandSet& operands, const OperandBinding& bound_out,
                               Core::DataType dtype, T value, int64_t size)
        {
            // One value per block, read from no counter: a part writes its elements alone.
            Dispatch::state_fill_split<T>(description, operands, dtype, bound_out,
                                          static_cast<uint64_t>(size), 0, 0,
                                          Kernels::SYCL::Random::ConstantTransform<T>{value});
            return recorder.record_pair(description, operands, "RNG operation",
                [bound_out, value, size](const KernelPairDispatcher& pair,
                                         const std::vector<sycl::event>& deps,
                                         const SushiRuntime::BoundOperands& pointers)
                    -> sycl::event
                {
                    const Dispatch::RandomFill fill(pair, deps);
                    T* const out = operand_address<T>(pointers, bound_out);

                    return Dispatch::fill_blocks(fill, size, out,
                                                 Kernels::SYCL::Random::PhiloxCounter(0, 0),
                                                 Kernels::SYCL::Random::ConstantTransform<T>{value});
                });
        }
    } // namespace

    TaskHandle RandomOps::constant(Tensor& t, double value) 
    {
        auto op_id = "random.constant"_op;
        TaskDescription description;
        description.name = "random.constant";
        description.operation = op_id;
        description.shape = CopyShape{t.dtype};
        description.submits_fixed_work = true;
        description.set_parameter(0, value);

        Dispatch::require_random_dtype(t, Dispatch::Domain::All, Dispatch::Sampling::MovesValues, "random.constant");
        Dispatch::require_bindable_storage(t, "random.constant", "t");
        Dispatch::require_device_dtype(t, "random.constant", "t");
        Dispatch::require_contiguous(t, "random.constant", "t");

        const int64_t size = t.num_elements;

        OperandSet operands;
        operands.writes(t);
        const OperandBinding bound_t = operands.bind(t);

        switch (t.dtype)
        {
            case Core::DataType::Half:
                return record_fill(recorder_, description, operands, bound_t, t.dtype,
                                   static_cast<sycl::half>(value), size);
            case Core::DataType::Float32:
                return record_fill(recorder_, description, operands, bound_t, t.dtype,
                                   static_cast<float>(value), size);
            case Core::DataType::Float64:
                return record_fill(recorder_, description, operands, bound_t, t.dtype, value,
                                   size);
            case Core::DataType::Complex32:
                return record_fill(recorder_, description, operands, bound_t, t.dtype,
                                   std::complex<float>(static_cast<float>(value), 0.0f), size);
            case Core::DataType::Complex64:
                return record_fill(recorder_, description, operands, bound_t, t.dtype,
                                   std::complex<double>(value, 0.0), size);
            // An integer tensor stores the truncated double; see modules/operations/README.md.
            case Core::DataType::Int32:
                return record_fill(recorder_, description, operands, bound_t, t.dtype,
                                   static_cast<int32_t>(value), size);
            case Core::DataType::Int64:
                return record_fill(recorder_, description, operands, bound_t, t.dtype,
                                   static_cast<int64_t>(value), size);
            default:
                SB_THROW_IF(true, "Operation 'random.constant' does not support dtype {}.",
                            Core::to_string(t.dtype));
        }

        return TaskHandle();
    }
} // namespace SushiBLAS
