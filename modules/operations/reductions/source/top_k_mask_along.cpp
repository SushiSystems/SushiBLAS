/**************************************************************************/
/* top_k_mask_along.cpp                                                   */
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
 * @file top_k_mask_along.cpp
 * @brief Defines ReductionOps::top_k_mask_along, which records the mask of the k largest of
 *        each row.
 * @author Mustafa Garip
 */

#include <vector>
#include <cstdint>

#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/engine/task.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/index_kernels/index.hpp>

#include <SushiBLAS/reductions/reductions.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    TaskHandle ReductionOps::top_k_mask_along(const Tensor& t, int64_t k, Tensor& mask)
    {
        static constexpr const char* NAME = "reductions.top_k_mask_along";

        Dispatch::require_rank(t, 2, NAME, "t");
        Dispatch::require_storage(t, NAME, "t");
        Dispatch::require_device_dtype(t, NAME, "t");
        Dispatch::require_storage(mask, NAME, "mask");
        Dispatch::require_dtype(mask, t.dtype, NAME, "mask");
        Dispatch::require_same_shape(mask, t, NAME, "mask", "t");
        Dispatch::require_operand(!mask.region().overlaps(t.region()), NAME, "mask",
                                  "overlaps '{}' in memory", "t");

        const Kernels::MatrixSpan values_span{t.shape[0], t.shape[1], t.strides[0], t.strides[1]};
        const Kernels::MatrixSpan mask_span{mask.shape[0], mask.shape[1], mask.strides[0],
                                            mask.strides[1]};

        OperandSet operands;
        const OperandBinding read_values = operands.bind(t);
        const OperandBinding write_mask = operands.bind(mask);
        operands.reads(t).writes(mask);

        TaskDescription description;
        description.name = NAME;
        description.operation = "reductions.top_k_mask_along"_op;
        description.shape = ElementwiseShape{mask.num_elements, mask.dtype};
        description.submits_fixed_work = true;

        return Internal::execute_typed_task<Dispatch::Domain::Real>(
            recorder_, description, operands, t.dtype, "Top-k mask",
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps,
                const SushiRuntime::BoundOperands& pointers) -> sycl::event
            {
                using T = decltype(scalar_type);
                const auto values = operand_address<const T>(pointers, read_values);
                const auto out = operand_address<T>(pointers, write_mask);

                return dispatcher.run(deps,
                    [=]
                    {
                        Kernels::Reference::top_k_mask<T>(values_span, values, k, mask_span, out);
                    },
                    [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                    {
                        return Kernels::SYCL::top_k_mask<T>(q2, values_span, values, k,
                                                            mask_span, out, deps2);
                    });
            });
    }
} // namespace SushiBLAS
