/**************************************************************************/
/* select_rows.cpp                                                        */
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
 * @file select_rows.cpp
 * @brief Defines RowIndexOps::select_rows, which records the index of the rows a mask selects.
 * @author Mustafa Garip
 */

#include <vector>
#include <cstdint>

#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/engine/task.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/index_kernels/index.hpp>

#include <SushiBLAS/gather/gather.hpp>
#include <SushiBLAS/gather/index_operands.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    TaskHandle RowIndexOps::select_rows(const Tensor& mask, Tensor& index, Tensor& count)
    {
        static constexpr const char* NAME = "index.select_rows";

        Gather::require_data_operand(mask, 1, NAME, "mask");
        Gather::require_data_operand(index, 1, NAME, "index");
        Dispatch::require_dtype(index, Core::DataType::Int32, NAME, "index");
        Dispatch::require_storage(count, NAME, "count");
        Dispatch::require_dtype(count, Core::DataType::Int32, NAME, "count");
        Dispatch::require_scalar(count, NAME, "count");
        Gather::require_distinct_elements(index, NAME, "index");
        Gather::require_disjoint(index, mask, NAME, "index", "mask");
        Gather::require_disjoint(count, mask, NAME, "count", "mask");
        Gather::require_disjoint(count, index, NAME, "count", "index");

        const int64_t rows = mask.shape[0];
        const int64_t mask_stride = mask.strides[0];
        const int64_t capacity = index.shape[0];
        const int64_t index_stride = index.strides[0];
        OperandSet operands;
        operands.reads(mask).writes(index).writes(count);
        const OperandBinding bound_mask = operands.bind(mask);
        const OperandBinding bound_index = operands.bind(index);
        const OperandBinding bound_count = operands.bind(count);

        TaskDescription description;
        description.name = NAME;
        description.operation = "index.select_rows"_op;
        description.shape = ElementwiseShape{index.num_elements, index.dtype};
        description.submits_fixed_work = true;

        return Internal::execute_typed_task<Dispatch::Domain::Real>(
            recorder_, description, operands, mask.dtype, "Row index operation",
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps,
                const SushiRuntime::BoundOperands& pointers) -> sycl::event
            {
                using T = decltype(scalar_type);
                const T* selector = operand_address<const T>(pointers, bound_mask);
                int32_t* write_index = operand_address<int32_t>(pointers, bound_index);
                int32_t* write_count = operand_address<int32_t>(pointers, bound_count);

                return dispatcher.run(deps,
                    [=]
                    {
                        Kernels::Reference::select_rows<T>(selector, rows, mask_stride,
                                                           write_index, capacity, index_stride,
                                                           write_count);
                    },
                    [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                    {
                        return Kernels::SYCL::select_rows<T>(q2, selector, rows, mask_stride,
                                                             write_index, capacity, index_stride,
                                                             write_count, deps2);
                    });
            });
    }
} // namespace SushiBLAS
