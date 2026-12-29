/**************************************************************************/
/* sctr.cpp                                                               */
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
 * @file sctr.cpp
 * @brief Defines SparseOps::sctr, which records the sparse scatter task.
 * @author Mustafa Garip
 */

#include <vector>
#include <complex>
#include <cstdint>

#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/sparse_kernels/sparse.hpp>
#include <SushiBLAS/engine/task.hpp>
#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/operands/blas_metadata.hpp>
#include <SushiBLAS/operands/vector_operand.hpp>

#include <SushiBLAS/sparse/sparse.hpp>
#include <SushiBLAS/sparse/sparse_vector_operand.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    namespace
    {
        /** @brief Names the operation in its messages and in its task. */
        constexpr const char* K_OP = "sparse.sctr";

        /**
         * @brief Records the scatter task of a sparse vector whose positions have type Index.
         * @tparam Index int32_t or int64_t.
         * @pre The operands have passed the checks of SparseOps::sctr.
         */
        template<typename Index>
        TaskHandle record_sctr(TaskRecorder& recorder, const SparseVector& x,
                               const Dispatch::SparseVectorOperand& sx, Tensor& y, int64_t incy)
        {
            // y is declared read too: the elements outside x's positions keep their values.
            OperandSet operands;
            const OperandBinding read_indices = operands.bind(x.indices);
            const OperandBinding read_x = operands.bind(x.values);
            const OperandBinding rw_y = operands.bind(y);
            operands.reads(x.indices).reads(x.values).updates(y, sx.nnz);

            const Internal::BLASMetadata metadata = Internal::BLASMetadata(K_OP, "sparse.sctr"_op)
                                                        .shape(CopyShape{y.dtype})
                                                        .fixed_work(true);

            const int64_t count = sx.nnz;
            const int64_t extent = sx.size;
            const int64_t first_index = sx.first_index;

            return Internal::execute_typed_task<Dispatch::Domain::All>(
                recorder, metadata.get(), operands, x.values.dtype, "Sparse operation",
                [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                    const std::vector<sycl::event>& deps,
                    const SushiRuntime::BoundOperands& pointers) -> sycl::event
                {
                    using T = decltype(scalar_type);
                    const Kernels::IndexList<Index> positions{
                        count, extent, first_index,
                        operand_address<const Index>(pointers, read_indices)};
                    auto px = operand_address<const T>(pointers, read_x);
                    auto py = operand_address<T>(pointers, rw_y);

                    return dispatcher.run(deps,
                        [=]
                        {
                            Kernels::Reference::sctr<T, Index>(px, positions, py, incy);
                        },
                        [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                        {
                            return Kernels::SYCL::sctr<T, Index>(q2, px, positions, py, incy,
                                                                 deps2);
                        });
                });
        }
    } // namespace

    TaskHandle SparseOps::sctr(const SparseVector& x, Tensor& y)
    {
        Dispatch::require_dtype(y, x.values.dtype, K_OP, "y");

        const Dispatch::SparseVectorOperand sx = Dispatch::describe_sparse_vector(x, K_OP, "x");
        const Dispatch::VectorOperand vy = Dispatch::describe_vector_operand(y, K_OP, "y");
        Dispatch::require_vector_length(vy, sx.size, "the size of x", K_OP, "y");

        if (x.indices.dtype == Core::DataType::Int32)
            return record_sctr<int32_t>(recorder_, x, sx, y, vy.increment);
        return record_sctr<int64_t>(recorder_, x, sx, y, vy.increment);
    }
} // namespace SushiBLAS
