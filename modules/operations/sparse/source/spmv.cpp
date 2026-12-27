/**************************************************************************/
/* spmv.cpp                                                               */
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
 * @file spmv.cpp
 * @brief Defines SparseOps::spmv, which records the sparse matrix-vector product task.
 * @author Mustafa Garip
 */

#include <vector>
#include <optional>
#include <complex>
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/sparse_kernels/sparse.hpp>
#include <SushiBLAS/engine/task.hpp>
#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/operands/scratch_lease.hpp>
#include <SushiBLAS/operands/blas_metadata.hpp>
#include <SushiBLAS/operands/argument_check.hpp>
#include <SushiBLAS/operands/vector_operand.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/sparse/sparse.hpp>
#include <SushiBLAS/sparse/accumulator_size.hpp>
#include <SushiBLAS/sparse/sparse_matrix_operand.hpp>

#include "sparse_row_product_part.hpp"

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    namespace
    {
        /** @brief Names the operation in its messages and in its task. */
        constexpr const char* K_OP = "sparse.spmv";

        /**
         * @brief Records the SPMV task of a CSR matrix whose indices have type Index.
         * @tparam Index int32_t or int64_t.
         * @pre The operands have passed the checks of SparseOps::spmv.
         */
        template<typename Index>
        TaskHandle record_spmv(TaskRecorder& recorder, const SparseMatrix& A,
                               const Dispatch::SparseMatrixOperand& a, const Tensor& x,
                               int64_t incx, Tensor& y, int64_t incy, Core::Transpose trans,
                               BLASScalar alpha, BLASScalar beta)
        {
            OperandSet operands;
            const OperandBinding read_offsets = operands.bind(A.row_offsets);
            const OperandBinding read_columns = operands.bind(A.column_indices);
            const OperandBinding read_values = operands.bind(A.values);
            const OperandBinding read_x = operands.bind(x);
            const OperandBinding rw_y = operands.bind(y);
            operands.reads(A.row_offsets).reads(A.column_indices).reads(A.values).reads(x);
            if (beta.is_zero())
                operands.writes(y);
            else
                operands.updates(y);

            const std::size_t partial_element_bytes =
                A.row_offsets.storage ? Internal::accumulator_bytes(A.values.dtype) : 0;
            const std::optional<ScratchLender> scratch_lender =
                Internal::blas_scratch_lender(recorder);

            const Internal::BLASMetadata metadata = Internal::BLASMetadata(K_OP, "sparse.spmv"_op)
                                                    .scalar(alpha).scalar(beta).flag(trans)
                                                    .shape(MatrixVectorShape{a.nnz,
                                                                             A.values.dtype});

            const int64_t rows = a.rows;
            const int64_t cols = a.cols;
            const int64_t nnz = a.nnz;
            const int64_t first_index = a.first_index;

            TaskDescription description = metadata.get();
            Dispatch::state_sparse_row_product_split<Dispatch::SparseVectorRowProduct, Index>(
                description, operands, A.values.dtype, trans,
                Dispatch::SparseRowOperands{read_offsets, read_columns, read_values, read_x, rw_y},
                Dispatch::SparseRowExtents{rows, cols, nnz, first_index},
                Dispatch::SparseVectorRowShape{incx, incy}, alpha, beta);
            return Internal::execute_typed_task(recorder, description, operands, A.values.dtype,
                                                "Sparse operation",
                [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                    const std::vector<sycl::event>& deps,
                    const SushiRuntime::BoundOperands& pointers) -> Device::SubmittedEvents
                {
                    using T = decltype(scalar_type);
                    const Kernels::CsrPattern<Index> pattern{
                        rows, cols, nnz, first_index,
                        operand_address<const Index>(pointers, read_offsets),
                        operand_address<const Index>(pointers, read_columns)};
                    auto pv = operand_address<const T>(pointers, read_values);
                    auto px = operand_address<const T>(pointers, read_x);
                    auto py = operand_address<T>(pointers, rw_y);
                    const T alpha_t = alpha.as<T>();
                    const T beta_t = beta.as<T>();
                    // A transposed product reads a column view; past 32-bit counts, partial sums.
                    const Kernels::SYCL::CscViewLayout columns =
                        Core::is_transposed(trans) && partial_element_bytes > 0
                            ? Kernels::SYCL::csc_view_layout<T>(rows, cols, nnz)
                            : Kernels::SYCL::CscViewLayout{};
                    const std::size_t blocks =
                        Core::is_transposed(trans) && columns.bytes == 0
                            ? Kernels::SYCL::scatter_blocks(dispatcher.profile(), cols, nnz)
                            : std::size_t{0};
                    const std::size_t scratch_bytes =
                        columns.bytes > 0
                            ? columns.bytes
                            : blocks * static_cast<std::size_t>(cols) * partial_element_bytes;
                    const ScratchBuffer scratch =
                        Internal::lease_blas_scratch(scratch_lender, scratch_bytes, dispatcher);
                    auto partials = static_cast<Kernels::Accumulator<T>*>(scratch.data());
                    void* column_scratch = scratch.data();

                    return Internal::return_scratch_after(scratch, dispatcher.run(deps,
                        [=]
                        {
                            Kernels::Reference::spmv<T, Index>(trans, pattern, pv, alpha_t, px,
                                                               incx, beta_t, py, incy);
                        },
                        [=](sycl::queue& q2, const std::vector<sycl::event>& deps2)
                            -> Device::SubmittedEvents
                        {
                            if (columns.bytes > 0)
                                return Kernels::SYCL::spmv_by_columns<T, Index>(
                                    q2, trans, pattern, pv, alpha_t, px, incx, beta_t, py, incy,
                                    column_scratch, columns, deps2);
                            return Kernels::SYCL::spmv<T, Index>(q2, trans, pattern, pv, alpha_t,
                                                                 px, incx, beta_t, py, incy,
                                                                 partials, blocks, deps2);
                        }));
                });
        }
    } // namespace

    TaskHandle SparseOps::spmv(const SparseMatrix& A, const Tensor& x, Tensor& y,
                               Core::Transpose trans, BLASScalar alpha, BLASScalar beta)
    {
        Dispatch::require_flag(trans, K_OP, "trans");
        Dispatch::require_dtype(x, A.values.dtype, K_OP, "x");
        Dispatch::require_dtype(y, A.values.dtype, K_OP, "y");
        Dispatch::require_real_scalar(alpha, A.values.dtype, K_OP, "alpha");
        Dispatch::require_real_scalar(beta, A.values.dtype, K_OP, "beta");

        const Dispatch::SparseMatrixOperand a = Dispatch::describe_sparse_matrix(A, K_OP, "A");
        const Dispatch::VectorOperand vx = Dispatch::describe_vector_operand(x, K_OP, "x");
        const Dispatch::VectorOperand vy = Dispatch::describe_vector_operand(y, K_OP, "y");

        const bool transposed = Core::is_transposed(trans);
        Dispatch::require_vector_length(vx, transposed ? a.rows : a.cols, "the columns of op(A)",
                                        K_OP, "x");
        Dispatch::require_vector_length(vy, transposed ? a.cols : a.rows, "the rows of op(A)",
                                        K_OP, "y");

        if (A.row_offsets.dtype == Core::DataType::Int32)
            return record_spmv<int32_t>(recorder_, A, a, x, vx.increment, y, vy.increment, trans,
                                        alpha, beta);
        return record_spmv<int64_t>(recorder_, A, a, x, vx.increment, y, vy.increment, trans,
                                    alpha, beta);
    }
} // namespace SushiBLAS
