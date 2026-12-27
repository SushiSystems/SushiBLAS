/**************************************************************************/
/* spmm.cpp                                                               */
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
 * @file spmm.cpp
 * @brief Defines SparseOps::spmm, which records the sparse-times-dense matrix product task.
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
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/task.hpp>
#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/operands/scratch_lease.hpp>
#include <SushiBLAS/operands/blas_metadata.hpp>
#include <SushiBLAS/operands/argument_check.hpp>
#include <SushiBLAS/operands/matrix_operand.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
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
        constexpr const char* K_OP = "sparse.spmm";

        /**
         * @brief Records the SPMM task of a CSR matrix whose indices have type Index.
         * @tparam Index int32_t or int64_t.
         * @pre The operands have passed the checks of SparseOps::spmm.
         */
        template<typename Index>
        TaskHandle record_spmm(TaskRecorder& recorder, const SparseMatrix& A,
                               const Dispatch::SparseMatrixOperand& a, const Tensor& B,
                               const Dispatch::MatrixOperand& b, Tensor& C,
                               const Dispatch::MatrixOperand& c, Core::Transpose trans,
                               BLASScalar alpha, BLASScalar beta)
        {
            OperandSet operands;
            const OperandBinding read_offsets = operands.bind(A.row_offsets);
            const OperandBinding read_columns = operands.bind(A.column_indices);
            const OperandBinding read_values = operands.bind(A.values);
            const OperandBinding read_B = operands.bind(B);
            const OperandBinding rw_C = operands.bind(C);
            operands.reads(A.row_offsets).reads(A.column_indices).reads(A.values).reads(B);
            if (beta.is_zero())
                operands.writes(C);
            else
                operands.updates(C);

            const std::size_t partial_element_bytes =
                A.row_offsets.storage ? Internal::accumulator_bytes(A.values.dtype) : 0;
            const std::optional<ScratchLender> scratch_lender =
                Internal::blas_scratch_lender(recorder);
            const int64_t result_elements = c.matrix_elements;

            const Internal::BLASMetadata metadata = Internal::BLASMetadata(K_OP, "sparse.spmm"_op)
                                                    .scalar(alpha).scalar(beta).flag(trans)
                                                    .shape(MatrixVectorShape{a.nnz * c.cols,
                                                                             A.values.dtype});

            const Core::Layout layout = c.layout;
            const int64_t rows = a.rows;
            const int64_t cols = a.cols;
            const int64_t nnz = a.nnz;
            const int64_t first_index = a.first_index;
            const int64_t nrhs = c.cols;
            const int64_t ldb = b.leading_dimension;
            const int64_t ldc = c.leading_dimension;

            TaskDescription description = metadata.get();
            Dispatch::state_sparse_row_product_split<Dispatch::SparseMatrixRowProduct, Index>(
                description, operands, A.values.dtype, trans,
                Dispatch::SparseRowOperands{read_offsets, read_columns, read_values, read_B, rw_C},
                Dispatch::SparseRowExtents{rows, cols, nnz, first_index},
                Dispatch::SparseMatrixRowShape{layout, nrhs, ldb, ldc}, alpha, beta);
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
                    auto pB = operand_address<const T>(pointers, read_B);
                    auto pC = operand_address<T>(pointers, rw_C);
                    const T alpha_t = alpha.as<T>();
                    const T beta_t = beta.as<T>();
                    // A transposed product reads a column view; past 32-bit counts, partial sums.
                    const Kernels::SYCL::CscViewLayout columns =
                        Core::is_transposed(trans) && partial_element_bytes > 0
                            ? Kernels::SYCL::csc_view_layout<T>(rows, cols, nnz)
                            : Kernels::SYCL::CscViewLayout{};
                    const std::size_t blocks =
                        Core::is_transposed(trans) && columns.bytes == 0
                            ? Kernels::SYCL::scatter_blocks(dispatcher.profile(), result_elements,
                                                            nnz)
                            : std::size_t{0};
                    const std::size_t scratch_bytes =
                        columns.bytes > 0 ? columns.bytes
                                          : blocks * static_cast<std::size_t>(result_elements) *
                                                partial_element_bytes;
                    const ScratchBuffer scratch =
                        Internal::lease_blas_scratch(scratch_lender, scratch_bytes, dispatcher);
                    auto partials = static_cast<Kernels::Accumulator<T>*>(scratch.data());
                    void* column_scratch = scratch.data();

                    return Internal::return_scratch_after(scratch, dispatcher.run(deps,
                        [=]
                        {
                            Kernels::Reference::spmm<T, Index>(layout, trans, pattern, pv, nrhs,
                                                               alpha_t, pB, ldb, beta_t, pC, ldc);
                        },
                        [=](sycl::queue& q2, const std::vector<sycl::event>& deps2)
                            -> Device::SubmittedEvents
                        {
                            if (columns.bytes > 0)
                                return Kernels::SYCL::spmm_by_columns<T, Index>(
                                    q2, layout, trans, pattern, pv, nrhs, alpha_t, pB, ldb, beta_t,
                                    pC, ldc, column_scratch, columns, deps2);
                            return Kernels::SYCL::spmm<T, Index>(q2, layout, trans, pattern, pv,
                                                                 nrhs, alpha_t, pB, ldb, beta_t,
                                                                 pC, ldc, partials, blocks, deps2);
                        }));
                });
        }
    } // namespace

    TaskHandle SparseOps::spmm(const SparseMatrix& A, const Tensor& B, Tensor& C,
                               Core::Transpose trans, BLASScalar alpha, BLASScalar beta)
    {
        Dispatch::require_flag(trans, K_OP, "trans");
        Dispatch::require_dtype(B, A.values.dtype, K_OP, "B");
        Dispatch::require_dtype(C, A.values.dtype, K_OP, "C");
        Dispatch::require_real_scalar(alpha, A.values.dtype, K_OP, "alpha");
        Dispatch::require_real_scalar(beta, A.values.dtype, K_OP, "beta");

        const Dispatch::SparseMatrixOperand a = Dispatch::describe_sparse_matrix(A, K_OP, "A");
        Dispatch::require_rank(B, 2, K_OP, "B");
        Dispatch::require_rank(C, 2, K_OP, "C");
        const Dispatch::MatrixOperand b = Dispatch::describe_matrix_operand(B, K_OP, "B");
        const Dispatch::MatrixOperand c = Dispatch::describe_matrix_operand(C, K_OP, "C");
        Dispatch::require_same_layout(b, c, K_OP, "B", "C");

        const bool transposed = Core::is_transposed(trans);
        Dispatch::require_matrix_extent(b.rows, transposed ? a.rows : a.cols,
                                        "rows against the columns of op(A)", K_OP, "B");
        Dispatch::require_matrix_extent(c.rows, transposed ? a.cols : a.rows,
                                        "rows against the rows of op(A)", K_OP, "C");
        Dispatch::require_matrix_extent(c.cols, b.cols, "columns against the columns of B", K_OP,
                                        "C");

        if (A.row_offsets.dtype == Core::DataType::Int32)
            return record_spmm<int32_t>(recorder_, A, a, B, b, C, c, trans, alpha, beta);
        return record_spmm<int64_t>(recorder_, A, a, B, b, C, c, trans, alpha, beta);
    }
} // namespace SushiBLAS
