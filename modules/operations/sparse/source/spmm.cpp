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
#include <complex>
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/sparse_kernels/sparse.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/task.hpp>
#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/operands/scratch_lease.hpp>
#include <SushiBLAS/operands/blas_metadata.hpp>
#include <SushiBLAS/operands/argument_check.hpp>
#include <SushiBLAS/operands/matrix_operand.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/engine/tensor_profile.hpp>
#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/sparse/sparse.hpp>
#include <SushiBLAS/sparse/accumulator_size.hpp>
#include <SushiBLAS/sparse/sparse_matrix_operand.hpp>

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
            operands.reads(A.row_offsets).reads(A.column_indices).reads(A.values).reads(B);
            if (beta.is_zero())
                operands.writes(C);
            else
                operands.updates(C);

            // Only a transposed product keeps partial sums: blocks of them, each as long as C.
            const std::size_t blocks = Core::is_transposed(trans)
                ? Kernels::SYCL::scatter_blocks(Dispatch::profile_of(A.row_offsets),
                                                c.matrix_elements, a.nnz)
                : std::size_t{0};
            const std::size_t partial_bytes = blocks * static_cast<std::size_t>(c.matrix_elements) *
                                              Internal::accumulator_bytes(A.values.dtype);
            const ScratchBuffer scratch =
                Internal::allocate_blas_scratch(recorder, A.row_offsets, partial_bytes, operands);

            const Internal::BLASMetadata metadata = Internal::BLASMetadata(K_OP, "sparse.spmm"_op)
                                                    .scalar(alpha).scalar(beta).flag(trans);

            const Core::Layout layout = c.layout;
            const int64_t rows = a.rows;
            const int64_t cols = a.cols;
            const int64_t nnz = a.nnz;
            const int64_t first_index = a.first_index;
            const int64_t nrhs = c.cols;
            const int64_t ldb = b.leading_dimension;
            const int64_t ldc = c.leading_dimension;
            const void* read_offsets = A.row_offsets.data_or_null();
            const void* read_columns = A.column_indices.data_or_null();
            const void* read_values = A.values.data_or_null();
            const void* read_B = B.data_or_null();
            void* rw_C = C.data_or_null();

            return Internal::execute_typed_task(recorder, metadata.get(), operands, A.values.dtype,
                                                "Sparse operation",
                [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                    const std::vector<sycl::event>& deps) -> Device::SubmittedEvents
                {
                    using T = decltype(scalar_type);
                    const Kernels::CsrPattern<Index> pattern{
                        rows, cols, nnz, first_index, static_cast<const Index*>(read_offsets),
                        static_cast<const Index*>(read_columns)};
                    auto pv = static_cast<const T*>(read_values);
                    auto pB = static_cast<const T*>(read_B);
                    auto pC = static_cast<T*>(rw_C);
                    const T alpha_t = alpha.as<T>();
                    const T beta_t = beta.as<T>();
                    auto partials = static_cast<Kernels::Accumulator<T>*>(scratch.data());

                    return dispatcher.run(deps,
                        [=]
                        {
                            Kernels::Reference::spmm<T, Index>(layout, trans, pattern, pv, nrhs,
                                                               alpha_t, pB, ldb, beta_t, pC, ldc);
                        },
                        [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> Device::SubmittedEvents
                        {
                            return Kernels::SYCL::spmm<T, Index>(q2, layout, trans, pattern, pv,
                                                                 nrhs, alpha_t, pB, ldb, beta_t, pC,
                                                                 ldc, partials, blocks, deps2);
                        });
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
