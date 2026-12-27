/**************************************************************************/
/* sptrsv.cpp                                                             */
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
 * @file sptrsv.cpp
 * @brief Defines SparseOps::sptrsv, which records the sparse triangular solve task.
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
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/operands/scratch_lease.hpp>
#include <SushiBLAS/operands/blas_metadata.hpp>
#include <SushiBLAS/operands/argument_check.hpp>
#include <SushiBLAS/operands/vector_operand.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>

#include <SushiBLAS/sparse/sparse.hpp>
#include <SushiBLAS/sparse/sparse_matrix_operand.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    namespace
    {
        /** @brief Names the operation in its messages and in its task. */
        constexpr const char* K_OP = "sparse.sptrsv";

        /**
         * @brief Records the SPTRSV task of a CSR matrix whose indices have type Index.
         * @tparam Index int32_t or int64_t.
         * @pre The operands have passed the checks of SparseOps::sptrsv.
         */
        template<typename Index>
        TaskHandle record_sptrsv(TaskRecorder& recorder, const SparseMatrix& A,
                                 const Dispatch::SparseMatrixOperand& a, Tensor& b,
                                 Core::Uplo uplo, Core::Transpose trans, Core::Diag diag)
        {
            OperandSet operands;
            const OperandBinding read_offsets = operands.bind(A.row_offsets);
            const OperandBinding read_columns = operands.bind(A.column_indices);
            const OperandBinding read_values = operands.bind(A.values);
            const OperandBinding rw_b = operands.bind(b);
            operands.reads(A.row_offsets).reads(A.column_indices).reads(A.values).updates(b);

            const bool stored = A.row_offsets.storage != nullptr;
            const std::size_t work_bytes =
                stored ? Internal::running_solution_bytes(A.values.dtype) *
                             static_cast<std::size_t>(a.rows)
                       : 0;
            const std::optional<ScratchLender> work_lender =
                Internal::blas_scratch_lender(recorder);

            const Internal::BLASMetadata metadata =
                Internal::BLASMetadata(K_OP, "sparse.sptrsv"_op).flag(uplo).flag(trans).flag(diag)
                    .shape(MatrixVectorShape{a.nnz, A.values.dtype});

            const int64_t rows = a.rows;
            const int64_t cols = a.cols;
            const int64_t nnz = a.nnz;
            const int64_t first_index = a.first_index;

            return Internal::execute_typed_task(recorder, metadata.get(), operands, A.values.dtype,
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
                    auto pb = operand_address<T>(pointers, rw_b);

                    // A transposed solve sweeps a column view, which follows the wide solution.
                    const Kernels::SYCL::SptrsvSweepPlan sweep = Kernels::SYCL::plan_sptrsv_sweep(
                        dispatcher.profile(), rows, sizeof(Kernels::Accumulator<T>));
                    const Kernels::SYCL::CscViewLayout columns =
                        stored && Core::is_transposed(trans) && rows > 1 && sweep.runs()
                            ? Kernels::SYCL::csc_view_layout<T>(rows, cols, nnz)
                            : Kernels::SYCL::CscViewLayout{};
                    const std::size_t view_offset = Kernels::SYCL::csc_aligned(work_bytes);
                    const ScratchBuffer work = Internal::lease_blas_scratch(
                        work_lender,
                        columns.bytes > 0 ? view_offset + columns.bytes : work_bytes, dispatcher);
                    auto wide = static_cast<Kernels::Accumulator<T>*>(work.data());
                    auto* const start = static_cast<std::byte*>(work.data());
                    return Internal::return_scratch_after(work, dispatcher.run(deps,
                        [=]
                        {
                            Kernels::Reference::sptrsv<T, Index>(uplo, trans, diag, pattern, pv,
                                                                 pb);
                        },
                        [=](sycl::queue& q2, const std::vector<sycl::event>& deps2)
                            -> Device::SubmittedEvents
                        {
                            if (columns.bytes > 0)
                                return Kernels::SYCL::sptrsv_by_columns<T, Index>(
                                    q2, sweep, uplo, trans, diag, pattern, pv, pb, wide,
                                    start + view_offset, columns, deps2);
                            return Kernels::SYCL::sptrsv<T, Index>(q2, uplo, trans, diag, pattern,
                                                                   pv, pb, wide, deps2);
                        }));
                });
        }
    } // namespace

    TaskHandle SparseOps::sptrsv(const SparseMatrix& A, Tensor& b, Core::Uplo uplo,
                                 Core::Transpose trans, Core::Diag diag)
    {
        Dispatch::require_flag(uplo, K_OP, "uplo");
        Dispatch::require_flag(trans, K_OP, "trans");
        Dispatch::require_flag(diag, K_OP, "diag");
        Dispatch::require_dtype(b, A.values.dtype, K_OP, "b");

        const Dispatch::SparseMatrixOperand a = Dispatch::describe_sparse_matrix(A, K_OP, "A");
        Dispatch::require_operand(a.rows == a.cols, K_OP, "A",
                                  "is {} x {}; a triangular solve needs a square matrix", a.rows,
                                  a.cols);

        const Dispatch::VectorOperand vb = Dispatch::describe_vector_operand(b, K_OP, "b");
        Dispatch::require_unit_increment(vb, K_OP, "b");
        Dispatch::require_vector_length(vb, a.rows, "the order of A", K_OP, "b");

        if (A.row_offsets.dtype == Core::DataType::Int32)
            return record_sptrsv<int32_t>(recorder_, A, a, b, uplo, trans, diag);
        return record_sptrsv<int64_t>(recorder_, A, a, b, uplo, trans, diag);
    }
} // namespace SushiBLAS
