/**************************************************************************/
/* spsymv.cpp                                                             */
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
 * @file spsymv.cpp
 * @brief Defines SparseOps::spsymv and sphemv, which record the one-triangle product tasks.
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
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/sparse/sparse.hpp>
#include <SushiBLAS/sparse/accumulator_size.hpp>
#include <SushiBLAS/sparse/sparse_matrix_operand.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    namespace
    {
        /**
         * @brief Records one one-triangle product task for a CSR matrix indexed by Index.
         * @tparam Index int32_t or int64_t.
         * @tparam Conj Kernels::Unconjugated for SPSYMV, Kernels::Conjugated for SPHEMV.
         * @pre The operands have passed the checks of record_spsymv.
         */
        template<typename Index, typename Conj>
        TaskHandle record_spsymv_task(TaskRecorder& recorder, const char* op,
                                      SushiRuntime::OperationID op_id, const SparseMatrix& A,
                                      const Dispatch::SparseMatrixOperand& a, const Tensor& x,
                                      int64_t incx, Tensor& y, int64_t incy, Core::Uplo uplo,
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

            const Internal::BLASMetadata metadata =
                Internal::BLASMetadata(op, op_id)
                    .scalar(alpha)
                    .scalar(beta)
                    .flag(uplo)
                    .shape(MatrixVectorShape{a.nnz, A.values.dtype})
                    .fixed_work(ScratchLender::K_KEEPS_RECORDED_LEASES);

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
                    using Policy = Kernels::ConjugationFor<T, Conj>;
                    const Kernels::CsrPattern<Index> pattern{
                        rows, cols, nnz, first_index,
                        operand_address<const Index>(pointers, read_offsets),
                        operand_address<const Index>(pointers, read_columns)};
                    auto pv = operand_address<const T>(pointers, read_values);
                    auto px = operand_address<const T>(pointers, read_x);
                    auto py = operand_address<T>(pointers, rw_y);
                    const T alpha_t = alpha.as<T>();
                    const T beta_t = beta.as<T>();
                    // Every stored entry scatters to its mirror, so the product keeps partials.
                    const std::size_t blocks =
                        Kernels::SYCL::scatter_blocks(dispatcher.profile(), rows, nnz);
                    const std::size_t partial_bytes =
                        blocks * static_cast<std::size_t>(rows) * partial_element_bytes;
                    const ScratchBuffer scratch =
                        Internal::lease_blas_scratch(scratch_lender, partial_bytes, dispatcher);
                    auto partials = static_cast<Kernels::Accumulator<T>*>(scratch.data());

                    return Internal::return_scratch_after(scratch, dispatcher.run(deps,
                        [=]
                        {
                            Kernels::Reference::spsymv<T, Index, Policy>(
                                uplo, pattern, pv, alpha_t, px, incx, beta_t, py, incy);
                        },
                        [=](sycl::queue& q2, const std::vector<sycl::event>& deps2)
                            -> Device::SubmittedEvents
                        {
                            return Kernels::SYCL::spsymv<T, Index, Policy>(
                                q2, uplo, pattern, pv, alpha_t, px, incx, beta_t, py, incy,
                                partials, blocks, deps2);
                        }));
                });
        }

        /**
         * @brief Checks the operands of a one-triangle product and records its task.
         * @tparam Conj Kernels::Unconjugated for SPSYMV, Kernels::Conjugated for SPHEMV.
         */
        template<typename Conj>
        TaskHandle record_spsymv(TaskRecorder& recorder, const char* op,
                                 SushiRuntime::OperationID op_id, const SparseMatrix& A,
                                 const Tensor& x, Tensor& y, Core::Uplo uplo, BLASScalar alpha,
                                 BLASScalar beta)
        {
            Dispatch::require_flag(uplo, op, "uplo");
            Dispatch::require_dtype(x, A.values.dtype, op, "x");
            Dispatch::require_dtype(y, A.values.dtype, op, "y");
            Dispatch::require_real_scalar(alpha, A.values.dtype, op, "alpha");
            Dispatch::require_real_scalar(beta, A.values.dtype, op, "beta");

            const Dispatch::SparseMatrixOperand a = Dispatch::describe_sparse_matrix(A, op, "A");
            Dispatch::require_operand(a.rows == a.cols, op, "A",
                                      "is {} x {}; a symmetric or Hermitian matrix is square",
                                      a.rows, a.cols);

            const Dispatch::VectorOperand vx = Dispatch::describe_vector_operand(x, op, "x");
            const Dispatch::VectorOperand vy = Dispatch::describe_vector_operand(y, op, "y");
            Dispatch::require_vector_length(vx, a.rows, "the order of A", op, "x");
            Dispatch::require_vector_length(vy, a.rows, "the order of A", op, "y");

            if (A.row_offsets.dtype == Core::DataType::Int32)
                return record_spsymv_task<int32_t, Conj>(recorder, op, op_id, A, a, x,
                                                         vx.increment, y, vy.increment, uplo,
                                                         alpha, beta);
            return record_spsymv_task<int64_t, Conj>(recorder, op, op_id, A, a, x, vx.increment, y,
                                                     vy.increment, uplo, alpha, beta);
        }
    } // namespace

    TaskHandle SparseOps::spsymv(const SparseMatrix& A, const Tensor& x, Tensor& y,
                                 Core::Uplo uplo, BLASScalar alpha, BLASScalar beta)
    {
        return record_spsymv<Kernels::Unconjugated>(recorder_, "sparse.spsymv", "sparse.spsymv"_op,
                                                    A, x, y, uplo, alpha, beta);
    }

    TaskHandle SparseOps::sphemv(const SparseMatrix& A, const Tensor& x, Tensor& y,
                                 Core::Uplo uplo, BLASScalar alpha, BLASScalar beta)
    {
        if (!Core::is_complex_dtype(A.values.dtype))
            return spsymv(A, x, y, uplo, alpha, beta);

        return record_spsymv<Kernels::Conjugated>(recorder_, "sparse.sphemv",
                                                  "sparse.sphemv"_op, A, x, y, uplo, alpha, beta);
    }
} // namespace SushiBLAS
