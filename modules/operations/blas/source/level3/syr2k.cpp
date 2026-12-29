/**************************************************************************/
/* syr2k.cpp                                                              */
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
 * @file syr2k.cpp
 * @brief Defines Level3::syr2k and Level3::her2k, which record the BLAS SYR2K and HER2K tasks.
 * @author Mustafa Garip
 */

#include <vector>
#include <complex>

#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/blas_kernels/reference/level3/syr2k.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/syr2k.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/operands/blas_metadata.hpp>
#include <SushiBLAS/operands/argument_check.hpp>
#include <SushiBLAS/operands/matrix_operand.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>

#include <SushiBLAS/blas/level3.hpp>
#include <SushiBLAS/blas/blas_task.hpp>
#include <SushiBLAS/blas/packed_operand.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    namespace
    {
        /**
         * @brief Records the rank-2k update of one triangle of C from op(A) and op(B).
         * @tparam Conj Kernels::Unconjugated for SYR2K, Kernels::Conjugated for HER2K.
         * @param beta Real when Conj is Kernels::Conjugated; the caller guarantees it.
         */
        template<typename Conj>
        TaskHandle record_syr2k(TaskRecorder& recorder, const char* op,
                                SushiRuntime::OperationID op_id,
                                const Tensor& A, const Tensor& B, Tensor& C,
                                Core::Uplo uplo, Core::Transpose trans,
                                BLASScalar alpha, BLASScalar beta)
        {
            Dispatch::require_flag(uplo, op, "uplo");
            Dispatch::require_flag(trans, op, "trans");
            Dispatch::require_dtype(B, A.dtype, op, "B");
            Dispatch::require_dtype(C, A.dtype, op, "C");
            Dispatch::require_real_scalar(alpha, A.dtype, op, "alpha");
            Dispatch::require_real_scalar(beta, A.dtype, op, "beta");

            const Dispatch::MatrixOperand a = Dispatch::describe_matrix_operand(A, op, "A");
            const Dispatch::MatrixOperand b = Dispatch::describe_matrix_operand(B, op, "B");
            const Dispatch::MatrixOperand c = Dispatch::describe_matrix_operand(C, op, "C");
            Dispatch::require_same_layout(a, c, op, "A", "C");
            Dispatch::require_same_layout(b, c, op, "B", "C");
            Dispatch::require_square(c, op, "C");

            const bool transposed = Core::is_transposed(trans);
            const int64_t n = c.rows;
            const int64_t k = transposed ? a.rows : a.cols;
            Dispatch::require_matrix_extent(transposed ? a.cols : a.rows, n, "rows in op(A)", op,
                                            "A");
            Dispatch::require_matrix_extent(transposed ? b.cols : b.rows, n, "rows in op(B)", op,
                                            "B");
            Dispatch::require_matrix_extent(transposed ? b.rows : b.cols, k,
                                            "columns in op(B) against the columns of op(A)", op,
                                            "B");

            const int64_t batch_size = c.batch_count;
            const int64_t str_a = Dispatch::batch_stride(a, batch_size, op, "A");
            const int64_t str_b = Dispatch::batch_stride(b, batch_size, op, "B");
            const int64_t str_c = Dispatch::batch_stride(c, batch_size, op, "C");
            Dispatch::require_same_batch_axes(A, a, C, c, op, "A", "C");
            Dispatch::require_same_batch_axes(B, b, C, c, op, "B", "C");

            // C is read and written whatever beta is: one triangle is kept; see modules/operations/README.md.
            OperandSet operands;
            const OperandBinding read_A = operands.bind(A);
            const OperandBinding read_B = operands.bind(B);
            const OperandBinding rw_C = operands.bind(C);
            operands.reads(A).reads(B)
                .updates(C, batch_size * Dispatch::packed_elements(n));

            const Internal::BLASMetadata metadata = Internal::BLASMetadata(op, op_id)
                                                    .scalar(alpha).scalar(beta)
                                                    .flag(uplo).flag(trans)
                                                    .shape(TriangleShape{n, k, batch_size,
                                                                         A.dtype}).fixed_work(true);

            const Core::Layout layout = c.layout;
            const int64_t lda = a.leading_dimension;
            const int64_t ldb = b.leading_dimension;
            const int64_t ldc = c.leading_dimension;

            return Internal::execute_blas_task(recorder, metadata.get(), operands, A.dtype,
                [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                    const std::vector<sycl::event>& deps,
                    const SushiRuntime::BoundOperands& pointers) -> Device::SubmittedEvents
                {
                    using T = decltype(scalar_type);
                    using Policy = Kernels::ConjugationFor<T, Conj>;
                    using Scalar = Kernels::RankUpdateScalar<T, Policy>;
                    auto pA = operand_address<const T>(pointers, read_A);
                    auto pB = operand_address<const T>(pointers, read_B);
                    auto pC = operand_address<T>(pointers, rw_C);
                    const T alpha_t = alpha.as<T>();
                    const Scalar beta_s = beta.as<Scalar>();

                    return dispatcher.run(deps,
                        [=]
                        {
                            Kernels::Reference::syr2k<T, Policy>(layout, uplo, trans, n, k,
                                                                 alpha_t, pA, lda, str_a,
                                                                 pB, ldb, str_b,
                                                                 beta_s, pC, ldc, str_c,
                                                                 batch_size);
                        },
                        [=](sycl::queue& q2, const std::vector<sycl::event>& deps2)
                            -> Device::SubmittedEvents
                        {
                            return Kernels::SYCL::syr2k<T, Policy>(q2, layout, uplo, trans, n, k,
                                                                   alpha_t, pA, lda, str_a,
                                                                   pB, ldb, str_b,
                                                                   beta_s, pC, ldc, str_c,
                                                                   batch_size, deps2);
                        });
                });
        }
    } // namespace

    TaskHandle Level3::syr2k(const Tensor& A, const Tensor& B, Tensor& C, Core::Uplo uplo,
                             Core::Transpose trans, BLASScalar alpha, BLASScalar beta)
    {
        const char* const op = "blas.lvl3.syr2k";
        if (Core::is_complex_dtype(A.dtype))
            Dispatch::require_transpose_not(trans, Core::Transpose::ConjTrans, op, "her2k");

        return record_syr2k<Kernels::Unconjugated>(recorder_, op, "blas.lvl3.syr2k"_op,
                                                   A, B, C, uplo, trans, alpha, beta);
    }

    TaskHandle Level3::her2k(const Tensor& A, const Tensor& B, Tensor& C, Core::Uplo uplo,
                             Core::Transpose trans, BLASScalar alpha, double beta)
    {
        if (!Core::is_complex_dtype(A.dtype))
            return syr2k(A, B, C, uplo, trans, alpha, beta);

        const char* const op = "blas.lvl3.her2k";
        Dispatch::require_transpose_not(trans, Core::Transpose::Trans, op, "syr2k");

        return record_syr2k<Kernels::Conjugated>(recorder_, op, "blas.lvl3.her2k"_op,
                                                 A, B, C, uplo, trans, alpha, BLASScalar(beta));
    }
} // namespace SushiBLAS
