/**************************************************************************/
/* symm.cpp                                                               */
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
 * @file symm.cpp
 * @brief Defines Level3::symm and Level3::hemm, which record the BLAS SYMM and HEMM tasks.
 * @author Mustafa Garip
 */

#include <memory>
#include <vector>
#include <complex>
#include <cstddef>
#include <optional>

#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/engine/tensor_profile.hpp>
#include <SushiBLAS/operands/scratch_lease.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/operands/blas_metadata.hpp>
#include <SushiBLAS/operands/argument_check.hpp>
#include <SushiBLAS/operands/matrix_operand.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/symmetric_access.hpp>
#include <SushiBLAS/blas_seam_kernels/reference/level3/gemm.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_accessed_packed.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/describe_operand_strides.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>

#include <SushiBLAS/blas/level3.hpp>
#include <SushiBLAS/blas/blas_task.hpp>
#include <SushiBLAS/blas/packed_operand.hpp>
#include <SushiBLAS/blas/gemm_plan_lease.hpp>
#include <SushiBLAS/blas/product_scratch.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    namespace
    {
        /**
         * @brief Records C = alpha * A * B + beta * C or C = alpha * B * A + beta * C for a
         *        symmetric or Hermitian A.
         * @tparam Conj Kernels::Unconjugated for SYMM, Kernels::Conjugated for HEMM.
         */
        template<typename Conj>
        TaskHandle record_symm(TaskRecorder& recorder, const char* op,
                               SushiRuntime::OperationID op_id,
                               const Tensor& A, const Tensor& B, Tensor& C,
                               Core::Side side, Core::Uplo uplo,
                               BLASScalar alpha, BLASScalar beta)
        {
            Dispatch::require_flag(side, op, "side");
            Dispatch::require_flag(uplo, op, "uplo");
            Dispatch::require_dtype(B, A.dtype, op, "B");
            Dispatch::require_dtype(C, A.dtype, op, "C");
            Dispatch::require_real_scalar(alpha, A.dtype, op, "alpha");
            Dispatch::require_real_scalar(beta, A.dtype, op, "beta");

            const Dispatch::MatrixOperand a = Dispatch::describe_matrix_operand(A, op, "A");
            const Dispatch::MatrixOperand b = Dispatch::describe_matrix_operand(B, op, "B");
            const Dispatch::MatrixOperand c = Dispatch::describe_matrix_operand(C, op, "C");
            Dispatch::require_same_layout(a, c, op, "A", "C");
            Dispatch::require_same_layout(b, c, op, "B", "C");
            Dispatch::require_square(a, op, "A");

            const bool left = (side == Core::Side::Left);
            const int64_t m = c.rows;
            const int64_t n = c.cols;
            Dispatch::require_matrix_extent(a.rows, left ? m : n,
                                            left ? "rows against the rows of C"
                                                 : "rows against the columns of C",
                                            op, "A");
            Dispatch::require_matrix_extent(b.rows, m, "rows against the rows of C", op, "B");
            Dispatch::require_matrix_extent(b.cols, n, "columns against the columns of C", op, "B");

            const int64_t batch_size = c.batch_count;
            const int64_t str_a = Dispatch::batch_stride(a, batch_size, op, "A");
            const int64_t str_b = Dispatch::batch_stride(b, batch_size, op, "B");
            const int64_t str_c = Dispatch::batch_stride(c, batch_size, op, "C");
            Dispatch::require_same_batch_axes(A, a, C, c, op, "A", "C");
            Dispatch::require_same_batch_axes(B, b, C, c, op, "B", "C");

            // C is read unless beta is zero; see modules/operations/blas/README.md.
            OperandSet operands;
            const OperandBinding read_A = operands.bind(A);
            const OperandBinding read_B = operands.bind(B);
            const OperandBinding rw_C = operands.bind(C);
            operands.reads(A, a.batch_count * Dispatch::packed_elements(a.rows)).reads(B);
            if (beta.is_zero())
                operands.writes(C);
            else
                operands.updates(C);

            const bool has_c_storage = static_cast<bool>(C.storage);

            const Core::Layout layout = c.layout;
            const int64_t lda = a.leading_dimension;
            const int64_t ldb = b.leading_dimension;
            const int64_t ldc = c.leading_dimension;

            // A is read element by element, so it states no strides to the chooser.
            const Kernels::OperandTraits mirrored{};
            const Kernels::OperandTraits strided = Kernels::describe_operand_strides(
                Kernels::operand_access(layout, Core::Transpose::NoTrans, ldb), str_b);
            const Internal::GemmPlanLease planned(
                Internal::blas_scratch_lender(recorder), C.dtype,
                Kernels::ProductProblem{m, n, left ? m : n, batch_size, {},
                                        !recorder.expects_command_graph(),
                                        recorder.product_precision()},
                left ? mirrored : strided, left ? strided : mirrored);

            const Internal::BLASMetadata metadata =
                Internal::BLASMetadata(op, op_id)
                    .scalar(alpha)
                    .scalar(beta)
                    .flag(side)
                    .flag(uplo)
                    .shape(GemmShape{m, n, left ? m : n, batch_size, A.dtype})
                    .fixed_work(has_c_storage &&
                                planned.fits_command_graph(Dispatch::home_profile_of(C)));

            return Internal::execute_blas_task(recorder, metadata.get(), operands, A.dtype,
                [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                    const std::vector<sycl::event>& deps,
                    const SushiRuntime::BoundOperands& pointers) -> Device::SubmittedEvents
                {
                    using T = decltype(scalar_type);
                    using Policy = Kernels::ConjugationFor<T, Conj>;
                    auto pA = operand_address<const T>(pointers, read_A);
                    auto pB = operand_address<const T>(pointers, read_B);
                    auto pC = operand_address<T>(pointers, rw_C);
                    const T alpha_t = alpha.as<T>();
                    const T beta_t = beta.as<T>();

                    const Kernels::SymmetricAccess<Policy> at_a =
                        Kernels::symmetric_access<Policy>(layout, uplo, lda);
                    const Kernels::OperandAccess at_b =
                        Kernels::operand_access(layout, Core::Transpose::NoTrans, ldb);
                    const Kernels::OperandAccess at_c =
                        Kernels::operand_access(layout, Core::Transpose::NoTrans, ldc);
                    const Kernels::GemmIdentityEpilogue identity{};

                    // The lease is sized from the plan the launch runs, slices included.
                    const Internal::PlannedScratch drawn = planned.lease(dispatcher, has_c_storage);
                    const Kernels::ProductPlan plan = drawn.plan;
                    const ScratchBuffer pack = drawn.scratch;

                    return Internal::return_scratch_after(pack, dispatcher.run(deps,
                        [=]
                        {
                            if (left)
                                Kernels::Reference::gemm_accessed<T>(m, n, m, alpha_t,
                                                                     pA, at_a, str_a,
                                                                     pB, at_b, str_b,
                                                                     beta_t, pC, at_c, str_c,
                                                                     batch_size, identity);
                            else
                                Kernels::Reference::gemm_accessed<T>(m, n, n, alpha_t,
                                                                     pB, at_b, str_b,
                                                                     pA, at_a, str_a,
                                                                     beta_t, pC, at_c, str_c,
                                                                     batch_size, identity);
                        },
                        [=](sycl::queue& q2, const std::vector<sycl::event>& deps2)
                            -> Device::SubmittedEvents
                        {
                            if (left)
                                return Kernels::SYCL::gemm_accessed_planned<T>(
                                    q2, plan, m, n, m, alpha_t, pA, at_a, str_a, pB, at_b, str_b,
                                    beta_t, pC, at_c, str_c, batch_size, pack.data(),
                                    pack.bytes(), deps2, identity, pack.fold_counter());

                            return Kernels::SYCL::gemm_accessed_planned<T>(
                                q2, plan, m, n, n, alpha_t, pB, at_b, str_b, pA, at_a, str_a,
                                beta_t, pC, at_c, str_c, batch_size, pack.data(), pack.bytes(),
                                deps2, identity, pack.fold_counter());
                        }));
                });
        }
    } // namespace

    TaskHandle Level3::symm(const Tensor& A, const Tensor& B, Tensor& C,
                            Core::Side side, Core::Uplo uplo,
                            BLASScalar alpha, BLASScalar beta)
    {
        return record_symm<Kernels::Unconjugated>(recorder_, "blas.lvl3.symm", "blas.lvl3.symm"_op,
                                                  A, B, C, side, uplo, alpha, beta);
    }

    TaskHandle Level3::hemm(const Tensor& A, const Tensor& B, Tensor& C,
                            Core::Side side, Core::Uplo uplo,
                            BLASScalar alpha, BLASScalar beta)
    {
        if (!Core::is_complex_dtype(A.dtype))
            return symm(A, B, C, side, uplo, alpha, beta);

        return record_symm<Kernels::Conjugated>(recorder_, "blas.lvl3.hemm", "blas.lvl3.hemm"_op,
                                                A, B, C, side, uplo, alpha, beta);
    }
} // namespace SushiBLAS
