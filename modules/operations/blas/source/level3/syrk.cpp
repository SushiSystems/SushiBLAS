/**************************************************************************/
/* syrk.cpp                                                               */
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
 * @file syrk.cpp
 * @brief Defines Level3::syrk and Level3::herk, which record the BLAS SYRK and HERK tasks.
 * @author Mustafa Garip
 */

#include <vector>
#include <complex>
#include <cstddef>
#include <optional>

#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/blas_kernels/reference/level3/syrk.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/syrk.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/operands/scratch_lease.hpp>
#include <SushiBLAS/operands/blas_metadata.hpp>
#include <SushiBLAS/operands/argument_check.hpp>
#include <SushiBLAS/operands/matrix_operand.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>

#include <SushiBLAS/blas/level3.hpp>
#include <SushiBLAS/blas/blas_task.hpp>
#include <SushiBLAS/blas/packed_operand.hpp>
#include <SushiBLAS/blas/shape_check.hpp>
#include <SushiBLAS/blas/packed_product_scratch.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    namespace
    {
        /**
         * @brief Records C = alpha * op(A) * op(A)^T + beta * C, or its Hermitian form.
         * @tparam Conj Kernels::Unconjugated for SYRK, Kernels::Conjugated for HERK.
         */
        template<typename Conj>
        TaskHandle record_syrk(TaskRecorder& recorder, const char* op,
                               SushiRuntime::OperationID op_id,
                               const Tensor& A, Tensor& C,
                               Core::Uplo uplo, Core::Transpose trans,
                               BLASScalar alpha, BLASScalar beta)
        {
            Dispatch::require_flag(uplo, op, "uplo");
            Dispatch::require_flag(trans, op, "trans");
            Dispatch::require_dtype(C, A.dtype, op, "C");
            Dispatch::require_real_scalar(alpha, A.dtype, op, "alpha");
            Dispatch::require_real_scalar(beta, A.dtype, op, "beta");

            Dispatch::require_operand_storage(A, op, "A");
            Dispatch::require_operand_storage(C, op, "C");
            const Dispatch::SyrkGeometry geometry = Dispatch::check_syrk_shapes(A, C, trans, op);
            const Dispatch::MatrixOperand& a = geometry.a;
            const Dispatch::MatrixOperand& c = geometry.c;
            const int64_t n = geometry.n;
            const int64_t k = geometry.k;
            const int64_t batch_size = geometry.batch_size;
            const int64_t str_a = geometry.stride_a;
            const int64_t str_c = geometry.stride_c;

            // C is read-modify-write whatever beta is; see modules/operations/README.md.
            OperandSet operands;
            const OperandBinding read_A = operands.bind(A);
            const OperandBinding rw_C = operands.bind(C);
            operands.reads(A)
                .updates(C, batch_size * Dispatch::packed_elements(n));

            const Core::DataType dtype = C.dtype;
            const bool has_c_storage = static_cast<bool>(C.storage);
            const std::optional<ScratchLender> pack_lender = Internal::blas_scratch_lender(recorder);

            const Internal::BLASMetadata metadata = Internal::BLASMetadata(op, op_id)
                                                    .scalar(alpha).scalar(beta)
                                                    .flag(uplo).flag(trans)
                                                    .shape(TriangleShape{n, k, batch_size,
                                                                         A.dtype});

            const Core::Layout layout = c.layout;
            const int64_t lda = a.leading_dimension;
            const int64_t ldc = c.leading_dimension;

            return Internal::execute_blas_task(recorder, metadata.get(), operands, A.dtype,
                [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                    const std::vector<sycl::event>& deps,
                    const SushiRuntime::BoundOperands& pointers) -> sycl::event
                {
                    using T = decltype(scalar_type);
                    using Policy = Kernels::ConjugationFor<T, Conj>;
                    using Scalar = Kernels::RankUpdateScalar<T, Policy>;
                    auto pA = operand_address<const T>(pointers, read_A);
                    auto pC = operand_address<T>(pointers, rw_C);
                    const Scalar alpha_s = alpha.as<Scalar>();
                    const Scalar beta_s = beta.as<Scalar>();

                    const std::size_t pack_bytes =
                        has_c_storage ? Internal::packed_product_scratch_bytes(
                                            dtype, dispatcher.profile(), n, n, k, batch_size)
                                      : 0;
                    const ScratchBuffer pack =
                        Internal::lease_blas_scratch(pack_lender, pack_bytes, dispatcher);

                    return Internal::return_scratch_after(pack, dispatcher.run(deps,
                        [=]
                        {
                            Kernels::Reference::syrk<T, Policy>(layout, uplo, trans, n, k, alpha_s,
                                                                pA, lda, str_a, beta_s, pC, ldc,
                                                                str_c, batch_size);
                        },
                        [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                        {
                            return Kernels::SYCL::syrk<T, Policy>(q2, layout, uplo, trans, n, k,
                                                                  alpha_s, pA, lda, str_a, beta_s,
                                                                  pC, ldc, str_c, batch_size,
                                                                  pack.data(), pack.bytes(),
                                                                  deps2);
                        }));
                });
        }
    } // namespace

    TaskHandle Level3::syrk(const Tensor& A, Tensor& C, Core::Uplo uplo, Core::Transpose trans,
                            BLASScalar alpha, BLASScalar beta)
    {
        const char* const op = "blas.lvl3.syrk";
        if (Core::is_complex_dtype(A.dtype))
            Dispatch::require_transpose_not(trans, Core::Transpose::ConjTrans, op, "herk");

        return record_syrk<Kernels::Unconjugated>(recorder_, op, "blas.lvl3.syrk"_op,
                                                  A, C, uplo, trans, alpha, beta);
    }

    TaskHandle Level3::herk(const Tensor& A, Tensor& C, Core::Uplo uplo, Core::Transpose trans,
                            double alpha, double beta)
    {
        if (!Core::is_complex_dtype(A.dtype))
            return syrk(A, C, uplo, trans, alpha, beta);

        const char* const op = "blas.lvl3.herk";
        Dispatch::require_transpose_not(trans, Core::Transpose::Trans, op, "syrk");

        return record_syrk<Kernels::Conjugated>(recorder_, op, "blas.lvl3.herk"_op,
                                                A, C, uplo, trans,
                                                BLASScalar(alpha), BLASScalar(beta));
    }
} // namespace SushiBLAS
