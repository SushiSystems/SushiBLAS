/**************************************************************************/
/* syr.cpp                                                                */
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
 * @file syr.cpp
 * @brief Defines Level2::syr and Level2::her, which record the BLAS SYR and HER tasks.
 * @author Mustafa Garip
 */

#include <vector>
#include <complex>

#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/blas_kernels/reference/level2/syr.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/syr.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/operands/blas_metadata.hpp>
#include <SushiBLAS/operands/argument_check.hpp>
#include <SushiBLAS/operands/matrix_operand.hpp>
#include <SushiBLAS/operands/vector_operand.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>

#include <SushiBLAS/blas/level2.hpp>
#include <SushiBLAS/blas/blas_task.hpp>
#include <SushiBLAS/blas/packed_operand.hpp>

#include "rank_update_part.hpp"

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    namespace
    {
        /**
         * @brief Records the rank-1 update A = alpha * x * x^T + A, or its Hermitian form.
         * @tparam Conj Kernels::Unconjugated for SYR, Kernels::Conjugated for HER.
         */
        template<typename Conj>
        TaskHandle record_syr(TaskRecorder& recorder, const char* op,
                              SushiRuntime::OperationID op_id,
                              const Tensor& x, Tensor& A, Core::Uplo uplo, BLASScalar alpha)
        {
            Dispatch::require_flag(uplo, op, "uplo");
            Dispatch::require_dtype(x, A.dtype, op, "x");
            Dispatch::require_real_scalar(alpha, A.dtype, op, "alpha");

            const Dispatch::MatrixOperand a = Dispatch::describe_matrix_operand(A, op, "A");
            Dispatch::require_unbatched(a, op, "A");
            Dispatch::require_square(a, op, "A");
            const Dispatch::VectorOperand vx = Dispatch::describe_vector_operand(x, op, "x");
            Dispatch::require_vector_length(vx, a.cols, "the order of A", op, "x");

            OperandSet operands;
            const OperandBinding read_x = operands.bind(x);
            const OperandBinding rw_A = operands.bind(A);
            operands.reads(x).updates(A, Dispatch::packed_elements(a.rows));

            const Internal::BLASMetadata metadata =
                Internal::BLASMetadata(op, op_id)
                    .scalar(alpha)
                    .flag(uplo)
                    .shape(MatrixVectorShape{Dispatch::packed_elements(a.rows), A.dtype})
                    .fixed_work(true);

            const Core::Layout layout = a.layout;
            const int64_t n = a.cols;
            const int64_t lda = a.leading_dimension;
            const int64_t incx = vx.increment;

            TaskDescription description = metadata.get();
            Dispatch::state_rank_update_split<Dispatch::TriangleRankOneUpdate<Conj>>(
                description, operands, A.dtype,
                Dispatch::rank_update_geometry(a, rw_A, vx, read_x, vx, read_x),
                Dispatch::TriangleUpdateShape{uplo}, alpha);

            return Internal::execute_blas_task(recorder, description, operands, A.dtype,
                [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                    const std::vector<sycl::event>& deps,
                    const SushiRuntime::BoundOperands& pointers) -> sycl::event
                {
                    using T = decltype(scalar_type);
                    using Policy = Kernels::ConjugationFor<T, Conj>;
                    using Scalar = Kernels::RankUpdateScalar<T, Policy>;
                    auto px = operand_address<const T>(pointers, read_x);
                    auto pA = operand_address<T>(pointers, rw_A);
                    const Scalar alpha_s = alpha.as<Scalar>();

                    return dispatcher.run(deps,
                        [=]
                        {
                            Kernels::Reference::syr<T, Policy>(layout, uplo, n, alpha_s, px, incx,
                                                               pA, lda);
                        },
                        [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                        {
                            return Kernels::SYCL::syr<T, Policy>(q2, layout, uplo, n, alpha_s, px,
                                                                 incx, pA, lda, deps2);
                        });
                });
        }
    } // namespace

    TaskHandle Level2::syr(const Tensor& x, Tensor& A, Core::Uplo uplo, BLASScalar alpha)
    {
        return record_syr<Kernels::Unconjugated>(recorder_, "blas.lvl2.syr", "blas.lvl2.syr"_op,
                                                 x, A, uplo, alpha);
    }

    TaskHandle Level2::her(const Tensor& x, Tensor& A, Core::Uplo uplo, double alpha)
    {
        if (!Core::is_complex_dtype(A.dtype))
            return syr(x, A, uplo, alpha);

        return record_syr<Kernels::Conjugated>(recorder_, "blas.lvl2.her", "blas.lvl2.her"_op,
                                               x, A, uplo, BLASScalar(alpha));
    }
} // namespace SushiBLAS
