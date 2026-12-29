/**************************************************************************/
/* spr.cpp                                                                */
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
 * @file spr.cpp
 * @brief Defines Level2::spr and Level2::hpr, which record the BLAS SPR and HPR tasks.
 * @author Mustafa Garip
 */

#include <vector>
#include <complex>

#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/blas_kernels/reference/level2/spr.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/spr.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/operands/blas_metadata.hpp>
#include <SushiBLAS/operands/argument_check.hpp>
#include <SushiBLAS/operands/vector_operand.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>

#include <SushiBLAS/blas/level2.hpp>
#include <SushiBLAS/blas/blas_task.hpp>
#include <SushiBLAS/blas/packed_operand.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    namespace
    {
        /**
         * @brief Records the rank-1 update of a packed symmetric or Hermitian A.
         * @tparam Conj Kernels::Unconjugated for SPR, Kernels::Conjugated for HPR.
         */
        template<typename Conj>
        TaskHandle record_spr(TaskRecorder& recorder, const char* op,
                              SushiRuntime::OperationID op_id,
                              const Tensor& x, Tensor& AP, Core::Uplo uplo, BLASScalar alpha)
        {
            Dispatch::require_flag(uplo, op, "uplo");
            Dispatch::require_dtype(x, AP.dtype, op, "x");
            Dispatch::require_real_scalar(alpha, AP.dtype, op, "alpha");

            const Dispatch::VectorOperand vx = Dispatch::describe_vector_operand(x, op, "x");
            const Dispatch::PackedOperand ap = Dispatch::describe_packed_operand(AP, op, "AP");
            Dispatch::require_vector_length(vx, ap.order, "the order of AP", op, "x");

            OperandSet operands;
            const OperandBinding read_x = operands.bind(x);
            const OperandBinding rw_AP = operands.bind(AP);
            operands.reads(x).updates(AP);

            const Internal::BLASMetadata metadata =
                Internal::BLASMetadata(op, op_id)
                    .scalar(alpha)
                    .flag(uplo)
                    .shape(MatrixVectorShape{Dispatch::packed_elements(ap.order), AP.dtype})
                    .fixed_work(true);

            const Core::Layout layout = ap.layout;
            const int64_t n = ap.order;
            const int64_t incx = vx.increment;

            return Internal::execute_blas_task(recorder, metadata.get(), operands, AP.dtype,
                [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                    const std::vector<sycl::event>& deps,
                    const SushiRuntime::BoundOperands& pointers) -> sycl::event
                {
                    using T = decltype(scalar_type);
                    using Policy = Kernels::ConjugationFor<T, Conj>;
                    using Scalar = Kernels::RankUpdateScalar<T, Policy>;
                    auto px = operand_address<const T>(pointers, read_x);
                    auto pAP = operand_address<T>(pointers, rw_AP);
                    const Scalar alpha_s = alpha.as<Scalar>();

                    return dispatcher.run(deps,
                        [=]
                        {
                            Kernels::Reference::spr<T, Policy>(layout, uplo, n, alpha_s, px, incx,
                                                               pAP);
                        },
                        [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                        {
                            return Kernels::SYCL::spr<T, Policy>(q2, layout, uplo, n, alpha_s, px,
                                                                 incx, pAP, deps2);
                        });
                });
        }
    } // namespace

    TaskHandle Level2::spr(const Tensor& x, Tensor& AP, Core::Uplo uplo, BLASScalar alpha)
    {
        return record_spr<Kernels::Unconjugated>(recorder_, "blas.lvl2.spr", "blas.lvl2.spr"_op,
                                                 x, AP, uplo, alpha);
    }

    TaskHandle Level2::hpr(const Tensor& x, Tensor& AP, Core::Uplo uplo, double alpha)
    {
        if (!Core::is_complex_dtype(AP.dtype))
            return spr(x, AP, uplo, alpha);

        return record_spr<Kernels::Conjugated>(recorder_, "blas.lvl2.hpr", "blas.lvl2.hpr"_op,
                                               x, AP, uplo, BLASScalar(alpha));
    }
} // namespace SushiBLAS
