/**************************************************************************/
/* gbmv.cpp                                                               */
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
 * @file gbmv.cpp
 * @brief Defines Level2::gbmv, which records the BLAS GBMV task.
 * @author Mustafa Garip
 */

#include <vector>
#include <complex>

#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/blas_kernels/reference/level2/gbmv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/gbmv.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/operands/blas_metadata.hpp>
#include <SushiBLAS/operands/argument_check.hpp>
#include <SushiBLAS/operands/vector_operand.hpp>

#include <SushiBLAS/blas/level2.hpp>
#include <SushiBLAS/blas/blas_task.hpp>
#include <SushiBLAS/blas/row_product_part_parameters.hpp>

#include "row_product_part.hpp"
#include <SushiBLAS/blas/band_operand.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    TaskHandle Level2::gbmv(const Tensor& A, const Tensor& x, Tensor& y, int64_t kl, int64_t ku,
                            Core::Transpose trans, BLASScalar alpha, BLASScalar beta)
    {
        const char* const op = "blas.lvl2.gbmv";

        Dispatch::require_flag(trans, op, "trans");
        Dispatch::require_dtype(x, A.dtype, op, "x");
        Dispatch::require_dtype(y, A.dtype, op, "y");
        Dispatch::require_real_scalar(alpha, A.dtype, op, "alpha");
        Dispatch::require_real_scalar(beta, A.dtype, op, "beta");

        const Dispatch::BandOperand a = Dispatch::describe_band_operand(A, kl, ku, op, "A");
        const Dispatch::VectorOperand vx = Dispatch::describe_vector_operand(x, op, "x");
        const Dispatch::VectorOperand vy = Dispatch::describe_vector_operand(y, op, "y");

        // The band storage fixes one extent of A; the vector along the other axis gives the rest.
        const bool transposed = Core::is_transposed(trans);
        if (a.layout == Core::Layout::ColumnMajor)
            Dispatch::require_vector_length(transposed ? vy : vx, a.lines, "the columns of A", op,
                                            transposed ? "y" : "x");
        else
            Dispatch::require_vector_length(transposed ? vx : vy, a.lines, "the rows of A", op,
                                            transposed ? "x" : "y");
        const int64_t m = transposed ? vx.length : vy.length;
        const int64_t n = transposed ? vy.length : vx.length;

        OperandSet operands;
        const OperandBinding read_A = operands.bind(A);
        const OperandBinding read_x = operands.bind(x);
        const OperandBinding rw_y = operands.bind(y);
        operands.reads(A).reads(x);
        if (beta.is_zero())
            operands.writes(y);
        else
            operands.updates(y);

        const int64_t applied =
            Dispatch::band_elements(transposed ? vx.length : vy.length,
                                    transposed ? vy.length : vx.length, kl, ku);
        const Internal::BLASMetadata metadata = Internal::BLASMetadata(op, "blas.lvl2.gbmv"_op)
                                                    .scalar(alpha)
                                                    .scalar(beta)
                                                    .flag(trans)
                                                    .extent(kl)
                                                    .extent(ku)
                                                    .shape(MatrixVectorShape{applied, A.dtype})
                                                    .fixed_work(true);

        const Core::Layout layout = a.layout;
        const int64_t lda = a.leading_dimension;
        const int64_t incx = vx.increment;
        const int64_t incy = vy.increment;

        TaskDescription description = metadata.get();
        Dispatch::RowProductGeometry geometry;
        geometry.m = m;
        geometry.n = n;
        geometry.lda = lda;
        geometry.incx = incx;
        geometry.incy = incy;
        geometry.layout = layout;
        geometry.trans = trans;
        geometry.a = read_A;
        geometry.x = read_x;
        geometry.y = rw_y;
        Dispatch::state_row_product_split<Dispatch::BandRowProduct>(description, operands, A.dtype,
                                                                    geometry, Dispatch::BandRowShape{kl, ku}, alpha,
                                                                    beta);

        return Internal::execute_blas_task(recorder_, description, operands, A.dtype,
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps,
                const SushiRuntime::BoundOperands& pointers) -> sycl::event
            {
                using T = decltype(scalar_type);
                auto pA = operand_address<const T>(pointers, read_A);
                auto px = operand_address<const T>(pointers, read_x);
                auto py = operand_address<T>(pointers, rw_y);
                const T alpha_t = alpha.as<T>();
                const T beta_t = beta.as<T>();

                return dispatcher.run(deps,
                    [=]
                    {
                        Kernels::Reference::gbmv<T>(layout, trans, m, n, kl, ku, alpha_t, pA, lda,
                                                    px, incx, beta_t, py, incy);
                    },
                    [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                    {
                        return Kernels::SYCL::gbmv<T>(q2, layout, trans, m, n, kl, ku, alpha_t,
                                                      pA, lda, px, incx, beta_t, py, incy, deps2);
                    });
            });
    }
} // namespace SushiBLAS
