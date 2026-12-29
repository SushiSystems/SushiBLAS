/**************************************************************************/
/* axpy.cpp                                                               */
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
 * @file axpy.cpp
 * @brief Defines Level1::axpy, which records the BLAS AXPY task.
 * @author Mustafa Garip
 */

#include <vector>
#include <complex>

#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/blas_kernels/reference/level1/level1.hpp>
#include <SushiBLAS/blas_kernels/sycl/level1/level1.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/operands/blas_metadata.hpp>
#include <SushiBLAS/operands/argument_check.hpp>
#include <SushiBLAS/operands/vector_operand.hpp>

#include <SushiBLAS/blas/level1.hpp>
#include <SushiBLAS/blas/blas_task.hpp>

#include "level1_parts.hpp"

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    TaskHandle Level1::axpy(BLASScalar alpha, const Tensor& x, Tensor& y)
    {
        const char* const op = "blas.lvl1.axpy";

        Dispatch::require_dtype(y, x.dtype, op, "y");
        Dispatch::require_real_scalar(alpha, x.dtype, op, "alpha");
        const Dispatch::VectorOperand vx = Dispatch::describe_vector_operand(x, op, "x");
        const Dispatch::VectorOperand vy = Dispatch::describe_vector_operand(y, op, "y");
        Dispatch::require_same_element_count(x, y, op, "x", "y");

        // y is read before it is written, so it sits in both access sets; see modules/operations/README.md.
        OperandSet operands;
        const OperandBinding read_x = operands.bind(x);
        const OperandBinding rw_y = operands.bind(y);
        operands.reads(x).updates(y);

        const Internal::BLASMetadata metadata =
            Internal::BLASMetadata(op, "blas.lvl1.axpy"_op).scalar(alpha)
                .shape(ElementwiseShape{vx.length, x.dtype}).fixed_work(true);

        const int64_t n = vx.length;
        const int64_t incx = vx.increment;
        const int64_t incy = vy.increment;

        TaskDescription description = metadata.get();
        Dispatch::state_strided_split<Dispatch::AxpyPart>(
            description, operands, x.dtype, n,
            std::array<Dispatch::StridedOperand, 2>{{{read_x, incx}, {rw_y, incy}}},
            [&](auto tag) { return Dispatch::AlphaScalar<typename decltype(tag)::type>{
                                alpha.as<typename decltype(tag)::type>()}; });

        return Internal::execute_blas_task(recorder_, description, operands, x.dtype,
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps,
                const SushiRuntime::BoundOperands& pointers) -> sycl::event
            {
                using T = decltype(scalar_type);
                auto pX = operand_address<const T>(pointers, read_x);
                auto pY = operand_address<T>(pointers, rw_y);
                const T alpha_t = alpha.as<T>();

                return dispatcher.run(deps,
                    [=]
                    {
                        Kernels::Reference::axpy<T>(n, alpha_t, pX, incx, pY, incy);
                    },
                    [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                    {
                        return Kernels::SYCL::axpy<T>(q2, n, alpha_t, pX, incx, pY, incy, deps2);
                    });
            });
    }
} // namespace SushiBLAS
