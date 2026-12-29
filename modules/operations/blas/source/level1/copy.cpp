/**************************************************************************/
/* copy.cpp                                                               */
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
 * @file copy.cpp
 * @brief Defines Level1::copy, which records the BLAS COPY task.
 * @author Mustafa Garip
 */

#include <vector>
#include <complex>

#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/blas_kernels/reference/level1/level1.hpp>
#include <SushiBLAS/blas_kernels/sycl/level1/level1.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/operands/blas_metadata.hpp>
#include <SushiBLAS/operands/vector_operand.hpp>

#include <SushiBLAS/blas/level1.hpp>
#include <SushiBLAS/blas/blas_task.hpp>

#include "level1_parts.hpp"

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    TaskHandle Level1::copy(const Tensor& x, Tensor& y)
    {
        const char* const op = "blas.lvl1.copy";

        // A dtype mismatch stays an error and names the converting copy; see modules/operations/README.md.
        if (x.dtype != y.dtype)
            Dispatch::Detail::throw_operand_error(op, "y",
                                                  "has dtype {}, but 'x' has dtype {}; BLAS copy "
                                                  "moves elements without changing their type, "
                                                  "ElementwiseOps::convert copies and converts",
                                                  Core::to_string(y.dtype),
                                                  Core::to_string(x.dtype));

        const Dispatch::VectorOperand vx = Dispatch::describe_bound_vector_operand(x, op, "x");
        const Dispatch::VectorOperand vy = Dispatch::describe_bound_vector_operand(y, op, "y");
        Dispatch::require_same_element_count(x, y, op, "x", "y");

        OperandSet operands;
        operands.reads(x).writes(y);
        const OperandBinding bound_x = operands.bind(x);
        const OperandBinding bound_y = operands.bind(y);

        const Internal::BLASMetadata metadata = Internal::BLASMetadata(op, "blas.lvl1.copy"_op)
                                                    .shape(CopyShape{x.dtype})
                                                    .fixed_work(true);

        const int64_t n = vx.length;
        const int64_t incx = vx.increment;
        const int64_t incy = vy.increment;

        TaskDescription description = metadata.get();
        Dispatch::state_strided_split<Dispatch::CopyPart, Dispatch::Domain::All>(
            description, operands, x.dtype, n,
            std::array<Dispatch::StridedOperand, 2>{{{bound_x, incx}, {bound_y, incy}}},
            [](auto) { return Dispatch::NoScalars{}; });

        // copy does no arithmetic, so it serves Domain::All; see modules/operations/README.md.
        return Internal::execute_blas_task<Dispatch::Domain::All>(
            recorder_, description, operands, x.dtype,
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps,
                const SushiRuntime::BoundOperands& pointers) -> sycl::event
            {
                using T = decltype(scalar_type);
                const T* pX = operand_address<const T>(pointers, bound_x);
                T* pY = operand_address<T>(pointers, bound_y);

                return dispatcher.run(deps,
                    [=]
                    {
                        Kernels::Reference::copy<T>(n, pX, incx, pY, incy);
                    },
                    [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                    {
                        return Kernels::SYCL::copy<T>(q2, n, pX, incx, pY, incy, deps2);
                    });
            });
    }
} // namespace SushiBLAS
