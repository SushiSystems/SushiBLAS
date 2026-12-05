/**************************************************************************/
/* scal.cpp                                                               */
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
 * @file scal.cpp
 * @brief Defines Level1::scal, which records the BLAS SCAL task.
 * @author Mustafa Garip
 */

#include <vector>
#include <complex>

#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/blas_kernels/reference/level1/level1.hpp>
#include <SushiBLAS/blas_kernels/sycl/level1/level1.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/operands/blas_metadata.hpp>
#include <SushiBLAS/operands/argument_check.hpp>
#include <SushiBLAS/operands/vector_operand.hpp>

#include <SushiBLAS/blas/level1.hpp>
#include <SushiBLAS/blas/blas_task.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    TaskHandle Level1::scal(BLASScalar alpha, Tensor& x)
    {
        const char* const op = "blas.lvl1.scal";

        Dispatch::require_real_scalar(alpha, x.dtype, op, "alpha");
        const Dispatch::VectorOperand vx = Dispatch::describe_vector_operand(x, op, "x");

        // x = alpha * x reads every element it writes.
        OperandSet operands;
        operands.updates(x);

        const Internal::BLASMetadata metadata =
            Internal::BLASMetadata(op, "blas.lvl1.scal"_op).scalar(alpha)
                .shape(ElementwiseShape{vx.length, x.dtype});

        const int64_t n = vx.length;
        const int64_t incx = vx.increment;
        void* rw_x = x.data_or_null();

        return Internal::execute_blas_task(recorder_, metadata.get(), operands, x.dtype,
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps) -> sycl::event
            {
                using T = decltype(scalar_type);
                auto pX = static_cast<T*>(rw_x);
                const T alpha_t = alpha.as<T>();

                return dispatcher.run(deps,
                    [=]
                    {
                        Kernels::Reference::scal<T>(n, alpha_t, pX, incx);
                    },
                    [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                    {
                        return Kernels::SYCL::scal<T>(q2, n, alpha_t, pX, incx, deps2);
                    });
            });
    }
} // namespace SushiBLAS
