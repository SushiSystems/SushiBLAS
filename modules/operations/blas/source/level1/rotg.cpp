/**************************************************************************/
/* rotg.cpp                                                               */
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
 * @file rotg.cpp
 * @brief Defines Level1::rotg, which records the BLAS ROTG task.
 * @author Mustafa Garip
 */

#include <vector>
#include <complex>

#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/blas_kernels/reference/level1/rotg.hpp>
#include <SushiBLAS/blas_kernels/sycl/level1/rotg.hpp>
#include <SushiBLAS/operands/scalar_result.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/operands/blas_metadata.hpp>
#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>

#include <SushiBLAS/blas/level1.hpp>
#include <SushiBLAS/blas/blas_task.hpp>
#include <SushiBLAS/blas/scalar_operand.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    TaskHandle Level1::rotg(Tensor& a, Tensor& b, Tensor& c, Tensor& s)
    {
        const char* const op = "blas.lvl1.rotg";

        Dispatch::require_scalar_operand(a, a.dtype, op, "a");
        Dispatch::require_scalar_operand(b, a.dtype, op, "b");
        Dispatch::require_scalar_operand(c, Internal::real_result_dtype(a.dtype), op, "c");
        Dispatch::require_scalar_operand(s, a.dtype, op, "s");

        // A complex ROTG reads b and leaves it; a real one overwrites it with z.
        OperandSet operands;
        operands.updates(a);
        if (Core::is_complex_dtype(a.dtype))
            operands.reads(b);
        else
            operands.updates(b);
        operands.writes(c).writes(s);

        const Internal::BLASMetadata metadata =
            Internal::BLASMetadata(op, "blas.lvl1.rotg"_op).fixed_work(true);

        const OperandBinding bound_a = operands.bind(a);
        const OperandBinding bound_b = operands.bind(b);
        const OperandBinding bound_c = operands.bind(c);
        const OperandBinding bound_s = operands.bind(s);

        return Internal::execute_blas_task(recorder_, metadata.get(), operands, a.dtype,
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps,
                const SushiRuntime::BoundOperands& pointers) -> sycl::event
            {
                using T = decltype(scalar_type);
                T* pa = operand_address<T>(pointers, bound_a);
                T* pb = operand_address<T>(pointers, bound_b);
                Kernels::RealType<T>* pc = operand_address<Kernels::RealType<T>>(pointers, bound_c);
                T* ps = operand_address<T>(pointers, bound_s);

                return dispatcher.run(deps,
                    [=] { Kernels::Reference::rotg<T>(pa, pb, pc, ps); },
                    [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                    {
                        return Kernels::SYCL::rotg<T>(q2, pa, pb, pc, ps, deps2);
                    });
            });
    }
} // namespace SushiBLAS
