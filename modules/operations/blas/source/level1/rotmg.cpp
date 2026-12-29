/**************************************************************************/
/* rotmg.cpp                                                              */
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
 * @file rotmg.cpp
 * @brief Defines Level1::rotmg, which records the BLAS ROTMG task.
 * @author Mustafa Garip
 */

#include <vector>

#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/blas_kernels/reference/level1/rotmg.hpp>
#include <SushiBLAS/blas_kernels/sycl/level1/rotmg.hpp>
#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/operands/blas_metadata.hpp>
#include <SushiBLAS/operands/argument_check.hpp>
#include <SushiBLAS/operands/vector_operand.hpp>
#include <SushiBLAS/blas_seam_kernels/modified_givens.hpp>

#include <SushiBLAS/blas/level1.hpp>
#include <SushiBLAS/blas/blas_task.hpp>
#include <SushiBLAS/blas/scalar_operand.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    TaskHandle Level1::rotmg(Tensor& d1, Tensor& d2, Tensor& x1, const Tensor& y1, Tensor& param)
    {
        const char* const op = "blas.lvl1.rotmg";

        Dispatch::require_real_dtype(d1, op, "d1", "rotg");
        Dispatch::require_operand(d1.dtype != Core::DataType::Half, op, "d1",
                                  "has dtype HALF; the scale window of this routine, 2^-24 to "
                                  "2^24, does not fit the type");

        Dispatch::require_scalar_operand(d1, d1.dtype, op, "d1");
        Dispatch::require_scalar_operand(d2, d1.dtype, op, "d2");
        Dispatch::require_scalar_operand(x1, d1.dtype, op, "x1");
        Dispatch::require_scalar_operand(y1, d1.dtype, op, "y1");
        Dispatch::require_dtype(param, d1.dtype, op, "param");
        const Dispatch::VectorOperand vp = Dispatch::describe_vector_operand(param, op, "param");
        Dispatch::require_vector_length(vp, Kernels::K_MODIFIED_GIVENS_PARAMETERS,
                                        "the flag and the entries of H", op, "param");
        Dispatch::require_unit_increment(vp, op, "param");

        // param is declared read as well: the elements the flag implies keep their values.
        OperandSet operands;
        const OperandBinding rw_d1 = operands.bind(d1);
        const OperandBinding rw_d2 = operands.bind(d2);
        const OperandBinding rw_x1 = operands.bind(x1);
        const OperandBinding read_y1 = operands.bind(y1);
        const OperandBinding rw_param = operands.bind(param);
        operands.updates(d1).updates(d2).updates(x1).reads(y1).updates(param);

        const Internal::BLASMetadata metadata =
            Internal::BLASMetadata(op, "blas.lvl1.rotmg"_op).fixed_work(true);

        return Internal::execute_blas_task<Dispatch::Domain::Real>(
            recorder_, metadata.get(), operands, d1.dtype,
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps,
                const SushiRuntime::BoundOperands& pointers) -> sycl::event
            {
                using T = decltype(scalar_type);
                auto pd1 = operand_address<T>(pointers, rw_d1);
                auto pd2 = operand_address<T>(pointers, rw_d2);
                auto px1 = operand_address<T>(pointers, rw_x1);
                auto py1 = operand_address<const T>(pointers, read_y1);
                auto pp = operand_address<T>(pointers, rw_param);

                return dispatcher.run(deps,
                    [=] { Kernels::Reference::rotmg<T>(pd1, pd2, px1, py1, pp); },
                    [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                    {
                        return Kernels::SYCL::rotmg<T>(q2, pd1, pd2, px1, py1, pp, deps2);
                    });
            });
    }
} // namespace SushiBLAS
