/**************************************************************************/
/* rotm.cpp                                                               */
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
 * @file rotm.cpp
 * @brief Defines Level1::rotm, which records the BLAS ROTM task.
 * @author Mustafa Garip
 */

#include <vector>

#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/blas_kernels/reference/level1/rotm.hpp>
#include <SushiBLAS/blas_kernels/sycl/level1/rotm.hpp>
#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/operands/blas_metadata.hpp>
#include <SushiBLAS/operands/argument_check.hpp>
#include <SushiBLAS/operands/vector_operand.hpp>
#include <SushiBLAS/blas_seam_kernels/modified_givens.hpp>

#include <SushiBLAS/blas/level1.hpp>
#include <SushiBLAS/blas/blas_task.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    TaskHandle Level1::rotm(Tensor& x, Tensor& y, const Tensor& param)
    {
        const char* const op = "blas.lvl1.rotm";

        Dispatch::require_real_dtype(x, op, "x", "rot");
        Dispatch::require_dtype(y, x.dtype, op, "y");
        Dispatch::require_dtype(param, x.dtype, op, "param");

        const Dispatch::VectorOperand vx = Dispatch::describe_vector_operand(x, op, "x");
        const Dispatch::VectorOperand vy = Dispatch::describe_vector_operand(y, op, "y");
        Dispatch::require_same_element_count(x, y, op, "x", "y");
        const Dispatch::VectorOperand vp = Dispatch::describe_vector_operand(param, op, "param");
        Dispatch::require_vector_length(vp, Kernels::K_MODIFIED_GIVENS_PARAMETERS,
                                        "the flag and the entries of H", op, "param");
        Dispatch::require_unit_increment(vp, op, "param");

        OperandSet operands;
        operands.updates(x).updates(y).reads(param);

        const Internal::BLASMetadata metadata(op, "blas.lvl1.rotm"_op);

        const int64_t n = vx.length;
        const int64_t incx = vx.increment;
        const int64_t incy = vy.increment;
        void* rw_x = x.data_or_null();
        void* rw_y = y.data_or_null();
        const void* read_param = param.data_or_null();

        return Internal::execute_blas_task<Dispatch::Domain::Real>(
            recorder_, metadata.get(), operands, x.dtype,
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps) -> sycl::event
            {
                using T = decltype(scalar_type);
                auto px = static_cast<T*>(rw_x);
                auto py = static_cast<T*>(rw_y);
                auto pp = static_cast<const T*>(read_param);

                return dispatcher.run(deps,
                    [=] { Kernels::Reference::rotm<T>(n, px, incx, py, incy, pp); },
                    [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                    {
                        return Kernels::SYCL::rotm<T>(q2, n, px, incx, py, incy, pp, deps2);
                    });
            });
    }
} // namespace SushiBLAS
