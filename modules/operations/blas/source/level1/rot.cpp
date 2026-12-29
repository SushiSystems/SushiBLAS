/**************************************************************************/
/* rot.cpp                                                                */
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
 * @file rot.cpp
 * @brief Defines Level1::rot, which records the BLAS ROT task.
 * @author Mustafa Garip
 */

#include <vector>
#include <complex>

#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/blas_kernels/reference/level1/level1.hpp>
#include <SushiBLAS/blas_kernels/sycl/level1/level1.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/operands/blas_metadata.hpp>
#include <SushiBLAS/operands/argument_check.hpp>
#include <SushiBLAS/operands/vector_operand.hpp>
#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>

#include <SushiBLAS/blas/level1.hpp>
#include <SushiBLAS/blas/blas_task.hpp>

#include "level1_parts.hpp"
#include <SushiBLAS/blas/scalar_operand.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    TaskHandle Level1::rot(Tensor& x, Tensor& y, double c, double s)
    {
        const char* const op = "blas.lvl1.rot";

        Dispatch::require_dtype(y, x.dtype, op, "y");
        const Dispatch::VectorOperand vx = Dispatch::describe_vector_operand(x, op, "x");
        const Dispatch::VectorOperand vy = Dispatch::describe_vector_operand(y, op, "y");
        Dispatch::require_same_element_count(x, y, op, "x", "y");

        // x and y are each read and written, so both sit in both access sets; see modules/operations/README.md.
        OperandSet operands;
        const OperandBinding rw_x = operands.bind(x);
        const OperandBinding rw_y = operands.bind(y);
        operands.updates(x).updates(y);

        const Internal::BLASMetadata metadata =
            Internal::BLASMetadata(op, "blas.lvl1.rot"_op).scalar(c).scalar(s)
                .shape(ElementwiseShape{vx.length, x.dtype}).fixed_work(true);

        const int64_t n = vx.length;
        const int64_t incx = vx.increment;
        const int64_t incy = vy.increment;

        TaskDescription description = metadata.get();
        Dispatch::state_strided_split<Dispatch::RotPart>(
            description, operands, x.dtype, n,
            std::array<Dispatch::StridedOperand, 2>{{{rw_x, incx}, {rw_y, incy}}},
            [&](auto tag)
            {
                using Real = Kernels::RealType<typename decltype(tag)::type>;
                return Dispatch::RotationScalars<typename decltype(tag)::type>{BLASScalar(c).as<Real>(),
                                                                               BLASScalar(s).as<Real>()};
            });

        return Internal::execute_blas_task(recorder_, description, operands, x.dtype,
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps,
                const SushiRuntime::BoundOperands& pointers) -> sycl::event
            {
                using T = decltype(scalar_type);
                using Real = Kernels::RealType<T>;
                auto pX = operand_address<T>(pointers, rw_x);
                auto pY = operand_address<T>(pointers, rw_y);
                const Real c_t = BLASScalar(c).as<Real>();
                const Real s_t = BLASScalar(s).as<Real>();

                return dispatcher.run(deps,
                    [=]
                    {
                        Kernels::Reference::rot<T>(n, pX, incx, pY, incy, c_t, s_t);
                    },
                    [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                    {
                        return Kernels::SYCL::rot<T>(q2, n, pX, incx, pY, incy, c_t, s_t, deps2);
                    });
            });
    }

    TaskHandle Level1::rot(Tensor& x, Tensor& y, const Tensor& c, const Tensor& s)
    {
        const char* const op = "blas.lvl1.rot";

        Dispatch::require_real_dtype(x, op, "x", "rot");
        Dispatch::require_dtype(y, x.dtype, op, "y");
        Dispatch::require_scalar_operand(c, x.dtype, op, "c");
        Dispatch::require_scalar_operand(s, x.dtype, op, "s");
        const Dispatch::VectorOperand vx = Dispatch::describe_vector_operand(x, op, "x");
        const Dispatch::VectorOperand vy = Dispatch::describe_vector_operand(y, op, "y");
        Dispatch::require_same_element_count(x, y, op, "x", "y");

        OperandSet operands;
        const OperandBinding rw_x = operands.bind(x);
        const OperandBinding rw_y = operands.bind(y);
        const OperandBinding read_c = operands.bind(c);
        const OperandBinding read_s = operands.bind(s);
        operands.updates(x).updates(y).reads(c).reads(s);

        const Internal::BLASMetadata metadata =
            Internal::BLASMetadata(op, "blas.lvl1.rot"_op)
                .shape(ElementwiseShape{vx.length, x.dtype}).fixed_work(true);

        const int64_t n = vx.length;
        const int64_t incx = vx.increment;
        const int64_t incy = vy.increment;

        return Internal::execute_blas_task<Dispatch::Domain::Real>(
            recorder_, metadata.get(), operands, x.dtype,
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps,
                const SushiRuntime::BoundOperands& pointers) -> sycl::event
            {
                using T = decltype(scalar_type);
                auto px = operand_address<T>(pointers, rw_x);
                auto py = operand_address<T>(pointers, rw_y);
                auto pc = operand_address<const T>(pointers, read_c);
                auto ps = operand_address<const T>(pointers, read_s);

                return dispatcher.run(deps,
                    [=] { Kernels::Reference::rot<T>(n, px, incx, py, incy, pc, ps); },
                    [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                    {
                        return Kernels::SYCL::rot<T>(q2, n, px, incx, py, incy, pc, ps, deps2);
                    });
            });
    }
} // namespace SushiBLAS
