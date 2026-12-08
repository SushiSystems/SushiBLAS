/**************************************************************************/
/* compile_substitute_triangle.cpp                                        */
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
 * @file compile_substitute_triangle.cpp
 * @brief Checks at compile time that substitute_triangle returns the events of its launches; no test runner lists it.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/submitted_events.hpp>

#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/indexed_solve.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/indexed_update.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/right_hand_side.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/scaled_opening.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitute_triangle.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangle_operand.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangular_solve_plan.hpp>

namespace SushiBLAS
{
    namespace SK = Kernels::SYCL;

    namespace
    {
        /** @brief Names the dense double triangle the check passes. */
        using Triangle = SK::TriangleOperand<double, Kernels::DenseBrick>;
    } // namespace

    static_assert(
        std::is_same_v<
            decltype(SK::Detail::substitute_triangle<SK::IndexedSolve, SK::IndexedUpdate>(
                std::declval<sycl::queue&>(), std::declval<const SK::TriangularSolvePlan&>(),
                std::declval<const Triangle&>(), false,
                std::declval<const SK::RightHandSide<double>&>(),
                std::declval<const SK::ScaledOpening<double>&>(),
                std::declval<const std::vector<sycl::event>&>())),
            Device::SubmittedEvents>,
        "a driver returns the events of its launches");
} // namespace SushiBLAS
