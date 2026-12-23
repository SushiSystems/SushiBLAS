/**************************************************************************/
/* substitute_triangle.hpp                                                */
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
 * @file substitute_triangle.hpp
 * @brief Defines substitute_triangle, the driver that wraps the brick in UnitDiagonal when the diagonal is one.
 * @author Mustafa Garip
 */

#pragma once

#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/group_tickets.hpp>

#include <SushiBLAS/blas_kernels/unit_diagonal.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangular_solve_plan.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangle_operand.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/right_hand_side.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/running_subtraction.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitute_in_blocks.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/sweep_triangle.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Solves through substitute_in_blocks, the brick wrapped in UnitDiagonal
                 *        when the diagonal is one.
                 * @tparam SolveLauncher A solve launch policy: how a block's solve is launched.
                 * @tparam UpdateLauncher An update launch policy: how a block's update is submitted.
                 * @see kernels/README.md
                 */
                template<typename SolveLauncher, typename UpdateLauncher, typename T,
                         typename Brick, typename Opening>
                [[nodiscard]] Device::SubmittedEvents substitute_triangle(
                    sycl::queue& queue, const TriangularSolvePlan& plan,
                    const TriangleOperand<T, Brick>& triangle, bool unit_diag,
                    const RightHandSide<T>& rhs, const Opening& opening,
                    const std::vector<sycl::event>& deps)
                {
                    if (!unit_diag)
                        return substitute_in_blocks<SolveLauncher, UpdateLauncher>(
                            queue, plan, triangle, rhs, opening, RunningSubtraction{}, deps);

                    const TriangleOperand<T, UnitDiagonal<Brick>> unit{
                        UnitDiagonal<Brick>{triangle.brick}, triangle.a, triangle.batch_stride,
                        triangle.order, triangle.reach, triangle.forward};
                    return substitute_in_blocks<SolveLauncher, UpdateLauncher>(
                        queue, plan, unit, rhs, opening, RunningSubtraction{}, deps);
                }

                /**
                 * @brief Solves as one block sweep on the ticket cells of @p cells where the
                 *        device runs it, else through substitute_in_blocks as above.
                 * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
                 */
                template<typename SolveLauncher, typename UpdateLauncher, typename T,
                         typename Brick, typename Opening>
                [[nodiscard]] Device::SubmittedEvents substitute_triangle(
                    sycl::queue& queue, const TriangularSolvePlan& plan,
                    const TriangleOperand<T, Brick>& triangle, bool unit_diag,
                    const RightHandSide<T>& rhs, const Opening& opening,
                    const std::vector<sycl::event>& deps, const Launch::TicketCells& cells)
                {
                    if (!unit_diag)
                    {
                        if (auto swept = sweep_triangle(queue, triangle, rhs, opening,
                                                        RunningSubtraction{}, cells, deps))
                            return std::move(*swept);
                        return substitute_triangle<SolveLauncher, UpdateLauncher>(
                            queue, plan, triangle, unit_diag, rhs, opening, deps);
                    }

                    const TriangleOperand<T, UnitDiagonal<Brick>> unit{
                        UnitDiagonal<Brick>{triangle.brick}, triangle.a, triangle.batch_stride,
                        triangle.order, triangle.reach, triangle.forward};
                    if (auto swept = sweep_triangle(queue, unit, rhs, opening,
                                                    RunningSubtraction{}, cells, deps))
                        return std::move(*swept);
                    return substitute_triangle<SolveLauncher, UpdateLauncher>(
                        queue, plan, triangle, unit_diag, rhs, opening, deps);
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
