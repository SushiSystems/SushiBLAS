/**************************************************************************/
/* triangular_solve.hpp                                                   */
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
 * @file triangular_solve.hpp
 * @brief Defines the one-vector solve TBSV and TPSV run through the blocked substitution.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/group_tickets.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>

#include <SushiBLAS/blas_kernels/access_brick.hpp>
#include <SushiBLAS/blas_kernels/band_brick.hpp>
#include <SushiBLAS/blas_kernels/packed_brick.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/band_sweep_plan.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/blocked_substitution.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/sweep_band.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangular_plan.hpp>
#include <SushiBLAS/blas_kernels/unit_diagonal.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Solves op(A) * x = b in place, as a sweep on cells or in planned blocks.
                 * @tparam Access BandAccess or PackedAccess of op(A).
                 * @param reach Later rows one solved row is subtracted from, at most.
                 * @param work (n - 1) * incx + 1 elements if RunningSolution<T> needs them.
                 * @return The events of every launch, in order; every launch is ordered behind deps.
                 * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
                 */
                template<typename T, typename Access>
                [[nodiscard]] Device::SubmittedEvents triangular_solve(
                    sycl::queue& queue, const TriangularSolvePlan& plan, const Access& access,
                    bool op_upper, bool unit_diag, int64_t n, int64_t reach, const T* a, T* x,
                    int64_t incx, Accumulator<T>* work, const std::vector<sycl::event>& deps,
                    const Launch::TicketCells& cells)
                {
                    const TriangleOperand<T, AccessBrick<Access>> triangle{
                        AccessBrick<Access>{access}, a, 0, n, reach, !op_upper};
                    const RightHandSide<T> rhs{x, incx, 0, 1, 0, 1, work, 0};
                    return substitute_triangle<PlannedSolve<SingleTaskSolve>,
                                               FusedVectorUpdate<IndexedUpdate>>(
                        queue, plan, triangle, unit_diag, rhs, InPlaceOpening<T>{}, deps, cells);
                }

                /**
                 * @brief Solves a band op(A) * x = b in place as one band sweep under @p plan.
                 * @param reach The band's off-diagonals; plan_band_sweep accepted it.
                 * @pre plan runs for @p n, @p reach and one stream on the queue's device.
                 * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
                 */
                template<typename T, typename Access>
                [[nodiscard]] Device::SubmittedEvents band_solve(sycl::queue& queue,
                                                     const BandSweepPlan& plan,
                                                     const Access& access, bool op_upper,
                                                     bool unit_diag, int64_t n, int64_t reach,
                                                     const T* a, T* x, int64_t incx,
                                                     Accumulator<T>* work,
                                                     const std::vector<sycl::event>& deps)
                {
                    using Brick = AccessBrick<Access>;
                    const RightHandSide<T> rhs{x, incx, 0, 1, 0, 1, work, 0};
                    if (!unit_diag)
                    {
                        const TriangleOperand<T, Brick> triangle{
                            Brick{access}, a, 0, n, reach, !op_upper};
                        return sweep_band(queue, plan, triangle, rhs, InPlaceOpening<T>{},
                                          RunningSubtraction{}, deps);
                    }
                    const TriangleOperand<T, UnitDiagonal<Brick>> unit{
                        UnitDiagonal<Brick>{Brick{access}}, a, 0, n, reach, !op_upper};
                    return sweep_band(queue, plan, unit, rhs, InPlaceOpening<T>{},
                                      RunningSubtraction{}, deps);
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
