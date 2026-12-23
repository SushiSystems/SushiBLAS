/**************************************************************************/
/* sweep_band.hpp                                                         */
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
 * @file sweep_band.hpp
 * @brief Declares sweep_band, which solves a banded triangle as one BandSweepKernel launch.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
 */

#pragma once

#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/band_sweep.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/band_sweep_plan.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/right_hand_side.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitution_open.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangle_operand.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Solves the triangle as one BandSweepKernel launch under @p plan, after
                 *        the opening launch when the opening has one.
                 * @pre plan runs, and its streams are the vectors of every batch entry of rhs.
                 * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
                 */
                template<typename T, typename Brick, typename Opening, typename Update>
                [[nodiscard]] Device::SubmittedEvents sweep_band(
                    sycl::queue& queue, const BandSweepPlan& plan,
                    const TriangleOperand<T, Brick>& triangle, const RightHandSide<T>& rhs,
                    const Opening& opening, const Update& update,
                    const std::vector<sycl::event>& deps)
                {
                    using Kernel = BandSweepKernel<T, Brick, Opening, Update>;
                    using Wide = Accumulator<T>;
                    std::vector<sycl::event> previous = deps;
                    Device::SubmittedEvents submitted;
                    if constexpr (Opening::K_LAUNCHES)
                    {
                        const sycl::event opened = submit_open(queue, rhs, triangle.order, deps);
                        previous.assign(1, opened);
                        submitted.append(opened);
                    }
                    const typename Kernel::Block block{
                        triangle, rhs, opening, update, 0, triangle.order, true};
                    submitted.append(queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(previous);
                        const Kernel kernel(block, plan,
                                            typename Kernel::Local(
                                                sycl::range<1>{plan.local_bytes / sizeof(Wide)},
                                                h));
                        h.parallel_for(sycl::nd_range<1>{plan.launch_items(), plan.items()},
                                       kernel);
                    }));
                    return submitted;
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
