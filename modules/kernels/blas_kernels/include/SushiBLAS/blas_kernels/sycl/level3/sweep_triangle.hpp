/**************************************************************************/
/* sweep_triangle.hpp                                                     */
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
 * @file sweep_triangle.hpp
 * @brief Declares sweep_triangle, which runs a triangular solve as one ticketed block sweep.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
 */

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/group_tickets.hpp>
#include <SushiBLAS/launch/kernel_group_limit.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/launch/ticketed_launch.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/chained_sweep.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/chained_sweep_plan.hpp>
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
                 * @brief Solves the triangle as one ChainedSweepKernel launch, after the opening
                 *        launch when the opening has one; nothing when the device cannot run it.
                 *
                 * A plan that does not run, cells too small for its flags and a device that neither
                 * promises progress nor counts its resident groups return nothing, and the caller
                 * runs its passes.
                 */
                template<typename T, typename Brick, typename Opening, typename Update>
                [[nodiscard]] std::optional<Device::SubmittedEvents> sweep_triangle(
                    sycl::queue& queue, const TriangleOperand<T, Brick>& triangle,
                    const RightHandSide<T>& rhs, const Opening& opening, const Update& update,
                    const Launch::TicketCells& cells, const std::vector<sycl::event>& deps)
                {
                    using Kernel = ChainedSweepKernel<T, Brick, Opening, Update>;
                    using Wide = Accumulator<T>;
                    if (!cells.holds(1))
                        return std::nullopt;
                    const Device::Profile& profile = Device::profile_for(queue);
                    const auto resident = [&](std::size_t items, std::size_t local_bytes)
                    {
                        return profile.supports_group_progress
                                   ? profile.compute_units
                                   : Launch::co_resident_groups<Kernel>(queue, items, local_bytes);
                    };
                    const ChainedSweepPlan plan = plan_chained_sweep(
                        profile, Launch::most_group_items<Kernel>(queue), triangle.order,
                        rhs.vectors, rhs.batches, sizeof(Wide), resident);
                    if (!plan.runs() || !cells.holds(plan.flags()) ||
                        plan.flags() >= static_cast<std::size_t>(Launch::K_TICKETS_GO))
                        return std::nullopt;

                    const Launch::TicketedLaunch launch = Launch::plan_ticketed_launch(
                        profile, plan.tickets(), [&]
                        {
                            return resident(plan.items(), plan.local_bytes);
                        });
                    if (launch.groups == 0)
                        return std::nullopt;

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
                    submitted.append(Launch::submit_ticketed<Kernel>(
                        queue, launch, plan.items(), previous,
                        [&](sycl::handler& h, std::uint32_t groups)
                        {
                            return Kernel(block, plan,
                                          Launch::GroupTickets(
                                              cells.counter, cells.cells,
                                              static_cast<std::uint32_t>(plan.flags()), groups),
                                          typename Kernel::Local(
                                              sycl::range<1>{plan.local_bytes / sizeof(Wide)}, h));
                        }));
                    return submitted;
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
