/**************************************************************************/
/* planned_solve.hpp                                                      */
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
 * @file planned_solve.hpp
 * @brief Defines PlannedSolve, the launch policy that follows the solve launch the device plan names.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/solve_launch.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/group_solve.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/lane_solve.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/strip_solve.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/strip_solve_plan.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Launches a block's solve as choose_solve_launch names: GroupSolve, LaneSolve
             *        or Serial, and StripSolve for LaneSolve's block of a whole triangle.
             * @tparam Serial IndexedSolve or SingleTaskSolve.
             * @see kernels/README.md
             */
            template<typename Serial>
            struct PlannedSolve
            {
                /** @brief Submits the solve of block for every stream in [0, streams). */
                template<typename Block>
                static void launch(sycl::handler& h, const sycl::queue& queue, std::size_t streams,
                                   const Block& block)
                {
                    const Device::Profile& profile = Device::profile_for(queue);
                    const int64_t width = block.last - block.first;
                    const SolveLaunch chosen = choose_solve_launch(
                        profile, static_cast<int64_t>(streams), width,
                        sizeof(typename Block::Wide), sizeof(typename Block::Element));
                    const bool whole = block.triangle.reach >= block.triangle.order;
                    if (chosen == SolveLaunch::Group)
                        GroupSolve::launch(h, queue, streams, block);
                    else if (chosen == SolveLaunch::Lanes && whole &&
                             solves_block_by_strips(profile, width, sizeof(typename Block::Wide),
                                                    sizeof(typename Block::Element)))
                        StripSolve::launch(h, queue, streams, block);
                    else if (chosen == SolveLaunch::Lanes)
                        LaneSolve::launch(h, queue, streams, block);
                    else
                        Serial::launch(h, queue, streams, block);
                }
            };
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
