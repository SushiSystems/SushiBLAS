/**************************************************************************/
/* substitute_in_blocks.hpp                                               */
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
 * @file substitute_in_blocks.hpp
 * @brief Defines substitute_in_blocks, the drivers that solve a triangle in blocks.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>

#include <SushiBLAS/blas_kernels/triangular_solve_index.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangular_solve_plan.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangle_operand.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/right_hand_side.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/block_walk.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitution_block.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitution_open.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/fuses_update.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitute_passes.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitute_fused_blocks.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Solves a triangle in blocks recursively, by halves of the blocks.
                 * @tparam Solve Callable `(sycl::handler&, int64_t pass, Indexing::StepRange)`.
                 * @tparam Update Callable `(deps, StepRange solved, TrailingRange)` returning its events.
                 * @param previous The events the first launch waits on; each later one waits on the last.
                 * @return submitted, then the events of every launch, in order.
                 * @see kernels/README.md
                 */
                template<typename Solve, typename Update>
                [[nodiscard]] Device::SubmittedEvents substitute_in_blocks(
                    sycl::queue& queue, int64_t width, int64_t blocks, int64_t order,
                    int64_t reach, bool forward, std::vector<sycl::event> previous,
                    Device::SubmittedEvents submitted, const Solve& solve, const Update& update)
                {
                    const BlockWalk walk{width, blocks, order, reach, forward};
                    if (blocks > 0)
                        substitute_passes(queue, walk, 0, blocks, previous, submitted, solve,
                                          update);
                    return submitted;
                }

                /**
                 * @brief Solves a triangle in a plan's blocks: an opening launch if asked, then fused
                 *        launches where the update policy fuses, the recursive solve otherwise.
                 * @tparam SolveLauncher A solve launch policy: how a block's solve is launched.
                 * @tparam UpdateLauncher An update launch policy: how a block's update is submitted.
                 * @return The events of every launch, in order; every launch is ordered behind deps.
                 * @see kernels/README.md
                 */
                template<typename SolveLauncher, typename UpdateLauncher, typename T,
                         typename Brick, typename Opening, typename Update>
                [[nodiscard]] Device::SubmittedEvents substitute_in_blocks(
                    sycl::queue& queue, const TriangularSolvePlan& plan,
                    const TriangleOperand<T, Brick>& triangle, const RightHandSide<T>& rhs,
                    const Opening& opening, const Update& update,
                    const std::vector<sycl::event>& deps)
                {
                    const int64_t order = triangle.order;
                    const std::size_t streams = static_cast<std::size_t>(rhs.batches * rhs.vectors);
                    std::vector<sycl::event> previous = deps;
                    Device::SubmittedEvents submitted;

                    if constexpr (Opening::K_LAUNCHES)
                    {
                        const SubstitutionOpen<T> open{rhs, order};
                        const std::size_t unknowns = streams * static_cast<std::size_t>(order);
                        const sycl::event opened = queue.submit([&](sycl::handler& h)
                        {
                            h.depends_on(deps);
                            Launch::indexed(h, queue, unknowns, open);
                        });
                        previous.assign(1, opened);
                        submitted.append(opened);
                    }

                    using Block = SubstitutionBlock<T, Brick, Opening, Update>;
                    Block block{triangle, rhs, opening, update, 0, 0, false};
                    const int64_t width = plan.block_width(order);
                    const int64_t blocks = plan.block_count(order);

                    if constexpr (FusesUpdate<UpdateLauncher>::value)
                    {
                        if (UpdateLauncher::fuses(Device::profile_for(queue),
                                                  static_cast<int64_t>(streams), blocks, width,
                                                  sizeof(typename Block::Wide), sizeof(T)))
                        {
                            Block pending = block;
                            const auto launch = [&](sycl::handler& h, int64_t pass,
                                                    const Indexing::StepRange& range,
                                                    const Indexing::StepRange& earlier,
                                                    const Indexing::TrailingRange& reached)
                            {
                                block.first = range.first;
                                block.last = range.last;
                                block.opens = (pass == 0);
                                pending.first = earlier.first;
                                pending.last = earlier.last;
                                pending.opens = (pass == 1);
                                UpdateLauncher::launch(h, queue, block, pending, reached);
                            };
                            return substitute_fused_blocks(queue, width, blocks, order,
                                                           triangle.reach, triangle.forward,
                                                           std::move(previous),
                                                           std::move(submitted), launch);
                        }
                    }

                    const auto solve = [&](sycl::handler& h, int64_t pass,
                                           const Indexing::StepRange& range)
                    {
                        block.first = range.first;
                        block.last = range.last;
                        block.opens = (pass == 0);
                        SolveLauncher::launch(h, queue, streams, block);
                    };
                    // An update opens its steps exactly when its solved range starts the triangle.
                    const auto apply = [&](const std::vector<sycl::event>& after,
                                           const Indexing::StepRange& solved,
                                           const Indexing::TrailingRange& trailing)
                    {
                        block.first = solved.first;
                        block.last = solved.last;
                        block.opens = triangle.forward ? (solved.first == 0)
                                                       : (solved.last == order);
                        return UpdateLauncher::submit(queue, after, block, trailing);
                    };
                    return substitute_in_blocks(queue, width, blocks, order, triangle.reach,
                                                triangle.forward, std::move(previous),
                                                std::move(submitted), solve, apply);
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
