/**************************************************************************/
/* substitute_passes.hpp                                                  */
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
 * @file substitute_passes.hpp
 * @brief Defines substitute_passes, the recursive solve of a run of block passes by halves.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>

#include <SushiBLAS/blas_kernels/triangular_solve_index.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/block_walk.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Solves passes [from, to) by halves: the first half, one update of the second
                 *        half by the first, then the second half; one pass is one solve launch.
                 * @see kernels/README.md
                 */
                template<typename Solve, typename Update>
                void substitute_passes(sycl::queue& queue, const BlockWalk& walk, int64_t from,
                                       int64_t to, std::vector<sycl::event>& previous,
                                       Device::SubmittedEvents& submitted, const Solve& solve,
                                       const Update& update)
                {
                    if (to - from == 1)
                    {
                        const Indexing::StepRange range = walk.block(from);
                        const sycl::event solved = queue.submit([&](sycl::handler& h)
                        {
                            h.depends_on(previous);
                            SUSHIBLAS_INLINE_CALL solve(h, from, range);
                        });
                        previous.assign(1, solved);
                        submitted.append(solved);
                        return;
                    }

                    const int64_t middle = from + (to - from) / 2;
                    substitute_passes(queue, walk, from, middle, previous, submitted, solve, update);

                    const Indexing::StepRange solved = walk.span(from, middle);
                    const Indexing::TrailingRange trailing =
                        walk.reached(solved, walk.span(middle, to));
                    if (trailing.count > 0)
                    {
                        const Device::SubmittedEvents updated = update(previous, solved, trailing);
                        previous.assign(1, static_cast<sycl::event>(updated));
                        submitted.append(updated);
                    }

                    substitute_passes(queue, walk, middle, to, previous, submitted, solve, update);
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
