/**************************************************************************/
/* substitute_fused_blocks.hpp                                            */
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
 * @file substitute_fused_blocks.hpp
 * @brief Defines substitute_fused_blocks, the driver that runs one fused launch per block.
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
                 * @brief Runs one launch per block: its solve and the update of the block before it.
                 * @tparam Launch Callable `(sycl::handler&, int64_t pass, StepRange block,
                 *         StepRange pending, TrailingRange reached)`; reached is empty on pass 0.
                 * @param previous The events the first launch waits on; each later one waits on the last.
                 * @return submitted, then the event of every launch, in order.
                 * @see kernels/README.md
                 */
                template<typename Launch>
                [[nodiscard]] Device::SubmittedEvents substitute_fused_blocks(
                    sycl::queue& queue, int64_t width, int64_t blocks, int64_t order,
                    int64_t reach, bool forward, std::vector<sycl::event> previous,
                    Device::SubmittedEvents submitted, const Launch& launch)
                {
                    const BlockWalk walk{width, blocks, order, reach, forward};
                    Indexing::StepRange pending{};
                    for (int64_t pass = 0; pass < blocks; ++pass)
                    {
                        const Indexing::StepRange range = walk.block(pass);
                        const Indexing::TrailingRange reached =
                            (pass > 0) ? Indexing::trailing_range(pending, order, reach, forward)
                                       : Indexing::TrailingRange{range.first, 0};

                        const sycl::event solved = queue.submit([&](sycl::handler& h)
                        {
                            h.depends_on(previous);
                            SUSHIBLAS_INLINE_CALL launch(h, pass, range, pending, reached);
                        });
                        previous.assign(1, solved);
                        submitted.append(solved);
                        pending = range;
                    }

                    return submitted;
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
