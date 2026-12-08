/**************************************************************************/
/* substitution_fused_solve.hpp                                           */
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
 * @file substitution_fused_solve.hpp
 * @brief Defines SubstitutionFusedSolve, the kernel that solves a block fused with the update of the block before it.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_kernels/triangular_solve_index.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/group_solve_body.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Solves a one-vector block in work-group 0 after applying the block before
                 *        it to its steps; the other groups apply that block to the steps past it.
                 * @tparam Block A SubstitutionBlock.
                 * @pre One stream; the block before is solved; the work-groups hold one work-item
                 *      per step of the block.
                 * @see kernels/README.md
                 */
                template<typename Block>
                struct SubstitutionFusedSolve
                {
                    GroupSolveBody<Block> body; /**< The solve of the block. */
                    Block pending;              /**< The block solved before, not yet applied. */
                    Indexing::TrailingRange own;  /**< Steps of the block the pending block reaches. */
                    Indexing::TrailingRange rest; /**< Steps past the block the pending block reaches. */

                    /** @brief Applies the pending block to the work-item's step, then solves in group 0. */
                    void operator()(sycl::nd_item<1> item) const
                    {
                        const int64_t group = static_cast<int64_t>(item.get_group(0));
                        const int64_t lane = static_cast<int64_t>(item.get_local_id(0));
                        if (group == 0)
                        {
                            const int64_t s = body.block.step(lane);
                            if (s >= own.first && s < own.first + own.count)
                                pending.subtract_block_from(0, s, 0);
                            body.solve(item, Indexing::StreamId{0, 0});
                            return;
                        }

                        const int64_t items = static_cast<int64_t>(item.get_local_range(0));
                        const int64_t index = (group - 1) * items + lane;
                        if (index < rest.count)
                            pending.subtract_block_from(0, rest.first + index, 0);
                    }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
