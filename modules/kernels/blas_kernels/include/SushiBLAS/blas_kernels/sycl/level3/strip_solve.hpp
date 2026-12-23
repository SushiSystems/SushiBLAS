/**************************************************************************/
/* strip_solve.hpp                                                        */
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
 * @file strip_solve.hpp
 * @brief Declares StripSolve, the launch policy of a diagonal block solved in strips of rows.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/strip_solve_plan.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitution_strip_solve.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Launches a block's solve as one work-group per K_STRIP_GROUP_VECTORS vectors
             *        of a batch entry, a work-item per strip of rows and pair of vectors.
             * @pre solves_block_by_strips holds for the block on the queue's device.
             * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
             */
            struct StripSolve
            {
                /** @brief Submits the strip solve of @p block for every vector of every entry. */
                template<typename Block>
                static void launch(sycl::handler& h, const sycl::queue&, std::size_t,
                                   const Block& block)
                {
                    using T = typename Block::Element;
                    using W = typename Block::Wide;
                    const int64_t width = block.last - block.first;
                    const int64_t per_entry =
                        (block.rhs.vectors + K_STRIP_GROUP_VECTORS - 1) / K_STRIP_GROUP_VECTORS;
                    const std::size_t items = strip_solve_items(width);
                    const std::size_t groups =
                        static_cast<std::size_t>(per_entry * block.rhs.batches);
                    const std::size_t steps = static_cast<std::size_t>(width);
                    const std::size_t terms = steps * (steps + 1) / 2;
                    const Detail::SubstitutionStripSolve<Block> solve(
                        block, sycl::local_accessor<T, 1>(sycl::range<1>(terms), h),
                        sycl::local_accessor<W, 1>(
                            sycl::range<1>(static_cast<std::size_t>(2 * K_STRIP_ROWS *
                                                                    K_STRIP_GROUP_VECTORS)),
                            h),
                        per_entry);
                    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(groups * items),
                                                     sycl::range<1>(items)),
                                   solve);
                }
            };
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
