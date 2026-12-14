/**************************************************************************/
/* lane_solve.hpp                                                         */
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
 * @file lane_solve.hpp
 * @brief Defines LaneSolve, the launch policy that solves a block as a work-item per vector.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/solve_launch.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/solve_local_memory.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitution_lane_solve.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Launches a block's solve as one work-group per group of vectors of a batch
             *        entry, one work-item per vector.
             * @pre lane_panel_rows gives at least one row for the block on the queue's device.
             * @see kernels/README.md
             */
            struct LaneSolve
            {
                /** @brief Submits the lane solve of block for every stream in [0, streams). */
                template<typename Block>
                static void launch(sycl::handler& h, const sycl::queue& queue, std::size_t,
                                   const Block& block)
                {
                    using T = typename Block::Element;
                    using W = typename Block::Wide;
                    const Device::Profile& profile = Device::profile_for(queue);
                    const int64_t width = block.last - block.first;
                    int64_t rows = lane_panel_rows(profile, width, sizeof(T));
                    int64_t lanes = static_cast<int64_t>(lane_solve_vectors(profile));
                    const std::size_t budget = solve_local_budget(profile);
                    const int64_t min_lanes = static_cast<int64_t>(K_LANE_SOLVE_MIN_VECTORS);
                    if (lanes > min_lanes)
                    {
                        const std::size_t wide_cache = local_array_bytes(
                            static_cast<std::size_t>(width) * static_cast<std::size_t>(lanes + 1),
                            sizeof(W));
                        const bool fills_device =
                            block.rhs.vectors * block.rhs.batches >=
                            static_cast<int64_t>(profile.compute_units) * min_lanes;
                        if (fills_device || wide_cache >= budget)
                            lanes = min_lanes;
                    }

                    const int64_t per_entry = (block.rhs.vectors + lanes - 1) / lanes;
                    const std::size_t groups =
                        static_cast<std::size_t>(per_entry * block.rhs.batches);

                    const std::size_t cache_elems =
                        static_cast<std::size_t>(width) * static_cast<std::size_t>(lanes + 1);
                    const std::size_t cache_bytes = local_array_bytes(cache_elems, sizeof(W));
                    bool cache_x = false;
                    if (budget > cache_bytes)
                    {
                        const std::size_t pitch_bytes =
                            (static_cast<std::size_t>(width) + 1) * sizeof(T);
                        const int64_t rem_rows =
                            static_cast<int64_t>((budget - cache_bytes) / pitch_bytes);
                        if (rem_rows >= 4)
                        {
                            cache_x = true;
                            if (rem_rows < rows)
                                rows = rem_rows;
                        }
                    }

                    const std::size_t staged = lane_solve_local(rows, width);
                    const Detail::SubstitutionLaneSolve<Block> solve{
                        block, sycl::local_accessor<T, 1>(sycl::range<1>(staged), h),
                        sycl::local_accessor<W, 1>(sycl::range<1>(cache_x ? cache_elems : 1), h),
                        rows, per_entry, cache_x};
                    const std::size_t local = static_cast<std::size_t>(lanes);
                    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(groups * local),
                                                     sycl::range<1>(local)),
                                   solve);
                }
            };
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
