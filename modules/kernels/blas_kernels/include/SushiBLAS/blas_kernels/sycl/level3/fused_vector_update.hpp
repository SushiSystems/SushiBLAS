/**************************************************************************/
/* fused_vector_update.hpp                                                */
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
 * @file fused_vector_update.hpp
 * @brief Defines FusedVectorUpdate, the update policy that fuses a one-vector update into the next block's solve.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>

#include <SushiBLAS/blas_kernels/triangular_solve_index.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/group_solve_body.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/planned_fusion.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitution_fused_solve.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Launches a one-vector solve's update inside the solve of the next block where
             *        Gate allows it, and through Unfused otherwise.
             * @tparam Unfused An update launch policy.
             * @tparam Gate A type with PlannedFusion's static fuses.
             * @see kernels/README.md
             */
            template<typename Unfused, typename Gate = PlannedFusion>
            struct FusedVectorUpdate
            {
                /** @brief Submits the update of the steps trailing names through Unfused. */
                template<typename Block>
                [[nodiscard]] static Device::SubmittedEvents submit(
                    sycl::queue& queue, const std::vector<sycl::event>& deps, const Block& block,
                    const Indexing::TrailingRange& trailing)
                {
                    return Unfused::submit(queue, deps, block, trailing);
                }

                /** @brief Returns whether Gate fuses a solve of these streams, blocks and widths. */
                [[nodiscard]] static bool fuses(const Device::Profile& profile, int64_t streams,
                                                int64_t blocks, int64_t width,
                                                std::size_t wide_bytes,
                                                std::size_t element_bytes) noexcept
                {
                    return Gate::fuses(profile, streams, blocks, width, wide_bytes, element_bytes);
                }

                /**
                 * @brief Submits the solve of block fused with the update of pending, which
                 *        reaches the steps reached names.
                 * @pre One stream; pending is solved; group_panel_columns gives a column for block.
                 */
                template<typename Block>
                static void launch(sycl::handler& h, const sycl::queue& queue, const Block& block,
                                   const Block& pending, const Indexing::TrailingRange& reached)
                {
                    const int64_t width = block.last - block.first;
                    const Indexing::FusedUpdateRanges split = Indexing::fused_update_ranges(
                        Indexing::StepRange{block.first, block.last}, reached,
                        block.triangle.forward);

                    // Every group gets the solve's local arrays: SYCL sizes them per launch.
                    const std::size_t groups =
                        1 + static_cast<std::size_t>((split.rest.count + width - 1) / width);
                    const std::size_t local = static_cast<std::size_t>(width);
                    const Detail::SubstitutionFusedSolve<Block> fused{
                        Detail::group_solve_body(h, queue, block), pending, split.own, split.rest};
                    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(groups * local),
                                                     sycl::range<1>(local)),
                                   fused);
                }
            };
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
