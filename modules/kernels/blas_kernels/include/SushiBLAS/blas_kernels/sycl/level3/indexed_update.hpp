/**************************************************************************/
/* indexed_update.hpp                                                     */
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
 * @file indexed_update.hpp
 * @brief Defines IndexedUpdate, the update policy that submits a work-item per unknown it reaches.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>

#include <SushiBLAS/blas_kernels/triangular_solve_index.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitution_update.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Launches a block's trailing update as one work-item per unknown it reaches,
             *        each folding the block's terms of its row in the serial solve's order.
             * @see kernels/README.md
             */
            struct IndexedUpdate
            {
                /** @brief Submits the update of the steps trailing names, ordered behind deps. */
                template<typename Block>
                [[nodiscard]] static Device::SubmittedEvents submit(
                    sycl::queue& queue, const std::vector<sycl::event>& deps, const Block& block,
                    const Indexing::TrailingRange& trailing)
                {
                    const std::size_t unknowns = static_cast<std::size_t>(
                        block.rhs.batches * block.rhs.vectors * trailing.count);
                    const Detail::SubstitutionUpdate<Block> update{block, trailing};
                    return queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        Launch::indexed(h, queue, unknowns, update);
                    });
                }
            };
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
