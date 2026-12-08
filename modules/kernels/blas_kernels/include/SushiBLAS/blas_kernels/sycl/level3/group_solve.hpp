/**************************************************************************/
/* group_solve.hpp                                                        */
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
 * @file group_solve.hpp
 * @brief Defines GroupSolve, the launch policy that solves a block as a work-group per stream.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/group_solve_body.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitution_group_solve.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Launches a block's solve as one work-group per stream, one work-item per step.
             * @pre group_panel_columns gives at least one column for the block on the queue's device.
             * @see kernels/README.md
             */
            struct GroupSolve
            {
                /** @brief Submits the group solve of block for every stream in [0, streams). */
                template<typename Block>
                static void launch(sycl::handler& h, const sycl::queue& queue, std::size_t streams,
                                   const Block& block)
                {
                    const std::size_t width = static_cast<std::size_t>(block.last - block.first);
                    const Detail::SubstitutionGroupSolve<Block> solve{
                        Detail::group_solve_body(h, queue, block)};
                    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(streams * width),
                                                     sycl::range<1>(width)),
                                   solve);
                }
            };
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
