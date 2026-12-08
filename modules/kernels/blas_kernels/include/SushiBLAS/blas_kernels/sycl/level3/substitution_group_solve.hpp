/**************************************************************************/
/* substitution_group_solve.hpp                                           */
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
 * @file substitution_group_solve.hpp
 * @brief Defines SubstitutionGroupSolve, the kernel that solves one stream per work-group.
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
                 * @brief Solves one diagonal block for one right-hand-side vector per work-group.
                 * @tparam Block A SubstitutionBlock.
                 * @pre The work-group holds one work-item per step of the block.
                 * @see kernels/README.md
                 */
                template<typename Block>
                struct SubstitutionGroupSolve
                {
                    GroupSolveBody<Block> body; /**< The solve of one stream in one group. */

                    /** @brief Solves the step the work-item owns, for the stream its group names. */
                    void operator()(sycl::nd_item<1> item) const
                    {
                        body.solve(item, Indexing::split_stream(
                                             static_cast<int64_t>(item.get_group(0)),
                                             body.block.rhs.vectors));
                    }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
