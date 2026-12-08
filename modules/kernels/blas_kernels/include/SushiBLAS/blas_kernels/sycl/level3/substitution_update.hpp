/**************************************************************************/
/* substitution_update.hpp                                                */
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
 * @file substitution_update.hpp
 * @brief Defines SubstitutionUpdate, the kernel that applies a solved block to one unknown outside it.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <SushiBLAS/blas_kernels/triangular_solve_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Applies one solved diagonal block to the running value of one unknown
                 *        outside it.
                 * @tparam Block A SubstitutionBlock.
                 * @see kernels/README.md
                 */
                template<typename Block>
                struct SubstitutionUpdate
                {
                    Block block;                      /**< The solved block. */
                    Indexing::TrailingRange trailing; /**< The steps updated. */

                    /** @brief Updates the unsolved unknown that index names. */
                    void operator()(std::size_t index) const
                    {
                        // The index that moves one element of b runs innermost.
                        const Indexing::UpdateUnknown unknown = Indexing::update_unknown(
                            static_cast<int64_t>(index), trailing, block.rhs.vectors,
                            block.rhs.step_stride == 1);
                        block.subtract_block_from(unknown.batch, unknown.step, unknown.vector);
                    }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
