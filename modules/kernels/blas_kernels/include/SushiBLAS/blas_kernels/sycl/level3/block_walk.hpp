/**************************************************************************/
/* block_walk.hpp                                                         */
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
 * @file block_walk.hpp
 * @brief Defines BlockWalk, the diagonal blocks of a substitution in solve order.
 * @author Mustafa Garip
 */

#pragma once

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
                 * @brief Holds the diagonal blocks of a substitution in solve order and the steps a
                 *        run of them reaches.
                 * @see kernels/README.md
                 */
                struct BlockWalk
                {
                    int64_t width = 1;    /**< Steps per block. */
                    int64_t blocks = 1;   /**< Blocks that cover the order. */
                    int64_t order = 0;    /**< Steps of the substitution. */
                    int64_t reach = 0;    /**< Later steps one solved step is subtracted from, at most. */
                    bool forward = true;  /**< Whether the blocks run top down. */

                    /** @brief Returns the steps of the block solved on pass `pass`. */
                    [[nodiscard]] Indexing::StepRange block(int64_t pass) const noexcept
                    {
                        return Indexing::solve_block(pass, blocks, width, order, forward);
                    }

                    /** @brief Returns the steps of the blocks solved on passes [from, to). */
                    [[nodiscard]] Indexing::StepRange span(int64_t from, int64_t to) const noexcept
                    {
                        const Indexing::StepRange a = block(from);
                        const Indexing::StepRange b = block(to - 1);
                        return Indexing::StepRange{(a.first < b.first) ? a.first : b.first,
                                                   (a.last > b.last) ? a.last : b.last};
                    }

                    /** @brief Returns the steps of rest that the solved steps reach, nearest first. */
                    [[nodiscard]] Indexing::TrailingRange reached(
                        const Indexing::StepRange& solved,
                        const Indexing::StepRange& rest) const noexcept
                    {
                        const int64_t remaining =
                            forward ? rest.last - solved.last : solved.first - rest.first;
                        const int64_t count = (remaining < reach) ? remaining : reach;
                        return Indexing::TrailingRange{forward ? solved.last : solved.first - count,
                                                       count};
                    }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
