/**************************************************************************/
/* matrix_block_emitter.hpp                                               */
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
 * @file matrix_block_emitter.hpp
 * @brief Declares how the finished sums of a block reach the store of a product.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Hands the sums of one block to a store and drops those past the edges.
                 * @tparam Store Has `operator()(c, row, col, sum)`.
                 */
                template<typename Out, typename Store>
                struct MatrixBlockEmitter
                {
                    const Store& store; /**< Takes each finished sum. */
                    Out* c;             /**< The first element of the matrix of C. */
                    int64_t row0;       /**< The first row of the block. */
                    int64_t col0;       /**< The first column of the block. */
                    int64_t m;          /**< Rows of C. */
                    int64_t n;          /**< Columns of C. */

                    /** @brief Returns whether element (row, col) of the block lies inside C. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE bool holds(int row, int col) const
                        noexcept
                    {
                        return row0 + row < m && col0 + col < n;
                    }

                    /** @brief Stores the sum of element (row, col) of the block if C has it. */
                    SUSHIBLAS_ALWAYS_INLINE void operator()(int row, int col, float sum) const
                    {
                        if (holds(row, col))
                            store(c, row0 + row, col0 + col, Accumulator<sycl::half>(sum));
                    }
                };

                /**
                 * @brief Hands the sums of a transposed block to an emitter of the block itself.
                 * @tparam Emit A MatrixBlockEmitter.
                 */
                template<typename Emit>
                struct TransposedEmitter
                {
                    const Emit& emit; /**< Takes element (row, col) of C. */

                    /** @brief Returns whether element (col, row) of the block lies inside C. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE bool holds(int col, int row) const
                        noexcept
                    {
                        return emit.holds(row, col);
                    }

                    /** @brief Stores the sum of element (col, row) of the transposed block. */
                    SUSHIBLAS_ALWAYS_INLINE void operator()(int col, int row, float sum) const
                    {
                        emit(row, col, sum);
                    }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
