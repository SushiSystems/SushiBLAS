/**************************************************************************/
/* row_terms.hpp                                                          */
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
 * @file row_terms.hpp
 * @brief Declares RowTerms, the windows and the terms op(A)(row, k) * x(k) a row product folds.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/arithmetic/multiply_add.hpp>

#include <SushiBLAS/blas_kernels/matrix_vector_index.hpp>
#include <SushiBLAS/blas_kernels/row_span.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Returns the window of local row row of op(A), read through a brick, and adds
                 *        each term `W(op(A)(first + row, k)) * W(x(k))` to a running sum.
                 * @tparam W The type a row is summed in: Accumulator<T>.
                 * @tparam Brick A matrix brick with a cursor.
                 * @see modules/kernels/blas_kernels/README.md
                 */
                template<typename W, typename Brick, typename T>
                struct RowTerms
                {
                    /** @brief Names the cursor that walks a row of the brick. */
                    using Cursor = typename Brick::Cursor;

                    Brick brick;          /**< How op(A) is read. */
                    const T* a = nullptr; /**< The stored matrix. */
                    const T* x = nullptr; /**< The vector multiplied. */
                    int64_t incx = 1;     /**< Distance between consecutive elements of x. */
                    int64_t cols = 0;     /**< Columns of op(A). */
                    int64_t first = 0;    /**< The row of op(A) that local row 0 stands for. */

                    /** @brief Returns the window of a row with a cursor on its first column. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE RowSpan<Cursor> span(int64_t row) const
                    {
                        return brick.window(first + row, cols);
                    }

                    /** @brief Returns the window of a row as first and one past last column. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE Indexing::RowWindow window(
                        int64_t row) const
                    {
                        const RowSpan<Cursor> columns = brick.window(first + row, cols);
                        return Indexing::RowWindow{columns.first, columns.last()};
                    }

                    /**
                     * @brief Returns a cursor of a row standing on column k.
                     * @pre k lies inside the window of the row.
                     */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE Cursor cursor(int64_t row,
                                                                        int64_t k) const
                    {
                        return brick.cursor(first + row, k);
                    }

                    /** @brief Moves a cursor of a row from column k to column k + 1. */
                    SUSHIBLAS_ALWAYS_INLINE void advance(Cursor& walk, int64_t row,
                                                         int64_t k) const
                    {
                        brick.advance(walk, first + row, k);
                    }

                    /**
                     * @brief Returns sum plus the term of column k in a row, read by its
                     *        coordinates, the product fused into the sum.
                     */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE W accumulate(W sum, int64_t row,
                                                                       int64_t k) const
                    {
                        return Kernels::Detail::multiply_add(W(brick.at(a, first + row, k)),
                                                             W(x[k * incx]), sum);
                    }

                    /**
                     * @brief Returns sum plus the term of column k in a row, read where the cursor
                     *        stands, the product fused into the sum: four FMAs for a complex term.
                     */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE W accumulate(W sum, int64_t row,
                                                                       int64_t k,
                                                                       const Cursor& walk) const
                    {
                        return Kernels::Detail::multiply_add(W(brick.at(a, first + row, k, walk)),
                                                             W(x[k * incx]), sum);
                    }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
