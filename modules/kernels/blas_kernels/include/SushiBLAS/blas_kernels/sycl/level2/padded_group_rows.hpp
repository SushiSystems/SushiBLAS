/**************************************************************************/
/* padded_group_rows.hpp                                                  */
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
 * @file padded_group_rows.hpp
 * @brief Declares PaddedGroupRows, the row-product shape that folds a fixed count of terms per row per work-group, zero past the window.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_kernels/matrix_vector_index.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/row_reduction.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Folds terms [0, length) of each row in one work-group through
                 *        reduce_rows_by_group; term t is column first + t of the window.
                 * @see modules/kernels/blas_kernels/README.md
                 */
                struct PaddedGroupRows
                {
                    std::size_t width = 0; /**< Work-items per row, from row_reduction_width. */
                    int64_t length = 0;    /**< Terms folded per row: the longest window. */

                    /**
                     * @brief Records the fold of every row into a handler.
                     * @tparam Terms RowTerms of the brick.
                     * @tparam Store A store called as store(y, row, 0, sum).
                     * @pre width is above zero and rows is above zero.
                     */
                    template<typename W, typename Terms, typename Store, typename T>
                    void launch(sycl::handler& h, int64_t rows, const Terms& terms,
                                const Store& store, T* y) const
                    {
                        reduce_rows_by_group<W>(h, rows, length, width,
                            [=](int64_t row, W sum, int64_t term) -> W
                            {
                                const Indexing::RowWindow columns = terms.window(row);
                                const int64_t k = columns.first + term;
                                if (k >= columns.last)
                                    return sum;
                                SUSHIBLAS_INLINE_CALL return terms.accumulate(sum, row, k);
                            },
                            [=](int64_t row, W sum)
                            {
                                SUSHIBLAS_INLINE_CALL store(y, row, int64_t{0}, sum);
                            });
                    }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
