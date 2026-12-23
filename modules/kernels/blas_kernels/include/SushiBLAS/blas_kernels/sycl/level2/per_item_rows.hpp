/**************************************************************************/
/* per_item_rows.hpp                                                      */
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
 * @file per_item_rows.hpp
 * @brief Declares PerItemRows, the row-product shape that folds one row per work-item in ascending column order.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Folds each row in one work-item, ascending over its window from W(0),
                 *        the cursor advanced after every term, then stores the sum once.
                 * @see modules/kernels/blas_kernels/README.md
                 */
                struct PerItemRows
                {
                    Launch::Shape1D plan; /**< The geometry, as Launch::plan_scalar gives it for the rows. */

                    /**
                     * @brief Records the fold of every row into a handler.
                     * @tparam Terms RowTerms of the brick.
                     * @tparam Store A store called as store(y, row, 0, sum).
                     */
                    template<typename W, typename Terms, typename Store, typename T>
                    void launch(sycl::handler& h, int64_t rows, const Terms& terms,
                                const Store& store, T* y) const
                    {
                        Launch::indexed(h, plan, static_cast<std::size_t>(rows),
                                        [=](std::size_t item)
                        {
                            const int64_t row = static_cast<int64_t>(item);
                            auto columns = terms.span(row);

                            W sum(0);
                            for (int64_t k = columns.first; k < columns.last(); ++k)
                            {
                                SUSHIBLAS_INLINE_CALL sum = terms.accumulate(sum, row, k,
                                                                             columns.cursor);
                                terms.advance(columns.cursor, row, k);
                            }
                            SUSHIBLAS_INLINE_CALL store(y, row, int64_t{0}, sum);
                        });
                    }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
