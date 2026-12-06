/**************************************************************************/
/* row_span.hpp                                                           */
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
 * @file row_span.hpp
 * @brief Declares RowSpan, the columns of one row a matrix brick folds and the cursor that walks them.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Holds the first column of a row window, its column count and a cursor on its
         *        first column.
         * @tparam Cursor The cursor type of the brick that returned the window.
         * @see modules/kernels/blas_kernels/README.md
         */
        template<typename Cursor>
        struct RowSpan
        {
            int64_t first = 0; /**< The first column of the window. */
            int64_t count = 0; /**< Columns in the window; zero when the row holds none. */
            Cursor cursor{};   /**< A cursor standing on column first. */

            /** @brief Returns one past the last column of the window. */
            [[nodiscard]] constexpr int64_t last() const noexcept
            {
                return first + count;
            }
        };
    } // namespace Kernels
} // namespace SushiBLAS
