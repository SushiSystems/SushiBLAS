/**************************************************************************/
/* solve_row.hpp                                                          */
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
 * @file solve_row.hpp
 * @brief Defines SolveRow and SolveTerm, what a sparse solve reads of one row of op(A).
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /** @brief Holds where the stored entries of one row of op(A) lie. */
            struct SolveRow
            {
                int64_t first = 0; /**< The storage position of the row's first entry. */
                int64_t count = 0; /**< The stored entries of the row. */
            };

            /** @brief Holds one stored entry of a row of op(A). */
            template<typename T>
            struct SolveTerm
            {
                int64_t column = 0; /**< The column of op(A) the entry sits in. */
                T value{};          /**< The entry of op(A). */
            };
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
