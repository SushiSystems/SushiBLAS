/**************************************************************************/
/* csc_solve_rows.hpp                                                     */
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
 * @file csc_solve_rows.hpp
 * @brief Declares CscSolveRows, which reads the rows of a transposed A from its column view.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>

#include <SushiBLAS/sparse_kernels/sycl/csc_view.hpp>
#include <SushiBLAS/sparse_kernels/sycl/solve_row.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Reads the rows of op(A), the transpose of a CSR matrix or its conjugate:
             *        row s is column s of the view, taken in the order the solve reaches its rows.
             * @see modules/kernels/sparse_kernels/README.md
             */
            template<typename T>
            struct CscSolveRows
            {
                CscView<T> view;         /**< The columns of A, each by ascending row. */
                bool conjugated = false; /**< Whether op(A) conjugates its entries. */
                bool descending = false; /**< Whether the solve runs from the last row up. */

                /** @brief Returns the rows of op(A). */
                [[nodiscard]] int64_t order() const noexcept
                {
                    return view.cols;
                }

                /** @brief Returns where the entries of row @p s of op(A) lie. */
                [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE SolveRow row(int64_t s) const noexcept
                {
                    const auto first = static_cast<int64_t>(view.starts[s]);
                    return SolveRow{first, static_cast<int64_t>(view.starts[s + 1]) - first};
                }

                /** @brief Returns entry @p k of @p row in solve order. */
                [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE SolveTerm<T> term(const SolveRow& row,
                                                                        int64_t k) const noexcept
                {
                    const CscEntry<T> entry =
                        view.entries[row.first + (descending ? row.count - 1 - k : k)];
                    return SolveTerm<T>{static_cast<int64_t>(entry.row),
                                        conjugate_if(conjugated, entry.value)};
                }
            };
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
