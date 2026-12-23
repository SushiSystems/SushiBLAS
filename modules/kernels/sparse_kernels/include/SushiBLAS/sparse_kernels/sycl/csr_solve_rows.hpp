/**************************************************************************/
/* csr_solve_rows.hpp                                                     */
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
 * @file csr_solve_rows.hpp
 * @brief Declares CsrSolveRows, which reads the rows of A from its CSR arrays.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/sparse_kernels/csr_pattern.hpp>
#include <SushiBLAS/sparse_kernels/sycl/solve_row.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Reads the rows of an untransposed CSR matrix, each in storage order.
             * @see modules/kernels/sparse_kernels/README.md
             */
            template<typename T, typename Index>
            struct CsrSolveRows
            {
                CsrPattern<Index> pattern; /**< The rows, row offsets and column indices of A. */
                const T* values = nullptr; /**< The stored values of A. */

                /** @brief Returns the rows of A. */
                [[nodiscard]] int64_t order() const noexcept
                {
                    return pattern.rows;
                }

                /** @brief Returns where the entries of row @p s lie. */
                [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE SolveRow row(int64_t s) const noexcept
                {
                    const int64_t first = pattern.row_begin(s);
                    return SolveRow{first, pattern.row_end(s) - first};
                }

                /** @brief Returns entry @p k of @p row. */
                [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE SolveTerm<T> term(const SolveRow& row,
                                                                        int64_t k) const noexcept
                {
                    return SolveTerm<T>{pattern.column(row.first + k), values[row.first + k]};
                }
            };
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
