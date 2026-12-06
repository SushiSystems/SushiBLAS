/**************************************************************************/
/* csr_row_fold.hpp                                                       */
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
 * @file csr_row_fold.hpp
 * @brief Declares csr_row_fold, the fold of the stored entries of one CSR row that the sparse kernels share.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/arithmetic/accumulator.hpp>

#include <SushiBLAS/sparse_kernels/csr_pattern.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Returns the sum of term(k) over the stored entries k of one row, in stored order.
         * @tparam T The element type whose Accumulator the sum is held in.
         * @tparam Term Callable taking the entry position k and returning an Accumulator<T>.
         * @see modules/kernels/sparse_kernels/README.md
         */
        template<typename T, typename Index, typename Term>
        [[nodiscard]] Accumulator<T> csr_row_fold(const CsrPattern<Index>& pattern, int64_t row,
                                                  const Term& term)
        {
            Accumulator<T> sum(0);
            for (int64_t k = pattern.row_begin(row); k < pattern.row_end(row); ++k)
                sum += term(k);
            return sum;
        }
    } // namespace Kernels
} // namespace SushiBLAS
