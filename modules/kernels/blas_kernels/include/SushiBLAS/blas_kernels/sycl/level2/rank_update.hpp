/**************************************************************************/
/* rank_update.hpp                                                        */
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
 * @file rank_update.hpp
 * @brief Defines rank_update, the one kernel of GER, SYR, SYR2, SPR and SPR2 and their Hermitian siblings.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>

#include <SushiBLAS/blas_kernels/rank_update_index.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/row_product.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Records A(i, j) = Diagonal(A(i, j) + term(i, j)) on the diagonal and
                 *        A(i, j) + term(i, j) off it, for every cell Cells holds in rows.
                 * @tparam Cells FullCells, TriangleCells or PackedCells; rows lie in its matrix, count above 0.
                 * @tparam Term RankOneTerm or RankTwoTerm, returning W.
                 * @tparam Diagonal Unconjugated keeps the diagonal; Conjugated keeps its real part.
                 * @see modules/kernels/blas_kernels/README.md
                 */
                template<typename W, typename Cells, typename Term, typename Diagonal, typename T>
                void rank_update(sycl::handler& h, const Cells& cells, const Term& term, T* a,
                                 RowRange rows)
                {
                    static_assert(std::is_same<W, Accumulator<T>>::value,
                                  "A rank update is summed in Accumulator<T>.");
                    static_assert(std::is_same<decltype(term(int64_t{}, int64_t{})), W>::value,
                                  "Term returns the term of a cell in W.");

                    const bool rows_slow = cells.rows_are_slow();
                    const std::size_t row_count = static_cast<std::size_t>(rows.count);
                    const int64_t first = rows.first;
                    Launch::flat_indexed_2d(h, rows_slow ? row_count : cells.extent0(),
                                            rows_slow ? cells.extent1() : row_count,
                                            [=](std::size_t i0, std::size_t i1)
                    {
                        const Indexing::GridCoord at = cells.coord(static_cast<int64_t>(i0),
                                                                   static_cast<int64_t>(i1));
                        const int64_t i = at.row + first;
                        const int64_t j = at.col;
                        if (!cells.holds(i, j))
                            return;

                        T& ref = a[cells.index(i, j)];
                        const W updated = W(ref) + term(i, j);
                        ref = T((i == j) ? Diagonal::diagonal(updated) : updated);
                    });
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
