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

#include <SushiBLAS/blas_kernels/packed_cells.hpp>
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
                /** @brief Cells of one row a work-item of a rank update over Cells updates. */
                template<typename Cells>
                inline constexpr std::size_t K_RANK_UPDATE_CELLS_PER_ITEM = 4;

                /** @brief Gives a packed rank update one cell a work-item. */
                template<>
                inline constexpr std::size_t K_RANK_UPDATE_CELLS_PER_ITEM<PackedCells> = 1;

                /**
                 * @brief Records A(i, j) = Diagonal(term.row(i).update(A(i, j), j)) on the diagonal
                 *        and the update alone off it, one work-item a cell, for every cell Cells
                 *        holds in rows.
                 * @see modules/kernels/blas_kernels/README.md
                 */
                template<typename W, typename Cells, typename Term, typename Diagonal, typename T>
                void rank_update_by_cell(sycl::handler& h, const Cells& cells, const Term& term,
                                         T* a, RowRange rows)
                {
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
                        const W updated = term.row(i).update(W(ref), j);
                        ref = T((i == j) ? Diagonal::diagonal(updated) : updated);
                    });
                }

                /**
                 * @brief Records A(i, j) = Diagonal(term.row(i).update(A(i, j), j)) on the diagonal
                 *        and the update alone off it, K_RANK_UPDATE_CELLS_PER_ITEM cells of one row
                 *        a work-item, for every cell Cells holds in rows.
                 * @see modules/kernels/blas_kernels/README.md
                 */
                template<typename W, typename Cells, typename Term, typename Diagonal, typename T>
                void rank_update_by_cells(sycl::handler& h, const Cells& cells, const Term& term,
                                          T* a, RowRange rows)
                {
                    constexpr std::size_t K_CELLS = K_RANK_UPDATE_CELLS_PER_ITEM<Cells>;
                    const bool rows_slow = cells.rows_are_slow();
                    const std::size_t row_count = static_cast<std::size_t>(rows.count);
                    const std::size_t columns = rows_slow ? cells.extent1() : cells.extent0();
                    const std::size_t steps = (columns + K_CELLS - 1) / K_CELLS;
                    const int64_t first = rows.first;
                    Launch::flat_indexed_2d(h, rows_slow ? row_count : steps,
                                            rows_slow ? steps : row_count,
                                            [=](std::size_t i0, std::size_t i1)
                    {
                        // An item reads columns c, c + steps, ... of one row before it writes any.
                        const std::size_t r = rows_slow ? i0 : i1;
                        const std::size_t c = rows_slow ? i1 : i0;
                        const int64_t i = static_cast<int64_t>(r) + first;
                        bool live[K_CELLS];
                        int64_t col[K_CELLS];
                        int64_t at[K_CELLS];
                        bool any = false;
#pragma unroll
                        for (std::size_t k = 0; k < K_CELLS; ++k)
                        {
                            const std::size_t column = c + k * steps;
                            const int64_t g = static_cast<int64_t>(column);
                            const int64_t s = static_cast<int64_t>(r);
                            col[k] = (rows_slow ? cells.coord(s, g) : cells.coord(g, s)).col;
                            live[k] = column < columns && cells.holds(i, col[k]);
                            at[k] = live[k] ? cells.index(i, col[k]) : 0;
                            any = any || live[k];
                        }
                        // An item that holds no cell reads nothing, the row's factor included.
                        if (!any)
                            return;

                        const auto row = term.row(i);
                        W cell[K_CELLS];
#pragma unroll
                        for (std::size_t k = 0; k < K_CELLS; ++k)
                            cell[k] = live[k] ? W(a[at[k]]) : W{};
#pragma unroll
                        for (std::size_t k = 0; k < K_CELLS; ++k)
                        {
                            if (!live[k])
                                continue;

                            const W updated = row.update(cell[k], col[k]);
                            a[at[k]] = T((i == col[k]) ? Diagonal::diagonal(updated) : updated);
                        }
                    });
                }

                /**
                 * @brief Records A(i, j) = Diagonal(term.row(i).update(A(i, j), j)) on the diagonal
                 *        and the update alone off it, for every cell Cells holds in rows.
                 * @tparam Cells FullCells, TriangleCells or PackedCells; rows lie in its matrix, count above 0.
                 * @tparam Term RankOneTerm or RankTwoTerm, whose row updates a cell in W.
                 * @tparam Diagonal Unconjugated keeps the diagonal; Conjugated keeps its real part.
                 * @see modules/kernels/blas_kernels/README.md
                 */
                template<typename W, typename Cells, typename Term, typename Diagonal, typename T>
                void rank_update(sycl::handler& h, const Cells& cells, const Term& term, T* a,
                                 RowRange rows)
                {
                    static_assert(std::is_same<W, Accumulator<T>>::value,
                                  "A rank update is summed in Accumulator<T>.");
                    using Updated = decltype(term.row(int64_t{}).update(W{}, int64_t{}));
                    static_assert(std::is_same<Updated, W>::value,
                                  "A row of Term updates a cell in W.");
                    if constexpr (K_RANK_UPDATE_CELLS_PER_ITEM<Cells> == 1)
                        rank_update_by_cell<W, Cells, Term, Diagonal>(h, cells, term, a, rows);
                    else
                        rank_update_by_cells<W, Cells, Term, Diagonal>(h, cells, term, a, rows);
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
