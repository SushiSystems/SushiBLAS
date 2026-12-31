/**************************************************************************/
/* lu_blocked.hpp                                                         */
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
 * @file lu_blocked.hpp
 * @brief Defines the blocked LU factor: panels staged in local memory, pivots found group-wide.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/SOLVERS_AND_SIGNAL.md
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/no_contraction.hpp>
#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/linalg_kernels/lu_index.hpp>
#include <SushiBLAS/linalg_kernels/lu_panel_plan.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Factors one matrix a work-group: each panel of columns is staged in local
                 *        memory and factored there, then the columns right of it take the panel's
                 *        updates in ascending step order, so every element gets the rank-one bits.
                 * @see docs/design/PUBLIC_SEAM/SOLVERS_AND_SIGNAL.md
                 */
                template<typename T>
                class LuBlockedFactor
                {
                    public:
                        /** @brief Holds a local array of elements. */
                        using LocalValues = sycl::local_accessor<T, 1>;

                        /** @brief Holds a local array of row indices. */
                        using LocalRows = sycl::local_accessor<std::uint32_t, 1>;

                        /** @brief Holds the steps whose factors a trailing tile loads at once. */
                        static constexpr std::size_t K_DEPTH_BATCH = 4;

                        /** @brief Holds the row a sub-group reports when it scanned no row. */
                        static constexpr std::uint32_t K_NO_ROW =
                            std::numeric_limits<std::uint32_t>::max();

                        /**
                         * @brief Takes the batch, its order, the panel width and the local arrays
                         *        lu_panel_local_bytes counts.
                         */
                        LuBlockedFactor(T* matrices, std::uint32_t* pivots,
                                        std::uint32_t* singular, std::size_t n, std::size_t width,
                                        LocalValues panel, LocalValues magnitudes, LocalRows rows,
                                        LocalRows steps)
                            : matrices_(matrices), pivots_(pivots), singular_(singular), n_(n),
                              width_(width), stride_(width + 1), panel_(panel),
                              magnitudes_(magnitudes), rows_(rows), steps_(steps)
                        {

                        }

                        /** @brief Factors the matrix of the item's work-group in place. */
                        void operator()(sycl::nd_item<1> it) const
                        {
                            const std::size_t b = it.get_group(0);
                            T* a = matrices_ + b * n_ * n_;
                            std::uint32_t* p = pivots_ + b * n_;
                            const T threshold =
                                Indexing::lu_threshold(n_, largest_magnitude(it, a));
                            for (std::size_t k0 = 0; k0 < n_; k0 += width_)
                            {
                                const std::size_t w = std::min(width_, n_ - k0);
                                move_panel<true>(it, a, k0, w);
                                sycl::group_barrier(it.get_group());
                                offer_candidates(it, k0, 0, k0);
                                const std::size_t done = factor_panel(it, p, k0, w, threshold);
                                sycl::group_barrier(it.get_group());
                                finish_panel(it, a, k0, w, done);
                                if (done < w)
                                {
                                    fail(it, b, p, k0 + done);
                                    return;
                                }
                            }
                            if (it.get_local_id(0) == 0)
                                singular_[b] = 0U;
                        }

                    private:
                        /** @brief Returns max|a| over the matrix, a NaN left out, on every item. */
                        T largest_magnitude(const sycl::nd_item<1>& it, const T* a) const
                        {
                            const std::size_t group = it.get_local_range(0);
                            T largest = T(0);
                            const std::size_t count = n_ * n_;
                            for (std::size_t e = it.get_local_id(0); e < count; e += group)
                            {
                                const T magnitude = Indexing::lu_magnitude(a[e]);
                                if (magnitude > largest)
                                    largest = magnitude;
                            }
                            return sycl::reduce_over_group(it.get_group(), largest,
                                                           sycl::maximum<T>());
                        }

                        /** @brief Returns the panel cell @p r rows below its top in column @p c. */
                        T& cell(std::size_t r, std::size_t c) const
                        {
                            return panel_[r * stride_ + c];
                        }

                        /** @brief Copies the panel between the matrix and local memory. */
                        template<bool K_INTO_LOCAL>
                        void move_panel(const sycl::nd_item<1>& it, T* a, std::size_t k0,
                                        std::size_t w) const
                        {
                            const std::size_t group = it.get_local_range(0);
                            const std::size_t rows_at_once = std::max<std::size_t>(group / w, 1);
                            const std::size_t lid = it.get_local_id(0);
                            if (lid >= rows_at_once * w)
                                return;
                            const std::size_t c = lid % w;
                            for (std::size_t i = k0 + lid / w; i < n_; i += rows_at_once)
                            {
                                if constexpr (K_INTO_LOCAL)
                                    cell(i - k0, c) = a[i * n_ + k0 + c];
                                else
                                    a[i * n_ + k0 + c] = cell(i - k0, c);
                            }
                        }

                        /**
                         * @brief Factors the staged panel at @p k0 and returns its finished steps,
                         *        fewer than @p w when a pivot is not above @p threshold.
                         */
                        std::size_t factor_panel(const sycl::nd_item<1>& it, std::uint32_t* p,
                                                 std::size_t k0, std::size_t w, T threshold) const
                        {
                            for (std::size_t s = 0; s < w; ++s)
                            {
                                sycl::group_barrier(it.get_group());
                                const Indexing::LuPivot<T> best = choose_pivot(it, k0, s);
                                if (!Indexing::lu_pivot_usable(best.magnitude, threshold))
                                    return s;
                                swap_pivot(it, p, k0, s, w, best.row);
                                sycl::group_barrier(it.get_group());
                                eliminate(it, k0, s, w);
                            }
                            return w;
                        }

                        /**
                         * @brief Offers, a sub-group's best at a time, the first row of largest
                         *        magnitude in panel column @p s among the item's rows from
                         *        @p first down, as lu_pivot_search would, for a barrier to publish.
                         */
                        void offer_candidates(const sycl::nd_item<1>& it, std::size_t k0,
                                              std::size_t s, std::size_t first) const
                        {
                            T magnitude = T(-1);
                            std::uint32_t row = K_NO_ROW;
                            // Rows ascend, so a strict comparison keeps the lowest row of a tie.
                            const std::size_t group = it.get_local_range(0);
                            for (std::size_t i = first + it.get_local_id(0); i < n_; i += group)
                            {
                                const T candidate = Indexing::lu_magnitude(cell(i - k0, s));
                                if (candidate > magnitude)
                                {
                                    magnitude = candidate;
                                    row = static_cast<std::uint32_t>(i);
                                }
                            }
                            const sycl::sub_group sg = it.get_sub_group();
                            const T top =
                                sycl::reduce_over_group(sg, magnitude, sycl::maximum<T>());
                            const std::uint32_t lowest =
                                sycl::reduce_over_group(sg, magnitude == top ? row : K_NO_ROW,
                                                        sycl::minimum<std::uint32_t>());
                            if (sg.leader())
                            {
                                magnitudes_[sg.get_group_linear_id()] = top;
                                rows_[sg.get_group_linear_id()] = lowest;
                            }
                        }

                        /**
                         * @brief Returns the first row of largest magnitude in panel column @p s
                         *        from its diagonal down, as lu_pivot_search does, on every
                         *        item, from the candidates the last barrier published.
                         */
                        Indexing::LuPivot<T> choose_pivot(const sycl::nd_item<1>& it,
                                                          std::size_t k0, std::size_t s) const
                        {
                            const std::size_t k = k0 + s;
                            const sycl::sub_group sg = it.get_sub_group();
                            const T diagonal = Indexing::lu_magnitude(cell(s, s));
                            if (sycl::isnan(diagonal))
                                return Indexing::LuPivot<T>{k, diagonal};
                            Indexing::LuPivot<T> best{rows_[0], magnitudes_[0]};
                            for (std::size_t q = 1; q < sg.get_group_linear_range(); ++q)
                            {
                                if (magnitudes_[q] > best.magnitude ||
                                    (magnitudes_[q] == best.magnitude && rows_[q] < best.row))
                                    best = Indexing::LuPivot<T>{rows_[q], magnitudes_[q]};
                            }
                            return best;
                        }

                        /** @brief Records step @p s's pivot and swaps its row in. */
                        void swap_pivot(const sycl::nd_item<1>& it, std::uint32_t* p,
                                        std::size_t k0, std::size_t s, std::size_t w,
                                        std::size_t row) const
                        {
                            const std::size_t lid = it.get_local_id(0);
                            if (lid == 0)
                            {
                                p[k0 + s] = static_cast<std::uint32_t>(row);
                                steps_[s] = static_cast<std::uint32_t>(row);
                            }
                            if (row == k0 + s)
                                return;
                            for (std::size_t c = lid; c < w; c += it.get_local_range(0))
                            {
                                const T held = cell(s, c);
                                cell(s, c) = cell(row - k0, c);
                                cell(row - k0, c) = held;
                            }
                        }

                        /**
                         * @brief Scales column @p s under its pivot, updates the panel and offers
                         *        the candidates of column s + 1 from the rows it updated.
                         */
                        void eliminate(const sycl::nd_item<1>& it, std::size_t k0, std::size_t s,
                                       std::size_t w) const
                        {
                            SB_FP_CONTRACT_OFF
                            const T inverse = T(1) / cell(s, s);
                            for (std::size_t i = k0 + s + 1 + it.get_local_id(0); i < n_;
                                 i += it.get_local_range(0))
                            {
                                const T multiplier = cell(i - k0, s) * inverse;
                                cell(i - k0, s) = multiplier;
                                for (std::size_t c = s + 1; c < w; ++c)
                                {
                                    const T product = multiplier * cell(s, c);
                                    cell(i - k0, c) -= product;
                                }
                            }
                            if (s + 1 < w)
                                offer_candidates(it, k0, s + 1, k0 + s + 1);
                        }

                        /**
                         * @brief Writes the panel back after its first @p done steps, swaps their
                         *        rows in every other column, and gives the columns right of the
                         *        panel those steps' updates.
                         */
                        SUSHIBLAS_ALWAYS_INLINE void finish_panel(const sycl::nd_item<1>& it, T* a,
                                                                  std::size_t k0, std::size_t w,
                                                                  std::size_t done) const
                        {
                            move_panel<false>(it, a, k0, w);
                            const std::size_t group = it.get_local_range(0);
                            for (std::size_t j = it.get_local_id(0); j < n_; j += group)
                            {
                                if (j >= k0 && j < k0 + w)
                                    continue;
                                swap_rows_of_column(a, j, k0, done);
                                if (j >= k0 + w)
                                    solve_upper_rows(a, j, k0, done);
                            }
                            sycl::group_barrier(it.get_group());
                            update_trailing(it, a, k0, w, done);
                            sycl::group_barrier(it.get_group());
                        }

                        /** @brief Swaps column @p j's rows as the first @p done steps did. */
                        void swap_rows_of_column(T* a, std::size_t j, std::size_t k0,
                                                 std::size_t done) const
                        {
                            for (std::size_t s = 0; s < done; ++s)
                            {
                                const std::size_t row = steps_[s];
                                if (row == k0 + s)
                                    continue;
                                const T held = a[(k0 + s) * n_ + j];
                                a[(k0 + s) * n_ + j] = a[row * n_ + j];
                                a[row * n_ + j] = held;
                            }
                        }

                        /**
                         * @brief Solves column @p j's panel rows against the steps above each,
                         *        holding the rows in registers from one batch of loads.
                         */
                        SUSHIBLAS_ALWAYS_INLINE void solve_upper_rows(T* a, std::size_t j,
                                                                      std::size_t k0,
                                                                      std::size_t done) const
                        {
                            SB_FP_CONTRACT_OFF
                            constexpr std::size_t K_ROWS = Indexing::K_LU_PANEL_WIDTH;
                            T rows[K_ROWS];
                            #pragma unroll
                            for (std::size_t t = 0; t < K_ROWS; ++t)
                                rows[t] = t < done ? a[(k0 + t) * n_ + j] : T(0);
                            #pragma unroll
                            for (std::size_t t = 1; t < K_ROWS; ++t)
                            {
                                #pragma unroll
                                for (std::size_t s = 0; s < K_ROWS; ++s)
                                {
                                    if (s < t && t < done)
                                    {
                                        const T product = cell(t, s) * rows[s];
                                        rows[t] -= product;
                                    }
                                }
                            }
                            #pragma unroll
                            for (std::size_t t = 1; t < K_ROWS; ++t)
                            {
                                if (t < done)
                                    a[(k0 + t) * n_ + j] = rows[t];
                            }
                        }

                        /**
                         * @brief Gives the cells below the panel's first @p done rows and right of
                         *        the panel those steps' updates, a tile of cells an item at a time.
                         */
                        void update_trailing(const sycl::nd_item<1>& it, T* a, std::size_t k0,
                                             std::size_t w, std::size_t done) const
                        {
                            const std::size_t group = it.get_local_range(0);
                            const std::size_t across = std::min(Indexing::K_LU_TILE_COLUMNS, group);
                            const std::size_t down = group / across;
                            const std::size_t lid = it.get_local_id(0);
                            constexpr std::size_t K_TILE = Indexing::K_LU_TILE;
                            const std::size_t step_rows = down * K_TILE;
                            const std::size_t step_columns = across * K_TILE;
                            const std::size_t first_row = k0 + done + (lid / across) * K_TILE;
                            const std::size_t first_column = k0 + w + (lid % across) * K_TILE;
                            for (std::size_t i0 = first_row; i0 < n_; i0 += step_rows)
                            {
                                for (std::size_t j0 = first_column; j0 < n_; j0 += step_columns)
                                    update_tile(a, k0, done, i0, j0);
                            }
                        }

                        /** @brief Updates the tile at @p i0, @p j0 by the first @p done steps. */
                        void update_tile(T* a, std::size_t k0, std::size_t done, std::size_t i0,
                                         std::size_t j0) const
                        {
                            SB_FP_CONTRACT_OFF
                            constexpr std::size_t K_TILE = Indexing::K_LU_TILE;
                            const std::size_t rows = std::min(K_TILE, n_ - i0);
                            const std::size_t columns = std::min(K_TILE, n_ - j0);
                            T sums[K_TILE][K_TILE];
                            #pragma unroll
                            for (std::size_t r = 0; r < K_TILE; ++r)
                            {
                                #pragma unroll
                                for (std::size_t c = 0; c < K_TILE; ++c)
                                {
                                    const bool inside = r < rows && c < columns;
                                    sums[r][c] = inside ? a[(i0 + r) * n_ + j0 + c] : T(0);
                                }
                            }
                            // A step past done holds zero factors, and x - 0 * 0 is x in every bit.
                            for (std::size_t s0 = 0; s0 < done; s0 += K_DEPTH_BATCH)
                            {
                                T left[K_DEPTH_BATCH][K_TILE];
                                T up[K_DEPTH_BATCH][K_TILE];
                                #pragma unroll
                                for (std::size_t d = 0; d < K_DEPTH_BATCH; ++d)
                                {
                                    const std::size_t s = s0 + d;
                                    #pragma unroll
                                    for (std::size_t r = 0; r < K_TILE; ++r)
                                        left[d][r] =
                                            s < done && r < rows ? cell(i0 + r - k0, s) : T(0);
                                    #pragma unroll
                                    for (std::size_t c = 0; c < K_TILE; ++c)
                                        up[d][c] = s < done && c < columns
                                                       ? a[(k0 + s) * n_ + j0 + c]
                                                       : T(0);
                                }
                                #pragma unroll
                                for (std::size_t d = 0; d < K_DEPTH_BATCH; ++d)
                                {
                                    #pragma unroll
                                    for (std::size_t r = 0; r < K_TILE; ++r)
                                    {
                                        #pragma unroll
                                        for (std::size_t c = 0; c < K_TILE; ++c)
                                        {
                                            const T product = left[d][r] * up[d][c];
                                            sums[r][c] -= product;
                                        }
                                    }
                                }
                            }
                            #pragma unroll
                            for (std::size_t r = 0; r < K_TILE; ++r)
                            {
                                #pragma unroll
                                for (std::size_t c = 0; c < K_TILE; ++c)
                                {
                                    if (r < rows && c < columns)
                                        a[(i0 + r) * n_ + j0 + c] = sums[r][c];
                                }
                            }
                        }

                        /** @brief Marks matrix @p b singular at step @p k, rows on unswapped. */
                        void fail(const sycl::nd_item<1>& it, std::size_t b, std::uint32_t* p,
                                  std::size_t k) const
                        {
                            const std::size_t group = it.get_local_range(0);
                            for (std::size_t i = k + it.get_local_id(0); i < n_; i += group)
                                p[i] = static_cast<std::uint32_t>(i);
                            if (it.get_local_id(0) == 0)
                                singular_[b] = 1U;
                        }

                        /// @brief The batch's matrices, row-major, back to back.
                        T* matrices_;
                        /// @brief The pivots of each matrix, n a matrix.
                        std::uint32_t* pivots_;
                        /// @brief One flag a matrix: 1 when its factor stopped on a small pivot.
                        std::uint32_t* singular_;
                        /// @brief The order of each matrix.
                        std::size_t n_;
                        /// @brief The columns of a panel.
                        std::size_t width_;
                        /// @brief The elements from one panel row to the next: one past the width.
                        std::size_t stride_;
                        /// @brief The panel's rows from its top down, padded to stride_.
                        LocalValues panel_;
                        /// @brief The largest magnitude each sub-group found.
                        LocalValues magnitudes_;
                        /// @brief The first row of that magnitude each sub-group found.
                        LocalRows rows_;
                        /// @brief The pivot row of each step of the panel.
                        LocalRows steps_;
                };
            } // namespace Detail

            /**
             * @brief Factors each of @p batch matrices with the blocked factor, one work-group of
             *        @p group items a matrix and panels of @p width columns.
             * @pre @p width is lu_panel_width for @p n and @p group on @p q's device, above zero.
             * @see docs/design/PUBLIC_SEAM/SOLVERS_AND_SIGNAL.md
             */
            template<typename T>
            sycl::event lu_factor_blocked(sycl::queue& q, T* matrices, std::uint32_t* pivots,
                                          std::uint32_t* singular, std::size_t n,
                                          std::size_t batch, std::size_t width, std::size_t group,
                                          const std::vector<sycl::event>& deps)
            {
                using Factor = Detail::LuBlockedFactor<T>;
                return q.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    typename Factor::LocalValues panel(sycl::range<1>(n * (width + 1)), h);
                    typename Factor::LocalValues magnitudes(sycl::range<1>(group), h);
                    typename Factor::LocalRows rows(sycl::range<1>(group), h);
                    typename Factor::LocalRows steps(sycl::range<1>(width), h);
                    const sycl::nd_range<1> range(sycl::range<1>(batch * group),
                                                  sycl::range<1>(group));
                    h.parallel_for(range, Factor(matrices, pivots, singular, n, width, panel,
                                                 magnitudes, rows, steps));
                });
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
