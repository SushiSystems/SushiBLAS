/**************************************************************************/
/* band_sweep.hpp                                                         */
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
 * @file band_sweep.hpp
 * @brief Declares BandSweepKernel, which solves a banded triangle in one work-group a vector.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/substitution/running_solution.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/band_sweep_plan.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/off_diagonal_brick.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/staged_row.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitution_block.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/window_solve.hpp>
#include <SushiBLAS/blas_kernels/triangular_solve_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Solves a banded triangle one window of rows after another, each row
                 *        subtracting its earlier windows' terms in solve order, the last one's
                 *        values from local memory, before the window is solved.
                 * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
                 */
                template<typename T, typename Brick, typename Opening, typename Update>
                class BandSweepKernel
                {
                    public:
                        /** @brief Holds the terms a row loads before it uses any of them. */
                        static constexpr std::int32_t K_STAGE_LOADS = 8;

                        /** @brief Names the block whose operands, opening and update it reads. */
                        using Block = SubstitutionBlock<T, Brick, Opening, Update>;

                        /** @brief Names the type a running value is carried in. */
                        using Wide = Accumulator<T>;

                        /** @brief Names the local memory: the window's terms and solved values. */
                        using Local = sycl::local_accessor<Wide, 1>;

                        /** @brief Binds the solve, its plan and the local memory. */
                        BandSweepKernel(const Block& block, const BandSweepPlan& plan,
                                        Local local) noexcept
                            : block_(block), local_(local),
                              rows_(static_cast<std::int32_t>(plan.rows))
                        {

                        }

                        /** @brief Solves the vector of the group's stream, window by window. */
                        SUSHIBLAS_ALWAYS_INLINE void operator()(sycl::nd_item<1> item) const
                        {
                            const sycl::group<1> group = item.get_group();
                            const auto r = static_cast<std::int32_t>(item.get_local_id(0));
                            const Indexing::StreamId stream = Indexing::split_stream(
                                static_cast<int64_t>(item.get_group(0)), block_.rhs.vectors);
                            const RunningSolution<T> X = block_.rhs.solution(stream.batch);
                            const int64_t order = block_.triangle.order;

                            LoadedRow row = load_row(stream, X, r);
                            for (int64_t w0 = 0; w0 < order; w0 += rows_)
                            {
                                const auto rb = static_cast<std::int32_t>(
                                    order - w0 < rows_ ? order - w0 : rows_);
                                const std::uint64_t steps =
                                    row.owns ? chunk_steps(static_cast<std::int32_t>(
                                                               row.from > w0 ? row.from - w0 : 0),
                                                           r)
                                             : 0U;
                                const int64_t target = block_.rhs.index(row.s, stream.vector);
                                const bool owns = row.owns;
                                Wide sum = gather(row, stream, X, w0, r);
                                const typename Block::Divisor pivot(row.diagonal);
                                // The next window's terms are in flight while this one solves.
                                row = load_row(stream, X, w0 + rows_ + r);
                                sycl::group_barrier(group);
                                sum = solve_window(item, StagedRow<Wide>{local_, at(r, 0), steps},
                                                   solved_at(0), rb, pivot, block_.update, sum);
                                if (owns)
                                    X.set(target, sum);
                                sycl::group_barrier(group);
                            }
                        }

                    private:
                        /** @brief Holds what an item reads of one row from global memory. */
                        struct LoadedRow
                        {
                            bool owns = false;       /**< Whether the triangle has the row. */
                            int64_t s = 0;           /**< The row's step. */
                            int64_t from = 0;        /**< The first solve position it reads. */
                            Wide sum = Wide(0);      /**< Its right-hand side. */
                            Wide diagonal = Wide(1); /**< Its diagonal. */
                            Wide terms[K_STAGE_LOADS]; /**< Its first terms. */
                        };

                        /** @brief Names the positions of one batch of terms. */
                        using Batch = std::make_integer_sequence<std::int32_t, K_STAGE_LOADS>;

                        /** @brief Loads the row at position @p p, none past the last one. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE LoadedRow
                        load_row(const Indexing::StreamId& stream, const RunningSolution<T>& X,
                                 int64_t p) const noexcept
                        {
                            LoadedRow row;
                            row.owns = p < block_.triangle.order;
                            if (!row.owns)
                                return row;
                            const T* A = block_.triangle.matrix(stream.batch);
                            row.s = step(p);
                            row.from = first_position(row.s);
                            row.sum = block_.opening.running(
                                block_.rhs.entry(stream.batch), X,
                                block_.rhs.index(row.s, stream.vector), true);
                            row.diagonal = block_.diagonal(A, row.s);
                            load_terms(row, A, row.from, p, Batch{});
                            return row;
                        }

                        /** @brief Loads the row's terms at positions @p first + U before @p own. */
                        template<std::int32_t... U>
                        SUSHIBLAS_ALWAYS_INLINE void load_terms(
                            LoadedRow& row, const T* A, int64_t first, int64_t own,
                            std::integer_sequence<std::int32_t, U...>) const noexcept
                        {
                            const auto& below = OffDiagonalBrick<Brick>::of(block_.triangle.brick);
                            ((row.terms[U] = first + U < own
                                                 ? Wide(below.at(A, row.s, step(first + U)))
                                                 : Wide(0)),
                             ...);
                        }

                        /** @brief Returns the step solved at position @p p of the solve order. */
                        [[nodiscard]] int64_t step(int64_t p) const noexcept
                        {
                            return block_.triangle.forward ? p : block_.triangle.order - 1 - p;
                        }

                        /** @brief Returns the first position of the solve order row @p s reads. */
                        [[nodiscard]] int64_t first_position(int64_t s) const noexcept
                        {
                            return block_.triangle.forward
                                       ? block_.first_in_block(s)
                                       : block_.triangle.order - block_.end_in_block(s);
                        }

                        /** @brief Returns the solved value at position @p p, before window w0. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE Wide solved_before(
                            const RunningSolution<T>& X, int64_t v, int64_t p,
                            int64_t w0) const noexcept
                        {
                            // The last window's values stay in local memory until this one solves.
                            if (p >= w0 - rows_)
                                return local_[solved_at(static_cast<std::int32_t>(p - w0 + rows_))];
                            return X.get(block_.rhs.index(step(p), v));
                        }

                        /**
                         * @brief Returns the row's right-hand side less its terms before window
                         *        @p w0, in solve order, and stages the ones inside the window.
                         */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE Wide gather(
                            LoadedRow& row, const Indexing::StreamId& stream,
                            const RunningSolution<T>& X, int64_t w0,
                            std::int32_t r) const noexcept
                        {
                            Wide sum = row.sum;
                            const int64_t own = row.owns ? w0 + r : row.from;
                            for (int64_t first = row.from; first < own; first += K_STAGE_LOADS)
                            {
                                if (first > row.from)
                                    load_terms(row, block_.triangle.matrix(stream.batch), first,
                                               own, Batch{});
                                use_terms(sum, row, X, stream.vector, w0, r, first, Batch{});
                            }
                            return sum;
                        }

                        /** @brief Uses the loaded terms at positions @p first + U, in order. */
                        template<std::int32_t... U>
                        SUSHIBLAS_ALWAYS_INLINE void use_terms(
                            Wide& sum, const LoadedRow& row, const RunningSolution<T>& X,
                            int64_t v, int64_t w0, std::int32_t r, int64_t first,
                            std::integer_sequence<std::int32_t, U...>) const noexcept
                        {
                            (use_term(sum, X, row.terms[U], r, v, w0, first + U), ...);
                        }

                        /** @brief Subtracts a term before window @p w0 or stages one inside it. */
                        SUSHIBLAS_ALWAYS_INLINE void use_term(
                            Wide& sum, const RunningSolution<T>& X, Wide term, std::int32_t r,
                            int64_t v, int64_t w0, int64_t p) const noexcept
                        {
                            if (p >= w0 + r)
                                return;
                            if (p < w0)
                                block_.update.subtract(sum, term, solved_before(X, v, p, w0));
                            else
                                local_[at(r, static_cast<std::int32_t>(p - w0))] = term;
                        }

                        /** @brief Returns the local offset of the term of window row r at c. */
                        [[nodiscard]] std::int32_t at(std::int32_t r, std::int32_t c) const noexcept
                        {
                            return r * (rows_ + 1) + c;
                        }

                        /** @brief Returns the local offset of the solved value of window row r. */
                        [[nodiscard]] std::int32_t solved_at(std::int32_t r) const noexcept
                        {
                            return rows_ * (rows_ + 1) + r;
                        }

                        /// @brief The triangle, the right-hand side, the opening and the update.
                        Block block_;

                        /// @brief The window's terms, then its solved values.
                        Local local_;

                        /// @brief Rows of a window, a power of two.
                        std::int32_t rows_;
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
