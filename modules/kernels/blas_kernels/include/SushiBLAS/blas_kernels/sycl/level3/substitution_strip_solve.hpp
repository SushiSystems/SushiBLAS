/**************************************************************************/
/* substitution_strip_solve.hpp                                           */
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
 * @file substitution_strip_solve.hpp
 * @brief Declares SubstitutionStripSolve, which solves a diagonal block in strips of rows.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/arithmetic/prepared_divisor.hpp>
#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/substitution/running_solution.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/strip_solve_plan.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Solves one diagonal block for a group of vectors of one batch entry, a
                 *        strip of K_STRIP_ROWS rows at a time, each pair subtracting its terms
                 *        in solve order as the lane solve does.
                 * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
                 */
                template<typename Block>
                class SubstitutionStripSolve
                {
                    public:
                        /** @brief Names the element type. */
                        using T = typename Block::Element;

                        /** @brief Names the type a running value is carried in. */
                        using W = typename Block::Wide;

                        /** @brief Holds the rows one work-item holds. */
                        static constexpr std::int32_t K_ROWS =
                            static_cast<std::int32_t>(K_STRIP_ROWS);

                        /** @brief Holds the vectors one work-item holds. */
                        static constexpr std::int32_t K_VECTORS =
                            static_cast<std::int32_t>(K_STRIP_ITEM_VECTORS);

                        /** @brief Holds the vectors one work-group holds. */
                        static constexpr std::int32_t K_GROUP_VECTORS =
                            static_cast<std::int32_t>(K_STRIP_GROUP_VECTORS);

                        /** @brief Holds the terms an item loads before it stores any of them. */
                        static constexpr std::int32_t K_STAGE_LOADS = 16;

                        /** @brief Holds the work-items of one strip. */
                        static constexpr std::int32_t K_PER_STRIP =
                            static_cast<std::int32_t>(K_STRIP_ITEMS_PER_STRIP);

                        /** @brief Binds the block, its staged triangle and the solved strips. */
                        SubstitutionStripSolve(const Block& block,
                                               sycl::local_accessor<T, 1> triangle,
                                               sycl::local_accessor<W, 1> strips,
                                               int64_t groups_per_entry) noexcept
                            : block_(block), triangle_(triangle), strips_(strips),
                              groups_per_entry_(groups_per_entry)
                        {

                        }

                        /** @brief Solves the block for the vectors of the group's batch entry. */
                        void operator()(sycl::nd_item<1> item) const
                        {
                            const sycl::group<1> group = item.get_group();
                            const std::int32_t id = static_cast<std::int32_t>(item.get_local_id(0));
                            const std::int32_t i = id / K_PER_STRIP;
                            const std::int32_t pair = id % K_PER_STRIP;
                            const int64_t g = static_cast<int64_t>(item.get_group(0));
                            const int64_t batch = g / groups_per_entry_;
                            const int64_t v0 = (g % groups_per_entry_) * K_STRIP_GROUP_VECTORS +
                                               pair * K_VECTORS;
                            const std::int32_t width =
                                static_cast<std::int32_t>(block_.last - block_.first);
                            const RunningSolution<T> X = block_.rhs.solution(batch);

                            stage(block_.triangle.matrix(batch),
                                  id, static_cast<std::int32_t>(item.get_local_range(0)), width);

                            W sum[K_ROWS][K_VECTORS];
                            #pragma unroll
                            for (std::int32_t r = 0; r < K_ROWS; ++r)
                            {
                                #pragma unroll
                                for (std::int32_t e = 0; e < K_VECTORS; ++e)
                                {
                                    const std::int32_t p = i * K_ROWS + r;
                                    sum[r][e] = owns(p, v0 + e, width)
                                                    ? block_.opening.running(
                                                          block_.rhs.entry(batch), X,
                                                          block_.rhs.index(block_.step(p), v0 + e),
                                                          block_.opens)
                                                    : W(0);
                                }
                            }
                            sycl::group_barrier(group);

                            PreparedDivisor<W> pivots[K_ROWS];
                            #pragma unroll
                            for (std::int32_t r = 0; r < K_ROWS; ++r)
                            {
                                const std::int32_t p = i * K_ROWS + r;
                                if (p < width)
                                    pivots[r] = PreparedDivisor<W>(W(triangle_[packed(p, p)]));
                            }

                            const std::int32_t strips = static_cast<std::int32_t>(
                                strip_count(static_cast<int64_t>(width)));
                            for (std::int32_t k = 0; k < strips; ++k)
                            {
                                const std::int32_t buffer = (k & 1) * K_ROWS * K_GROUP_VECTORS;
                                if (i == k)
                                    solve_strip(sum, pivots, i, pair, v0, width, buffer);
                                sycl::group_barrier(group);
                                if (i > k)
                                    subtract_strip(sum, i, pair, v0, width, k, buffer);
                            }

                            #pragma unroll
                            for (std::int32_t r = 0; r < K_ROWS; ++r)
                            {
                                #pragma unroll
                                for (std::int32_t e = 0; e < K_VECTORS; ++e)
                                {
                                    const std::int32_t p = i * K_ROWS + r;
                                    if (owns(p, v0 + e, width))
                                        X.set(block_.rhs.index(block_.step(p), v0 + e),
                                              sum[r][e]);
                                }
                            }
                        }

                    private:
                        /** @brief Returns whether the pair (position p, vector v) is solved. */
                        [[nodiscard]] bool owns(std::int32_t p, int64_t v,
                                                std::int32_t width) const noexcept
                        {
                            return p < width && v < block_.rhs.vectors;
                        }

                        /** @brief Returns the local offset of term (p, q), q <= p, of the block. */
                        [[nodiscard]] static std::int32_t packed(std::int32_t p,
                                                                 std::int32_t q) noexcept
                        {
                            return p * (p + 1) / 2 + q;
                        }

                        /** @brief Returns the local offset of the solved value of (c, v). */
                        [[nodiscard]] static std::int32_t solved_at(std::int32_t buffer,
                                                                    std::int32_t c,
                                                                    std::int32_t v) noexcept
                        {
                            return buffer + c * K_GROUP_VECTORS + v;
                        }

                        /**
                         * @brief Returns whether cell @p e of the block's square, read along the
                         *        stored axis, holds a term, and sets @p p and @p q to it.
                         */
                        [[nodiscard]] bool term_of(std::int32_t e, std::int32_t width,
                                                   std::int32_t& p, std::int32_t& q) const noexcept
                        {
                            const std::int32_t major = e / width;
                            const std::int32_t minor = e % width;
                            const bool down_columns = block_.triangle.brick.contiguous_columns();
                            p = down_columns ? minor : major;
                            q = down_columns ? major : minor;
                            return e < width * width && q <= p;
                        }

                        /**
                         * @brief Stages the block's terms and pivots, packed by row, the items
                         *        walking the stored axis K_STAGE_LOADS loads before their stores.
                         */
                        void stage(const T* A, std::int32_t id, std::int32_t items,
                                   std::int32_t width) const
                        {
                            const std::int32_t stride = items * K_STAGE_LOADS;
                            for (std::int32_t first = id; first < width * width; first += stride)
                            {
                                T values[K_STAGE_LOADS];
                                #pragma unroll
                                for (std::int32_t u = 0; u < K_STAGE_LOADS; ++u)
                                {
                                    std::int32_t p = 0;
                                    std::int32_t q = 0;
                                    values[u] = term_of(first + u * items, width, p, q)
                                                    ? block_.triangle.brick.at(A, block_.step(p),
                                                                               block_.step(q))
                                                    : T(0);
                                }
                                #pragma unroll
                                for (std::int32_t u = 0; u < K_STAGE_LOADS; ++u)
                                {
                                    std::int32_t p = 0;
                                    std::int32_t q = 0;
                                    if (term_of(first + u * items, width, p, q))
                                        triangle_[packed(p, q)] = values[u];
                                }
                            }
                        }

                        /**
                         * @brief Solves the item's own strip: each row less the strip's earlier
                         *        rows, then divided by its pivot, and hands the values on.
                         */
                        SUSHIBLAS_ALWAYS_INLINE void solve_strip(
                                         W (&sum)[K_ROWS][K_VECTORS],
                                         const PreparedDivisor<W> (&pivots)[K_ROWS],
                                         std::int32_t i, std::int32_t pair, int64_t v0,
                                         std::int32_t width, std::int32_t buffer) const
                        {
                            #pragma unroll
                            for (std::int32_t r = 0; r < K_ROWS; ++r)
                            {
                                const std::int32_t p = i * K_ROWS + r;
                                #pragma unroll
                                for (std::int32_t e = 0; e < K_VECTORS; ++e)
                                {
                                    if (owns(p, v0 + e, width))
                                    {
                                        #pragma unroll
                                        for (std::int32_t c = 0; c < r; ++c)
                                            block_.update.subtract(
                                                sum[r][e],
                                                W(triangle_[packed(p, i * K_ROWS + c)]),
                                                sum[c][e]);
                                        sum[r][e] = block_.solved_by(sum[r][e], pivots[r]);
                                    }
                                    strips_[solved_at(buffer, r,
                                                      pair * K_VECTORS + e)] = sum[r][e];
                                }
                            }
                        }

                        /** @brief Subtracts the terms of strip @p k from the item's rows. */
                        SUSHIBLAS_ALWAYS_INLINE void subtract_strip(
                                            W (&sum)[K_ROWS][K_VECTORS],
                                            std::int32_t i, std::int32_t pair, int64_t v0,
                                            std::int32_t width, std::int32_t k,
                                            std::int32_t buffer) const
                        {
                            #pragma unroll
                            for (std::int32_t r = 0; r < K_ROWS; ++r)
                            {
                                const std::int32_t p = i * K_ROWS + r;
                                #pragma unroll
                                for (std::int32_t e = 0; e < K_VECTORS; ++e)
                                {
                                    if (!owns(p, v0 + e, width))
                                        continue;
                                    #pragma unroll
                                    for (std::int32_t c = 0; c < K_ROWS; ++c)
                                        block_.update.subtract(
                                            sum[r][e],
                                            W(triangle_[packed(p, k * K_ROWS + c)]),
                                            strips_[solved_at(buffer, c,
                                                              pair * K_VECTORS + e)]);
                                }
                            }
                        }

                        /// @brief The triangle, the right-hand side, the opening and the update.
                        Block block_;

                        /// @brief The block's terms and pivots, packed by row.
                        sycl::local_accessor<T, 1> triangle_;

                        /// @brief Two strips of solved values, one written while one is read.
                        sycl::local_accessor<W, 1> strips_;

                        /// @brief Work-groups that cover one batch entry's vectors.
                        int64_t groups_per_entry_;
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
