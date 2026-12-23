/**************************************************************************/
/* substitution_block.hpp                                                 */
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
 * @file substitution_block.hpp
 * @brief Defines SubstitutionBlock, what every launch of one diagonal block reads.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <type_traits>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>
#include <SushiBLAS/arithmetic/prepared_divisor.hpp>
#include <SushiBLAS/arithmetic/unit_divisor.hpp>
#include <SushiBLAS/substitution/running_solution.hpp>

#include <SushiBLAS/blas_kernels/triangular_solve_index.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangle_operand.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/right_hand_side.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/is_unit_diagonal.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Holds what every launch of one diagonal block reads: the triangle, the
                 *        right-hand side, the policies and the block's steps.
                 * @see kernels/README.md
                 */
                template<typename T, typename Brick, typename Opening, typename Update>
                struct SubstitutionBlock
                {
                    using Element = T;           /**< The element type. */
                    using Wide = Accumulator<T>; /**< The type a running value is carried in. */

                    /** @brief Names what divides a step: nothing under a unit diagonal. */
                    using Divisor = std::conditional_t<IsUnitDiagonal<Brick>::value,
                                                       UnitDivisor<Wide>, PreparedDivisor<Wide>>;

                    TriangleOperand<T, Brick> triangle; /**< The triangle solved against. */
                    RightHandSide<T> rhs;               /**< The right-hand side, then the solution. */
                    Opening opening;                    /**< How an untouched unknown is read. */
                    Update update;                      /**< How a term enters a running value. */
                    int64_t first = 0;                  /**< The first step of the block. */
                    int64_t last = 0;                   /**< One past the last step of the block. */
                    bool opens = false;                 /**< Whether no earlier pass touched b. */

                    /**
                     * @brief Returns sum with the terms of columns [from, to) of row s applied for
                     *        vector v, in ascending column order.
                     */
                    [[nodiscard]] Accumulator<T> less_ascending(const T* A,
                                                                const RunningSolution<T>& X,
                                                                Accumulator<T> sum, int64_t s,
                                                                int64_t v, int64_t from,
                                                                int64_t to) const noexcept
                    {
                        using W = Accumulator<T>;
                        const Brick& brick = triangle.brick;
                        auto cursor = brick.cursor(s, from);
                        for (int64_t t = from; t < to; ++t)
                        {
                            update.subtract(sum, W(brick.at(A, s, t, cursor)),
                                            X.get(rhs.index(t, v)));
                            brick.advance(cursor, s, t);
                        }
                        return sum;
                    }

                    /**
                     * @brief Returns sum with the terms of columns [from, to) of row s applied for
                     *        vector v, in descending column order.
                     */
                    [[nodiscard]] Accumulator<T> less_descending(const T* A,
                                                                 const RunningSolution<T>& X,
                                                                 Accumulator<T> sum, int64_t s,
                                                                 int64_t v, int64_t from,
                                                                 int64_t to) const noexcept
                    {
                        using W = Accumulator<T>;
                        const Brick& brick = triangle.brick;
                        auto cursor = brick.cursor(s, to - 1);
                        for (int64_t t = to - 1; t >= from; --t)
                        {
                            update.subtract(sum, W(brick.at(A, s, t, cursor)),
                                            X.get(rhs.index(t, v)));
                            brick.retreat(cursor, s, t);
                        }
                        return sum;
                    }

                    /** @brief Returns the first column of row s that lies in the block. */
                    [[nodiscard]] int64_t first_in_block(int64_t s) const noexcept
                    {
                        return Indexing::block_first_column(
                            first, triangle.brick.window(s, triangle.order).first);
                    }

                    /** @brief Returns one past the last column of row s that lies in the block. */
                    [[nodiscard]] int64_t end_in_block(int64_t s) const noexcept
                    {
                        return Indexing::block_end_column(
                            last, triangle.brick.window(s, triangle.order).last());
                    }

                    /** @brief Returns the diagonal of step s; one, unread, under a unit diagonal. */
                    [[nodiscard]] Accumulator<T> diagonal(const T* A, int64_t s) const noexcept
                    {
                        using W = Accumulator<T>;
                        if constexpr (IsUnitDiagonal<Brick>::value)
                            return W(1);
                        else
                            return W(triangle.brick.at(A, s, s));
                    }

                    /** @brief Returns a running value divided by the diagonal of its step. */
                    [[nodiscard]] Accumulator<T> solved_by(Accumulator<T> sum,
                                                           Accumulator<T> pivot) const noexcept
                    {
                        if constexpr (IsUnitDiagonal<Brick>::value)
                            return sum;
                        else
                            return divide(sum, pivot);
                    }

                    /** @brief Returns a running value divided by its step's prepared diagonal. */
                    [[nodiscard]] Accumulator<T> solved_by(
                        Accumulator<T> sum,
                        const PreparedDivisor<Accumulator<T>>& pivot) const noexcept
                    {
                        if constexpr (IsUnitDiagonal<Brick>::value)
                            return sum;
                        else
                            return pivot.quotient(sum);
                    }

                    /** @brief Returns the running value of step s divided by its diagonal. */
                    [[nodiscard]] Accumulator<T> solved(const T* A, Accumulator<T> sum,
                                                        int64_t s) const noexcept
                    {
                        return solved_by(sum, diagonal(A, s));
                    }

                    /** @brief Returns the step solved at a position of the block, counted in solve order. */
                    [[nodiscard]] int64_t step(int64_t position) const noexcept
                    {
                        return triangle.forward ? first + position : last - 1 - position;
                    }

                    /**
                     * @brief Tells whether the solve of step s reads coefficient (s, t) of the
                     *        block: its diagonal, or a column of its window solved before it.
                     */
                    [[nodiscard]] bool reads(int64_t s, int64_t t) const noexcept
                    {
                        if (t == s)
                            return true;
                        if (triangle.forward)
                            return t >= first_in_block(s) && t < s;
                        return t > s && t < end_in_block(s);
                    }

                    /**
                     * @brief Subtracts the block's terms of row s from unknown (s, v) of one batch
                     *        entry, in the serial solve's column order.
                     * @pre Step s lies outside the block and every step of the block is solved.
                     */
                    void subtract_block_from(int64_t batch, int64_t s, int64_t v) const noexcept
                    {
                        const T* A = triangle.matrix(batch);
                        const T* B = rhs.entry(batch);
                        const RunningSolution<T> X = rhs.solution(batch);
                        const int64_t target = rhs.index(s, v);

                        const Accumulator<T> running = opening.running(B, X, target, opens);
                        X.set(target, triangle.forward
                                          ? less_ascending(A, X, running, s, v,
                                                           first_in_block(s), last)
                                          : less_descending(A, X, running, s, v, first,
                                                            end_in_block(s)));
                    }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
