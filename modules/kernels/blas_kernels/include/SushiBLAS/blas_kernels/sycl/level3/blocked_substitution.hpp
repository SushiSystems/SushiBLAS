/**************************************************************************/
/* blocked_substitution.hpp                                               */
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
 * @file blocked_substitution.hpp
 * @brief Defines the blocked substitution TRSM, TRSV, TBSV and TPSV solve through.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>
#include <SushiBLAS/substitution/running_solution.hpp>

#include <SushiBLAS/blas_kernels/unit_diagonal.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangular_plan.hpp>
#include <SushiBLAS/blas_kernels/triangular_solve_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Holds the triangle of a substitution: the brick that reads its rows, where
             *        it lies, and the steps one solved step reaches.
             * @tparam Brick A matrix brick of op(A); UnitDiagonal<B> when the diagonal is one.
             * @see kernels/README.md
             */
            template<typename T, typename Brick>
            struct TriangleOperand
            {
                Brick brick;              /**< Reads element (step, step) of op(A). */
                const T* a = nullptr;     /**< The first triangle of the batch. */
                int64_t batch_stride = 0; /**< Elements from one triangle to the next. */
                int64_t order = 0;        /**< Steps of one substitution. */
                int64_t reach = 0;        /**< Later steps one solved step is subtracted from, at most. */
                bool forward = true;      /**< Whether step s needs the steps below it. */

                /** @brief Returns the triangle of one batch entry. */
                [[nodiscard]] const T* matrix(int64_t batch_id) const noexcept
                {
                    return a + batch_id * batch_stride;
                }
            };

            /**
             * @brief Holds the right-hand side as steps x vectors with strides, per batch entry,
             *        and the wide workspace addressed like it.
             * @see kernels/README.md
             */
            template<typename T>
            struct RightHandSide
            {
                T* data = nullptr;                  /**< The first right-hand side of the batch. */
                int64_t step_stride = 1;            /**< Elements from step s to step s + 1. */
                int64_t vector_stride = 0;          /**< Elements from vector v to vector v + 1. */
                int64_t vectors = 1;                /**< Independent substitutions per entry. */
                int64_t batch_stride = 0;           /**< Elements from one entry to the next. */
                int64_t batches = 1;                /**< Entries of the batch. */
                Accumulator<T>* work = nullptr;     /**< The wide solution, or null. */
                int64_t work_stride = 0;            /**< Workspace elements per entry. */

                /** @brief Returns the offset of unknown (s, v) within one entry. */
                [[nodiscard]] constexpr int64_t index(int64_t s, int64_t v) const noexcept
                {
                    return s * step_stride + v * vector_stride;
                }

                /** @brief Returns the right-hand side of one batch entry. */
                [[nodiscard]] T* entry(int64_t batch_id) const noexcept
                {
                    return data + batch_id * batch_stride;
                }

                /** @brief Returns the running solution of one batch entry. */
                [[nodiscard]] RunningSolution<T> solution(int64_t batch_id) const noexcept
                {
                    return RunningSolution<T>(entry(batch_id), work, batch_id * work_stride);
                }
            };

            /**
             * @brief Opens the solve on its first pass: an unknown not yet touched reads alpha * b.
             * @see kernels/README.md
             */
            template<typename T>
            struct ScaledOpening
            {
                static constexpr bool K_LAUNCHES = false; /**< Opens inside the first pass. */

                T alpha{}; /**< The scale of the right-hand side. */

                /** @brief Returns the running value of an unknown before a pass touches it. */
                [[nodiscard]] Accumulator<T> running(const T* b, const RunningSolution<T>& x,
                                                     int64_t index, bool opens) const noexcept
                {
                    using W = Accumulator<T>;
                    return opens ? multiply(W(alpha), W(b[index])) : x.get(index);
                }
            };

            /**
             * @brief Opens the solve on its first pass: an unknown not yet touched reads b as stored.
             * @see kernels/README.md
             */
            template<typename T>
            struct UnscaledOpening
            {
                static constexpr bool K_LAUNCHES = false; /**< Opens inside the first pass. */

                /** @brief Returns the running value of an unknown before a pass touches it. */
                [[nodiscard]] Accumulator<T> running(const T* b, const RunningSolution<T>& x,
                                                     int64_t index, bool opens) const noexcept
                {
                    return opens ? Accumulator<T>(b[index]) : x.get(index);
                }
            };

            /**
             * @brief Opens the solve before the first pass: a launch copies b into the workspace
             *        when the solution is carried wider than T.
             * @see kernels/README.md
             */
            template<typename T>
            struct InPlaceOpening
            {
                /** @brief Holds whether the opening is a launch of its own. */
                static constexpr bool K_LAUNCHES = RunningSolution<T>::K_NEEDS_WORKSPACE;

                /** @brief Returns the running value of an unknown, which the opening stored. */
                [[nodiscard]] Accumulator<T> running(const T*, const RunningSolution<T>& x,
                                                     int64_t index, bool) const noexcept
                {
                    return x.get(index);
                }
            };

            /**
             * @brief Updates a running value by subtracting each term from it, one at a time.
             * @see kernels/README.md
             */
            struct RunningSubtraction
            {
                /** @brief Subtracts coefficient * solved from sum. */
                template<typename W>
                SUSHIBLAS_ALWAYS_INLINE void subtract(W& sum, W coefficient,
                                                      W solved) const noexcept
                {
                    sum -= multiply(coefficient, solved);
                }
            };

            namespace Detail
            {
                /** @brief Is true when Brick reads its diagonal as one without a load. */
                template<typename Brick>
                struct IsUnitDiagonal : std::false_type
                {

                };

                /** @brief Is true when Brick reads its diagonal as one without a load. */
                template<typename Inner>
                struct IsUnitDiagonal<UnitDiagonal<Inner>> : std::true_type
                {

                };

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

                    /** @brief Returns the running value of step s divided by its diagonal. */
                    [[nodiscard]] Accumulator<T> solved(const T* A, Accumulator<T> sum,
                                                        int64_t s) const noexcept
                    {
                        return solved_by(sum, diagonal(A, s));
                    }
                };

                /**
                 * @brief Copies every element of the right-hand side into the running solution.
                 * @see kernels/README.md
                 */
                template<typename T>
                struct SubstitutionOpen
                {
                    RightHandSide<T> rhs; /**< The right-hand side and its workspace. */
                    int64_t order = 0;    /**< Steps of one substitution. */

                    /** @brief Opens the unknown that index names. */
                    void operator()(std::size_t index) const
                    {
                        const Indexing::UpdateUnknown unknown = Indexing::update_unknown(
                            static_cast<int64_t>(index), Indexing::TrailingRange{0, order},
                            rhs.vectors, rhs.step_stride == 1);
                        const int64_t at = rhs.index(unknown.step, unknown.vector);
                        const T* B = rhs.entry(unknown.batch);
                        rhs.solution(unknown.batch).set(at, Accumulator<T>(B[at]));
                    }
                };

                /**
                 * @brief Solves the steps of one diagonal block for one right-hand-side vector.
                 * @tparam Block A SubstitutionBlock.
                 * @see kernels/README.md
                 */
                template<typename Block>
                struct SubstitutionSolve
                {
                    Block block; /**< The block solved. */

                    /** @brief Solves the block for the vector and the batch entry index names. */
                    void operator()(std::size_t index) const
                    {
                        using T = typename Block::Element;
                        const Indexing::StreamId stream =
                            Indexing::split_stream(static_cast<int64_t>(index), block.rhs.vectors);
                        const int64_t v = stream.vector;
                        const T* A = block.triangle.matrix(stream.batch);
                        const T* B = block.rhs.entry(stream.batch);
                        const RunningSolution<T> X = block.rhs.solution(stream.batch);

                        if (block.triangle.forward)
                        {
                            for (int64_t s = block.first; s < block.last; ++s)
                            {
                                const int64_t target = block.rhs.index(s, v);
                                const Accumulator<T> sum = block.less_ascending(
                                    A, X, block.opening.running(B, X, target, block.opens), s, v,
                                    block.first_in_block(s), s);
                                X.set(target, block.solved(A, sum, s));
                            }
                        }
                        else
                        {
                            for (int64_t s = block.last - 1; s >= block.first; --s)
                            {
                                const int64_t target = block.rhs.index(s, v);
                                const Accumulator<T> sum = block.less_descending(
                                    A, X, block.opening.running(B, X, target, block.opens), s, v,
                                    s + 1, block.end_in_block(s));
                                X.set(target, block.solved(A, sum, s));
                            }
                        }
                    }
                };

                /**
                 * @brief Solves one diagonal block for one right-hand-side vector in a work-group:
                 *        the work-item of a step solves it, then every later step subtracts it.
                 * @tparam Block A SubstitutionBlock.
                 * @pre The work-group holds one work-item per step of the block.
                 * @see kernels/README.md
                 */
                template<typename Block>
                struct SubstitutionGroupSolve
                {
                    Block block;                                           /**< The block solved. */
                    sycl::local_accessor<typename Block::Wide, 1> solved;  /**< One value per step. */

                    /** @brief Solves the step the work-item owns, for the stream its group names. */
                    void operator()(sycl::nd_item<1> item) const
                    {
                        using T = typename Block::Element;
                        using W = typename Block::Wide;
                        const Indexing::StreamId stream = Indexing::split_stream(
                            static_cast<int64_t>(item.get_group(0)), block.rhs.vectors);
                        const int64_t v = stream.vector;
                        const T* A = block.triangle.matrix(stream.batch);
                        const T* B = block.rhs.entry(stream.batch);
                        const RunningSolution<T> X = block.rhs.solution(stream.batch);

                        const bool forward = block.triangle.forward;
                        const int64_t width = block.last - block.first;
                        const int64_t lane = static_cast<int64_t>(item.get_local_id(0));
                        const int64_t s = forward ? block.first + lane : block.last - 1 - lane;
                        const int64_t target = block.rhs.index(s, v);
                        const int64_t from = block.first_in_block(s);
                        const int64_t to = block.end_in_block(s);
                        const W pivot = block.diagonal(A, s);
                        W sum = block.opening.running(B, X, target, block.opens);

                        // The coefficients of K_AHEAD steps are loaded K_AHEAD steps before use.
                        W current[K_AHEAD];
                        W next[K_AHEAD];
                        load(A, s, lane, from, to, 0, current);
                        load(A, s, lane, from, to, K_AHEAD, next);

                        // Step j is subtracted from a later step in the order the serial solve takes.
                        for (int64_t j = 0; j < width; ++j)
                        {
                            const int64_t slot = j % K_AHEAD;
                            if (slot == 0 && j > 0)
                            {
                                for (int64_t i = 0; i < K_AHEAD; ++i)
                                    current[i] = next[i];
                                load(A, s, lane, from, to, j + K_AHEAD, next);
                            }
                            if (j == lane)
                            {
                                const W value = block.solved_by(sum, pivot);
                                X.set(target, value);
                                solved[static_cast<std::size_t>(j)] = value;
                            }
                            sycl::group_barrier(item.get_group());

                            if (subtracts(lane, from, to, j))
                                block.update.subtract(sum, current[slot],
                                                      W(solved[static_cast<std::size_t>(j)]));
                        }
                    }

                    private:
                        /// @brief Holds how many steps ahead of its use a coefficient is loaded.
                        static constexpr int64_t K_AHEAD = 8;

                        /** @brief Returns the column step j solves. */
                        [[nodiscard]] int64_t column(int64_t j) const noexcept
                        {
                            return block.triangle.forward ? block.first + j : block.last - 1 - j;
                        }

                        /** @brief Tells whether the step of lane subtracts step j: an earlier step in its window. */
                        [[nodiscard]] bool subtracts(int64_t lane, int64_t from, int64_t to,
                                                     int64_t j) const noexcept
                        {
                            const int64_t t = column(j);
                            return j < lane && t >= from && t < to;
                        }

                        /** @brief Loads the coefficients row s subtracts at steps [first, first + K_AHEAD). */
                        void load(const typename Block::Element* A, int64_t s, int64_t lane,
                                  int64_t from, int64_t to, int64_t first,
                                  typename Block::Wide* into) const noexcept
                        {
                            using W = typename Block::Wide;
                            for (int64_t i = 0; i < K_AHEAD; ++i)
                                into[i] = subtracts(lane, from, to, first + i)
                                              ? W(block.triangle.brick.at(A, s, column(first + i)))
                                              : W(0);
                        }
                };

                /**
                 * @brief Applies one solved diagonal block to the running value of one unknown
                 *        outside it.
                 * @see kernels/README.md
                 */
                template<typename T, typename Brick, typename Opening, typename Update>
                struct SubstitutionUpdate
                {
                    SubstitutionBlock<T, Brick, Opening, Update> block; /**< The solved block. */
                    Indexing::TrailingRange trailing;                   /**< The steps updated. */

                    /** @brief Updates the unsolved unknown that index names. */
                    void operator()(std::size_t index) const
                    {
                        // The index that moves one element of b runs innermost.
                        const Indexing::UpdateUnknown unknown = Indexing::update_unknown(
                            static_cast<int64_t>(index), trailing, block.rhs.vectors,
                            block.rhs.step_stride == 1);
                        const int64_t s = unknown.step;
                        const int64_t v = unknown.vector;
                        const T* A = block.triangle.matrix(unknown.batch);
                        const T* B = block.rhs.entry(unknown.batch);
                        const RunningSolution<T> X = block.rhs.solution(unknown.batch);
                        const int64_t target = block.rhs.index(s, v);

                        const Accumulator<T> running =
                            block.opening.running(B, X, target, block.opens);
                        X.set(target, block.triangle.forward
                                          ? block.less_ascending(A, X, running, s, v,
                                                                 block.first_in_block(s),
                                                                 block.last)
                                          : block.less_descending(A, X, running, s, v,
                                                                  block.first,
                                                                  block.end_in_block(s)));
                    }
                };

            } // namespace Detail

            /**
             * @brief Launches a block's solve as one work-item per stream, in the shape the
             *        queue's device plans.
             * @see kernels/README.md
             */
            struct IndexedSolve
            {
                /** @brief Submits the serial solve of block for every stream in [0, streams). */
                template<typename Block>
                static void launch(sycl::handler& h, const sycl::queue& queue, std::size_t streams,
                                   const Block& block)
                {
                    Launch::indexed(h, queue, streams, Detail::SubstitutionSolve<Block>{block});
                }
            };

            /**
             * @brief Launches a block's solve of the one stream as a single task.
             * @see kernels/README.md
             */
            struct SingleTaskSolve
            {
                /**
                 * @brief Submits the serial solve of block for stream 0 as a single task.
                 * @pre streams is one.
                 */
                template<typename Block>
                static void launch(sycl::handler& h, const sycl::queue&, std::size_t,
                                   const Block& block)
                {
                    const Detail::SubstitutionSolve<Block> solve{block};
                    h.single_task([=]() { solve(std::size_t{0}); });
                }
            };

            /**
             * @brief Launches a block's solve as one work-group per stream, one work-item per step.
             * @see kernels/README.md
             */
            struct GroupSolve
            {
                /** @brief Submits the group solve of block for every stream in [0, streams). */
                template<typename Block>
                static void launch(sycl::handler& h, const sycl::queue&, std::size_t streams,
                                   const Block& block)
                {
                    using W = typename Block::Wide;
                    const std::size_t width = static_cast<std::size_t>(block.last - block.first);
                    const Detail::SubstitutionGroupSolve<Block> solve{
                        block, sycl::local_accessor<W, 1>(sycl::range<1>(width), h)};
                    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(streams * width),
                                                     sycl::range<1>(width)),
                                   solve);
                }
            };

            /**
             * @brief Launches a block's solve by GroupSolve where the device has idle work-items
             *        for it, and as Serial does otherwise.
             * @tparam Serial IndexedSolve or SingleTaskSolve.
             * @see kernels/README.md
             */
            template<typename Serial>
            struct PlannedSolve
            {
                /** @brief Submits the solve of block for every stream in [0, streams). */
                template<typename Block>
                static void launch(sycl::handler& h, const sycl::queue& queue, std::size_t streams,
                                   const Block& block)
                {
                    if (solves_block_by_group(Device::profile_for(queue),
                                              static_cast<int64_t>(streams),
                                              block.last - block.first,
                                              sizeof(typename Block::Wide)))
                        GroupSolve::launch(h, queue, streams, block);
                    else
                        Serial::launch(h, queue, streams, block);
                }
            };

            namespace Detail
            {
                /**
                 * @brief Runs per diagonal block a solve launch, then an update of the steps it reaches.
                 * @tparam Solve Callable `(sycl::handler&, int64_t pass, Indexing::StepRange)`.
                 * @tparam Update Callable `(sycl::handler&, Indexing::StepRange, Indexing::TrailingRange)`.
                 * @param previous The events the first launch waits on; each later one waits on the last.
                 * @return submitted, then the events of every pass, in order.
                 * @see kernels/README.md
                 */
                template<typename Solve, typename Update>
                [[nodiscard]] Device::SubmittedEvents substitute_in_blocks(
                    sycl::queue& queue, int64_t width, int64_t blocks, int64_t order,
                    int64_t reach, bool forward, std::vector<sycl::event> previous,
                    Device::SubmittedEvents submitted, const Solve& solve, const Update& update)
                {
                    for (int64_t pass = 0; pass < blocks; ++pass)
                    {
                        const Indexing::StepRange range =
                            Indexing::solve_block(pass, blocks, width, order, forward);

                        const sycl::event solved = queue.submit([&](sycl::handler& h)
                        {
                            h.depends_on(previous);
                            SUSHIBLAS_INLINE_CALL solve(h, pass, range);
                        });
                        previous.assign(1, solved);
                        submitted.append(solved);

                        const Indexing::TrailingRange trailing =
                            Indexing::trailing_range(range, order, reach, forward);
                        if (trailing.count <= 0)
                            continue;

                        const sycl::event updated = queue.submit([&](sycl::handler& h)
                        {
                            h.depends_on(previous);
                            SUSHIBLAS_INLINE_CALL update(h, range, trailing);
                        });
                        previous.assign(1, updated);
                        submitted.append(updated);
                    }

                    return submitted;
                }

                /**
                 * @brief Solves a triangle against a right-hand side in a plan's blocks: one
                 *        opening launch when the opening asks for it, then per block a solve over
                 *        every vector and an update of every unknown the block reaches.
                 * @tparam Launcher A solve launch policy: how a block's solve is launched.
                 * @return The events of every launch, in order; every launch is ordered behind deps.
                 * @see kernels/README.md
                 */
                template<typename Launcher, typename T, typename Brick, typename Opening,
                         typename Update>
                [[nodiscard]] Device::SubmittedEvents substitute_in_blocks(
                    sycl::queue& queue, const TriangularSolvePlan& plan,
                    const TriangleOperand<T, Brick>& triangle, const RightHandSide<T>& rhs,
                    const Opening& opening, const Update& update,
                    const std::vector<sycl::event>& deps)
                {
                    const int64_t order = triangle.order;
                    const std::size_t streams = static_cast<std::size_t>(rhs.batches * rhs.vectors);
                    std::vector<sycl::event> previous = deps;
                    Device::SubmittedEvents submitted;

                    if constexpr (Opening::K_LAUNCHES)
                    {
                        const SubstitutionOpen<T> open{rhs, order};
                        const std::size_t unknowns = streams * static_cast<std::size_t>(order);
                        const sycl::event opened = queue.submit([&](sycl::handler& h)
                        {
                            h.depends_on(deps);
                            Launch::indexed(h, queue, unknowns, open);
                        });
                        previous.assign(1, opened);
                        submitted.append(opened);
                    }

                    SubstitutionBlock<T, Brick, Opening, Update> block{triangle, rhs, opening,
                                                                       update, 0, 0, false};
                    const auto solve = [&](sycl::handler& h, int64_t pass,
                                           const Indexing::StepRange& range)
                    {
                        block.first = range.first;
                        block.last = range.last;
                        block.opens = (pass == 0);
                        Launcher::launch(h, queue, streams, block);
                    };
                    const auto apply = [&](sycl::handler& h, const Indexing::StepRange&,
                                           const Indexing::TrailingRange& trailing)
                    {
                        const std::size_t unknowns =
                            streams * static_cast<std::size_t>(trailing.count);
                        Launch::indexed(h, queue, unknowns,
                                        SubstitutionUpdate<T, Brick, Opening, Update>{block,
                                                                                      trailing});
                    };
                    return substitute_in_blocks(queue, plan.block_width(order),
                                                plan.block_count(order), order, triangle.reach,
                                                triangle.forward, std::move(previous),
                                                std::move(submitted), solve, apply);
                }

                /**
                 * @brief Solves through substitute_in_blocks, the brick wrapped in UnitDiagonal
                 *        when the diagonal is one.
                 * @tparam Launcher A solve launch policy: how a block's solve is launched.
                 * @see kernels/README.md
                 */
                template<typename Launcher, typename T, typename Brick, typename Opening>
                [[nodiscard]] Device::SubmittedEvents substitute_triangle(
                    sycl::queue& queue, const TriangularSolvePlan& plan,
                    const TriangleOperand<T, Brick>& triangle, bool unit_diag,
                    const RightHandSide<T>& rhs, const Opening& opening,
                    const std::vector<sycl::event>& deps)
                {
                    if (!unit_diag)
                        return substitute_in_blocks<Launcher>(queue, plan, triangle, rhs, opening,
                                                              RunningSubtraction{}, deps);

                    const TriangleOperand<T, UnitDiagonal<Brick>> unit{
                        UnitDiagonal<Brick>{triangle.brick}, triangle.a, triangle.batch_stride,
                        triangle.order, triangle.reach, triangle.forward};
                    return substitute_in_blocks<Launcher>(queue, plan, unit, rhs, opening,
                                                          RunningSubtraction{}, deps);
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
