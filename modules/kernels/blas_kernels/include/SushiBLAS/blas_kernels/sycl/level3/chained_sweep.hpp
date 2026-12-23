/**************************************************************************/
/* chained_sweep.hpp                                                      */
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
 * @file chained_sweep.hpp
 * @brief Declares ChainedSweepKernel, which solves a triangle as one launch of ticketed blocks.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/launch/group_tickets.hpp>
#include <SushiBLAS/substitution/running_solution.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/chained_sweep_plan.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/chunk_solve.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/chunk_subtraction.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/staged_row.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitution_block.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/sweep_lines.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Solves a triangle one block of rows a ticket: a group subtracts each
                 *        earlier chunk of solved values as its flag is set, solves its own block
                 *        a sub-group chunk at a time and sets each vector's flag after each.
                 *
                 * Every row subtracts its terms in ascending solve order, as the passes do.
                 * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
                 */
                template<typename T, typename Brick, typename Opening, typename Update>
                class ChainedSweepKernel
                {
                    public:
                        /** @brief Names the block whose operands, opening and update it reads. */
                        using Block = SubstitutionBlock<T, Brick, Opening, Update>;

                        /** @brief Names the type a running value is carried in. */
                        using Wide = Accumulator<T>;

                        /** @brief Names the local memory: two squares and the solved values. */
                        using Local = sycl::local_accessor<Wide, 1>;

                        /** @brief Names the loader of the triangle's terms. */
                        using Lines = SweepLines<T, Brick>;

                        /** @brief Binds the solve, its plan, the tickets and the local memory. */
                        ChainedSweepKernel(const Block& block, const ChainedSweepPlan& plan,
                                           Launch::GroupTickets tickets, Local local) noexcept
                            : block_(block), lines_(block.triangle), tickets_(tickets),
                              local_(local), rows_(static_cast<std::int32_t>(plan.rows)),
                              columns_(static_cast<std::int32_t>(plan.columns)),
                              group_vectors_(static_cast<std::int32_t>(plan.group_vectors)),
                              vector_groups_(static_cast<std::uint32_t>(plan.vector_groups)),
                              entry_tickets_(
                                  static_cast<std::uint32_t>(plan.blocks * plan.vector_groups)),
                              count_(static_cast<std::uint32_t>(plan.tickets())),
                              vector_flags_(plan.vector_flags)
                        {

                        }

                        /** @brief Draws tickets until none is left and solves each block. */
                        SUSHIBLAS_ALWAYS_INLINE void operator()(sycl::nd_item<1> item) const
                        {
                            const sycl::group<1> group = item.get_group();
                            const Seat seat = seat_of(item.get_sub_group());
                            for (std::uint32_t t = tickets_.draw(group); t < count_;
                                 t = tickets_.draw(group))
                                solve_ticket(item, seat, share_of(seat, t));
                            tickets_.finish(group);
                        }

                    private:
                        /** @brief Names the two squares of terms a group holds. */
                        enum class Square : std::int32_t
                        {
                            Rolling = 0, /**< The block's rows by the chunk being subtracted. */
                            Own = 1      /**< Each chunk's rows by its own steps. */
                        };

                        /** @brief Holds where an item sits in its group, whatever the ticket. */
                        struct Seat
                        {
                            std::int32_t width = 1; /**< Lanes of a sub-group, steps of a chunk. */
                            std::int32_t chunk = 0; /**< The chunk of the block it solves. */
                            std::int32_t slot = 0;  /**< The group's vector it solves for. */
                            std::int32_t lane = 0;  /**< Its row in the chunk. */
                            std::int32_t first = 0; /**< The first line of a square it loads. */
                            std::int32_t last = 0;  /**< One past the last line it loads. */
                        };

                        /** @brief Holds what one ticket gives a seat. */
                        struct Share
                        {
                            int64_t batch = 0;   /**< The batch entry. */
                            int64_t vector = 0;  /**< The vector of the entry. */
                            int64_t flags = 0;   /**< The first ready flag of that vector. */
                            int64_t begin = 0;   /**< Solve position of the block's first row. */
                            int64_t end = 0;     /**< One past the block's last row. */
                            int64_t row = 0;     /**< Solve position of its chunk's first row. */
                            bool solves = false; /**< Whether the entry has the vector. */
                        };

                        /** @brief Returns the seat of an item of sub-group @p lanes. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE Seat
                        seat_of(const sycl::sub_group& lanes) const
                        {
                            Seat seat;
                            seat.width = static_cast<std::int32_t>(lanes.get_local_linear_range());
                            seat.lane = static_cast<std::int32_t>(lanes.get_local_linear_id());
                            // Neighbouring sub-groups solve one chunk, each for its own vector.
                            const auto place =
                                static_cast<std::int32_t>(lanes.get_group_linear_id());
                            seat.chunk = place / group_vectors_;
                            seat.slot = place % group_vectors_;
                            const std::int32_t lines =
                                (seat.width + group_vectors_ - 1) / group_vectors_;
                            seat.first = std::min(seat.slot * lines, seat.width);
                            seat.last = std::min(seat.first + lines, seat.width);
                            return seat;
                        }

                        /** @brief Returns what ticket @p t gives @p seat. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE Share share_of(const Seat& seat,
                                                                             std::uint32_t t) const
                        {
                            const std::uint32_t within = t % entry_tickets_;
                            Share share;
                            share.batch = t / entry_tickets_;
                            share.vector =
                                int64_t{within % vector_groups_} * group_vectors_ + seat.slot;
                            share.flags =
                                (share.batch * block_.rhs.vectors + share.vector) * vector_flags_;
                            share.begin = int64_t{within / vector_groups_} * rows_;
                            share.end = std::min(share.begin + rows_, block_.triangle.order);
                            share.row = share.begin + seat.chunk * seat.width;
                            share.solves = share.vector < block_.rhs.vectors;
                            return share;
                        }

                        /** @brief Returns the step solved at position @p p of the solve order. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE int64_t step(int64_t p) const noexcept
                        {
                            return block_.triangle.forward ? p : block_.triangle.order - 1 - p;
                        }

                        /** @brief Returns the local offset of term (r, c) of @p square. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE std::int32_t at(
                            Square square, std::int32_t r, std::int32_t c) const noexcept
                        {
                            return (static_cast<std::int32_t>(square) * rows_ + r) *
                                       (columns_ + 1) +
                                   c;
                        }

                        /** @brief Returns the local offset of solved value 0 of @p slot. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE std::int32_t solved_at(
                            std::int32_t slot) const noexcept
                        {
                            return 2 * rows_ * (columns_ + 1) + slot * columns_;
                        }

                        /** @brief Returns the seat's row of @p square, with terms at @p steps. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE StagedRow<Wide> row_of(
                            Square square, const Seat& seat, std::uint64_t steps) const
                        {
                            return StagedRow<Wide>{
                                local_, at(square, seat.chunk * seat.width + seat.lane, 0), steps};
                        }

                        /**
                         * @brief Returns the lines the seat loads of its chunk's rows by the chunk
                         *        at @p column; the group's vectors share the lines.
                         */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE SweepSquare lines_of(
                            const Seat& seat, int64_t row, int64_t column) const noexcept
                        {
                            return lines_.stored(
                                SweepSquare{row, column, seat.lane, seat.first, seat.last});
                        }

                        /** @brief Stores the lines loaded from @p from on into @p square. */
                        SUSHIBLAS_ALWAYS_INLINE void store(const Wide (&terms)[Lines::K_LOADS],
                                                           Square square, const Seat& seat,
                                                           const SweepSquare& held,
                                                           std::int32_t from) const
                        {
                            const std::int32_t row = seat.chunk * seat.width;
                            const std::int32_t base = lines_.line_is_row()
                                                          ? at(square, row + from, seat.lane)
                                                          : at(square, row + seat.lane, from);
                            const std::int32_t stride = lines_.line_is_row() ? columns_ + 1 : 1;
                            const std::int32_t count = held.last - from;
                            #pragma unroll
                            for (std::int32_t n = 0; n < Lines::K_LOADS; ++n)
                            {
                                if (n < count)
                                    local_[base + n * stride] = terms[n];
                            }
                        }

                        /** @brief Loads and stores the lines of @p held from @p from on. */
                        SUSHIBLAS_ALWAYS_INLINE void stage(const T* A, Square square,
                                                           const Seat& seat,
                                                           const SweepSquare& held,
                                                           std::int32_t from) const
                        {
                            for (std::int32_t f = from; f < held.last; f += Lines::K_LOADS)
                            {
                                Wide terms[Lines::K_LOADS];
                                lines_.load(terms, A, held, f);
                                store(terms, square, seat, held, f);
                            }
                        }

                        /** @brief Returns the position of the first chunk a block reads. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE int64_t first_chunk(
                            const Seat& seat, const Share& share) const noexcept
                        {
                            const int64_t reach = block_.triangle.reach;
                            const int64_t first = share.begin > reach ? share.begin - reach : 0;
                            return first - first % seat.width;
                        }

                        /** @brief Holds a square whose first loads are under way. */
                        struct Flight
                        {
                            SweepSquare held;                /**< The lines the seat loads. */
                            Wide terms[Lines::K_LOADS] = {}; /**< The first K_LOADS of them. */
                        };

                        /**
                         * @brief Issues the loads of the seat's rows by the chunk at @p q, when
                         *        that chunk lies before the seat's own.
                         */
                        SUSHIBLAS_ALWAYS_INLINE void ask(Flight& flight, const T* A,
                                                         const Seat& seat, const Share& share,
                                                         int64_t q) const
                        {
                            if (q >= share.row)
                                return;
                            flight.held = lines_of(seat, share.row, q);
                            lines_.load(flight.terms, A, flight.held, flight.held.first);
                        }

                        /** @brief Stores the square asked for last in the rolling square. */
                        SUSHIBLAS_ALWAYS_INLINE void place(const Flight& flight, const T* A,
                                                           const Seat& seat) const
                        {
                            const std::int32_t first = flight.held.first;
                            store(flight.terms, Square::Rolling, seat, flight.held, first);
                            stage(A, Square::Rolling, seat, flight.held, first + Lines::K_LOADS);
                        }

                        /** @brief Holds the unknown an item solves for in a ticket's block. */
                        struct Unknown
                        {
                            int64_t p = 0;      /**< Its solve position. */
                            int64_t target = 0; /**< Its place in the running solution. */
                            bool owned = false; /**< Whether the block has it for the vector. */
                        };

                        /** @brief Returns which steps before @p last it reads of chunk @p q. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE std::uint64_t steps_read(
                            const Seat& seat, const Unknown& unknown, int64_t q,
                            std::int32_t last) const noexcept
                        {
                            if (!unknown.owned)
                                return 0U;
                            const int64_t lead = unknown.p - block_.triangle.reach - q;
                            return chunk_steps(static_cast<std::int32_t>(std::clamp(
                                                   lead, int64_t{0}, int64_t{seat.width})),
                                               last);
                        }

                        /** @brief Solves the seat's chunk of a ticket's block. */
                        SUSHIBLAS_ALWAYS_INLINE void solve_ticket(sycl::nd_item<1> item,
                                                                  const Seat& seat,
                                                                  const Share& share) const
                        {
                            const T* A = block_.triangle.matrix(share.batch);
                            const RunningSolution<T> X = block_.rhs.solution(share.batch);
                            Unknown unknown;
                            unknown.p = share.row + seat.lane;
                            unknown.owned = share.solves && unknown.p < share.end;
                            const int64_t s = step(unknown.owned ? unknown.p : share.begin);
                            unknown.target = block_.rhs.index(s, share.vector);
                            Wide sum = unknown.owned
                                           ? block_.opening.running(block_.rhs.entry(share.batch),
                                                                    X, unknown.target, true)
                                           : Wide(0);
                            const typename Block::Divisor pivot(
                                unknown.owned ? block_.diagonal(A, s) : Wide(1));

                            Flight flight;
                            ask(flight, A, seat, share, first_chunk(seat, share));
                            const SweepSquare own = lines_of(seat, share.row, share.row);
                            stage(A, Square::Own, seat, own, own.first);
                            sycl::group_barrier(item.get_group());

                            sum = subtract_earlier_blocks(item, seat, share, unknown, A, X, flight,
                                                          sum);
                            solve_block(item, seat, share, unknown, pivot, A, X, flight, sum);
                        }

                        /**
                         * @brief Returns @p sum less the unknown's terms of every earlier block,
                         *        each chunk of solved values taken as its flag is set.
                         * @pre @p flight holds the square at first_chunk; on return it holds the
                         *      square at the block's first chunk.
                         */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE Wide subtract_earlier_blocks(
                            sycl::nd_item<1> item, const Seat& seat, const Share& share,
                            const Unknown& unknown, const T* A, const RunningSolution<T>& X,
                            Flight& flight, Wide sum) const
                        {
                            int64_t ready = 0;
                            for (int64_t q = first_chunk(seat, share); q < share.begin;
                                 q += seat.width)
                            {
                                if (seat.chunk == 0 && share.solves)
                                    ready = receive(item.get_sub_group(), seat, share, X, q, ready);
                                place(flight, A, seat);
                                // The next square loads while this one is subtracted.
                                ask(flight, A, seat, share, q + seat.width);
                                sycl::group_barrier(item.get_group());
                                sum = subtract_rolling(seat, unknown, q, sum);
                                sycl::group_barrier(item.get_group());
                            }
                            return sum;
                        }

                        /**
                         * @brief Solves the block a chunk a round and sets each chunk's flag.
                         * @pre @p flight holds the square at the block's first chunk.
                         */
                        SUSHIBLAS_ALWAYS_INLINE void solve_block(
                            sycl::nd_item<1> item, const Seat& seat, const Share& share,
                            const Unknown& unknown, const typename Block::Divisor& pivot,
                            const T* A, const RunningSolution<T>& X, Flight& flight,
                            Wide sum) const
                        {
                            const sycl::sub_group lanes = item.get_sub_group();
                            for (int64_t q = share.begin; q < share.end; q += seat.width)
                            {
                                const bool solves = share.row == q;
                                const bool below = share.row > q;
                                if (solves)
                                {
                                    const StagedRow<Wide> row = row_of(
                                        Square::Own, seat,
                                        steps_read(seat, unknown, q, seat.lane));
                                    sum = ChunkSolve(lanes, row, pivot, block_.update).solved(sum);
                                    local_[solved_at(seat.slot) + seat.lane] = sum;
                                    if (unknown.owned)
                                        X.set(unknown.target, sum);
                                }
                                if (below)
                                {
                                    place(flight, A, seat);
                                    ask(flight, A, seat, share, q + seat.width);
                                }
                                sycl::group_barrier(item.get_group());
                                if (below)
                                    sum = subtract_rolling(seat, unknown, q, sum);
                                sycl::group_barrier(item.get_group());
                                // Only the chunk's own sub-group waits for its writes to land.
                                if (solves && share.solves)
                                    release(lanes, share, std::min(q + seat.width, share.end));
                            }
                        }

                        /** @brief Returns @p sum less the terms of the chunk at @p q, staged. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE Wide subtract_rolling(
                            const Seat& seat, const Unknown& unknown, int64_t q, Wide sum) const
                        {
                            return subtract_chunk(
                                row_of(Square::Rolling, seat,
                                       steps_read(seat, unknown, q, seat.width)),
                                solved_at(seat.slot), seat.width, block_.update, sum);
                        }

                        /**
                         * @brief Waits for the solved chunk at @p q of an earlier block and copies
                         *        the seat's vector of it into local memory.
                         * @param ready The position up to which the solution is known to be solved.
                         * @return That position after the wait: past the whole block when the
                         *         block is solved as its first chunk is asked for.
                         */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE int64_t receive(
                            const sycl::sub_group& lanes, const Seat& seat, const Share& share,
                            const RunningSolution<T>& X, int64_t q, int64_t ready) const
                        {
                            const int64_t chunk_end = q + seat.width;
                            if (chunk_end > ready)
                            {
                                // The rows of a block are a power of two.
                                const int64_t block_end = (q | (int64_t{rows_} - 1)) + 1;
                                const bool opens =
                                    q + rows_ == block_end && chunk_end < block_end;
                                if (opens && tickets_.is_ready(lanes, flag_at(share, block_end)))
                                    ready = block_end;
                                else
                                {
                                    tickets_.wait(lanes, flag_at(share, chunk_end));
                                    ready = chunk_end;
                                }
                            }
                            local_[solved_at(seat.slot) + seat.lane] =
                                X.get(block_.rhs.index(step(q + seat.lane), share.vector));
                            return ready;
                        }

                        /** @brief Returns the vector's flag that covers the step before @p end. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static std::uint32_t flag_at(
                            const Share& share, int64_t end) noexcept
                        {
                            return static_cast<std::uint32_t>(share.flags +
                                                              chained_sweep_flag(end));
                        }

                        /** @brief Sets the vector's flag of the steps before @p end when whole. */
                        SUSHIBLAS_ALWAYS_INLINE void release(const sycl::sub_group& lanes,
                                                             const Share& share, int64_t end) const
                        {
                            if (completes_chained_sweep_flag(end, block_.triangle.order))
                                tickets_.publish(lanes, flag_at(share, end));
                        }

                        /// @brief The triangle, the right-hand side, the opening and the update.
                        Block block_;

                        /// @brief The loader of the triangle's terms below its diagonal.
                        Lines lines_;

                        /// @brief The ticket counter, the done count and the ready flags.
                        Launch::GroupTickets tickets_;

                        /// @brief The rolling square, the own square, then the solved chunks.
                        Local local_;

                        /// @brief Rows of a block, a power of two.
                        std::int32_t rows_;

                        /// @brief Steps of the widest chunk, which space the rows of a square.
                        std::int32_t columns_;

                        /// @brief Vectors one group solves.
                        std::int32_t group_vectors_;

                        /// @brief Groups that share one block.
                        std::uint32_t vector_groups_;

                        /// @brief Tickets of one batch entry.
                        std::uint32_t entry_tickets_;

                        /// @brief Tickets of the launch.
                        std::uint32_t count_;

                        /// @brief Ready flags of one vector's solve.
                        int64_t vector_flags_;
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
