/**************************************************************************/
/* group_tickets.hpp                                                      */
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
 * @file group_tickets.hpp
 * @brief Declares GroupTickets and TicketCells, the counter and flags of a waiting launch.
 * @author Mustafa Garip
 * @see modules/foundation/launch/README.md
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

namespace SushiBLAS
{
    namespace Launch
    {
        /** @brief Holds the bit of the counter cell that says the flags were zeroed. */
        inline constexpr std::uint32_t K_TICKETS_GO = 0x80000000U;

        /** @brief Returns the bytes of the cells after the counter: the done count and flags. */
        [[nodiscard]] inline constexpr std::size_t group_ticket_bytes(std::size_t flags) noexcept
        {
            return (flags + 1) * sizeof(std::uint32_t);
        }

        /** @brief Holds the cells a ticketed launch borrows from a lease; empty without one. */
        struct TicketCells
        {
            std::uint32_t* counter = nullptr; /**< A cell that is zero when a launch starts. */
            std::uint32_t* cells = nullptr;   /**< The done count, then the ready flags. */
            std::size_t flags = 0;            /**< Ready flags the cells hold room for. */

            /** @brief Returns whether the cells hold @p wanted ready flags. */
            [[nodiscard]] bool holds(std::size_t wanted) const noexcept
            {
                return counter != nullptr && cells != nullptr && wanted <= flags;
            }
        };

        /**
         * @brief Hands the work-groups of one launch their work in ticket order, and lets a group
         *        wait on the work of a smaller ticket through a ready flag.
         *
         * The counter starts at zero. Ticket 0 zeroes the cells and sets K_TICKETS_GO; the last
         * group to finish zeroes them and the counter, so the next launch finds them zero.
         * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
         */
        class GroupTickets
        {
            public:
                /**
                 * @brief Binds the counter cell and the cells after it.
                 * @param cells The done count, then @p flags ready flags, in global memory.
                 * @param groups Work-groups the launch runs; each calls finish() once.
                 */
                GroupTickets(std::uint32_t* counter, std::uint32_t* cells, std::uint32_t flags,
                             std::uint32_t groups) noexcept
                    : counter_(counter), cells_(cells), flags_(flags), groups_(groups)
                {

                }

                /**
                 * @brief Returns the next ticket to every item of @p group; the leader, the one
                 *        item that touches a flag, sees the zeroed flags before it returns.
                 * @pre Every item of the group calls it.
                 */
                template<typename Group>
                [[nodiscard]] std::uint32_t draw(const Group& group) const
                {
                    std::uint32_t ticket = 0;
                    if (group.leader())
                    {
                        std::uint32_t seen = counter().fetch_add(1U, sycl::memory_order::relaxed);
                        ticket = seen & ~K_TICKETS_GO;
                        if (ticket != 0)
                        {
                            while ((seen & K_TICKETS_GO) == 0)
                                seen = counter().load(sycl::memory_order::relaxed);
                            sycl::atomic_fence(sycl::memory_order::acquire,
                                               sycl::memory_scope::device);
                        }
                    }
                    ticket = sycl::group_broadcast(group, ticket);
                    if (ticket == 0)
                        open(group);
                    return ticket;
                }

                /**
                 * @brief Returns once the work of ready flag @p flag is visible to every item of
                 *        @p group: the leader polls the flag alone, the rest wait at a barrier.
                 * @pre Every item of the group calls it.
                 */
                template<typename Group>
                void wait(const Group& group, std::uint32_t flag) const
                {
                    if (group.leader())
                    {
                        // An acquiring load, unlike a fence, waits for no earlier load.
                        while (cell(flag + 1).load(sycl::memory_order::acquire) == 0)
                        {

                        }
                    }
                    sycl::group_barrier(group);
                }

                /**
                 * @brief Returns whether the work of ready flag @p flag is done, without waiting,
                 *        and makes that work visible to every item of @p group when it is.
                 * @pre Every item of the group calls it.
                 */
                template<typename Group>
                [[nodiscard]] bool is_ready(const Group& group, std::uint32_t flag) const
                {
                    std::uint32_t ready = 0;
                    if (group.leader())
                        ready = cell(flag + 1).load(sycl::memory_order::acquire);
                    ready = sycl::group_broadcast(group, ready);
                    if (ready != 0)
                        sycl::group_barrier(group);
                    return ready != 0;
                }

                /**
                 * @brief Sets ready flag @p flag after every item of @p group wrote its work.
                 * @pre Every item of the group calls it after its last write of that work.
                 */
                template<typename Group>
                void publish(const Group& group, std::uint32_t flag) const
                {
                    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
                    sycl::group_barrier(group);
                    if (group.leader())
                        cell(flag + 1).store(1U, sycl::memory_order::release);
                }

                /**
                 * @brief Counts the group out; the last group of the launch zeroes every cell.
                 * @pre Every item of the group calls it once, after its last draw.
                 */
                template<typename Group>
                void finish(const Group& group) const
                {
                    sycl::group_barrier(group);
                    std::uint32_t before = 0;
                    if (group.leader())
                        before = cell(0).fetch_add(1U, sycl::memory_order::acq_rel);
                    if (sycl::group_broadcast(group, before) + 1 != groups_)
                        return;

                    zero_flags(group);
                    sycl::group_barrier(group);
                    if (group.leader())
                    {
                        cell(0).store(0U, sycl::memory_order::relaxed);
                        counter().store(0U, sycl::memory_order::relaxed);
                    }
                }

            private:
                /// @brief Names an atomic view of one cell at device scope.
                using Cell = sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed,
                                              sycl::memory_scope::device,
                                              sycl::access::address_space::global_space>;

                /** @brief Returns the counter cell. */
                [[nodiscard]] Cell counter() const noexcept
                {
                    return Cell(*counter_);
                }

                /** @brief Returns cell @p index after the counter: 0 the done count, then flags. */
                [[nodiscard]] Cell cell(std::uint32_t index) const noexcept
                {
                    return Cell(cells_[index]);
                }

                /** @brief Zeroes every ready flag, split among the items of @p group. */
                template<typename Group>
                void zero_flags(const Group& group) const
                {
                    const std::uint32_t items =
                        static_cast<std::uint32_t>(group.get_local_linear_range());
                    for (std::uint32_t f = static_cast<std::uint32_t>(group.get_local_linear_id());
                         f < flags_; f += items)
                        cell(f + 1).store(0U, sycl::memory_order::relaxed);
                }

                /** @brief Zeroes the done count and the flags, then sets K_TICKETS_GO. */
                template<typename Group>
                void open(const Group& group) const
                {
                    zero_flags(group);
                    if (group.leader())
                        cell(0).store(0U, sycl::memory_order::relaxed);
                    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
                    sycl::group_barrier(group);
                    if (group.leader())
                        counter().fetch_or(K_TICKETS_GO, sycl::memory_order::release);
                }

                /// @brief The counter cell, zero when the launch starts.
                std::uint32_t* counter_;

                /// @brief The done count, then the ready flags.
                std::uint32_t* cells_;

                /// @brief Ready flags after the done count.
                std::uint32_t flags_;

                /// @brief Work-groups of the launch.
                std::uint32_t groups_;
        };
    } // namespace Launch
} // namespace SushiBLAS
