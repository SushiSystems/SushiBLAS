/**************************************************************************/
/* grid_barrier.hpp                                                       */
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
 * @file grid_barrier.hpp
 * @brief Declares GridBarrier, the barrier every work-group of a co-resident launch meets at.
 * @author Mustafa Garip
 * @see modules/foundation/launch/README.md
 */

#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

namespace SushiBLAS
{
    namespace Launch
    {
        /**
         * @brief Holds every work-group of one co-resident launch at a barrier until all have
         *        reached it, the writes each made before it visible to all after it.
         *
         * One counter cell, zero when the launch starts, counts arrivals; barrier k opens at
         * (k + 1) * groups. The last group out of finish() sets it back to zero.
         * @see docs/design/PUBLIC_SEAM/SOLVERS_AND_SIGNAL.md
         */
        class GridBarrier
        {
            public:
                /**
                 * @brief Binds the counter cell of a launch of @p groups work-groups.
                 * @param counter Unused, and may be null, when @p groups is 1.
                 */
                GridBarrier(std::uint32_t* counter, std::uint32_t groups) noexcept
                    : counter_(counter), groups_(groups)
                {
                }

                /**
                 * @brief Returns once every group of the launch has called it as often as
                 *        @p group has: the leader counts the group in and polls alone.
                 * @pre Every item of every group calls it, the same number of times.
                 */
                template<typename Group>
                void arrive_and_wait(const Group& group)
                {
                    ++passed_;
                    if (groups_ == 1)
                    {
                        sycl::group_barrier(group);
                        return;
                    }
                    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
                    sycl::group_barrier(group);
                    if (group.leader())
                    {
                        const std::uint32_t open = passed_ * groups_;
                        std::uint32_t seen = cell().fetch_add(1U) + 1U;
                        while (seen < open)
                            seen = cell().load();
                        sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
                    }
                    sycl::group_barrier(group);
                }

                /**
                 * @brief Counts the group out; the last group of the launch zeroes the counter.
                 * @pre Every item of the group calls it once, after its last arrive_and_wait().
                 */
                template<typename Group>
                void finish(const Group& group) const
                {
                    if (groups_ == 1)
                        return;
                    sycl::group_barrier(group);
                    if (group.leader())
                    {
                        const std::uint32_t last = (passed_ + 1U) * groups_ - 1U;
                        if (cell().fetch_add(1U) == last)
                            cell().store(0U);
                    }
                }

            private:
                /// @brief Names a relaxed atomic view of the counter at device scope.
                using Cell = sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed,
                                              sycl::memory_scope::device,
                                              sycl::access::address_space::global_space>;

                /** @brief Returns the counter cell. */
                [[nodiscard]] Cell cell() const noexcept
                {
                    return Cell(*counter_);
                }

                /// @brief The arrival count of the launch.
                std::uint32_t* counter_;

                /// @brief Work-groups of the launch.
                std::uint32_t groups_;

                /// @brief Barriers this item has passed; every item of the launch agrees on it.
                std::uint32_t passed_ = 0;
        };
    } // namespace Launch
} // namespace SushiBLAS
