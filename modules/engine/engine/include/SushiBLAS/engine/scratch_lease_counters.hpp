/**************************************************************************/
/* scratch_lease_counters.hpp                                             */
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
 * @file scratch_lease_counters.hpp
 * @brief Declares ScratchLeaseCounters, the counts of how the scratch shelf answered its leases.
 * @author Mustafa Garip
 */

#pragma once

#include <atomic>
#include <cstdint>

#include <SushiBLAS/engine/profile_hooks.hpp>

namespace SushiBLAS
{
    namespace Detail
    {
        /**
         * @brief Counts the leases an idle block answered, the pooled ones that allocated and the
         *        ones above the size classes that allocated.
         * @see modules/engine/engine/README.md
         */
        class ScratchLeaseCounters final
        {
            public:
                /** @brief Counts one lease of kind @p kind here and in the profile hooks. */
                void count(Internal::ScratchLeaseKind kind) noexcept
                {
                    switch (kind)
                    {
                        case Internal::ScratchLeaseKind::PoolHit:
                            hits_.fetch_add(1, std::memory_order_relaxed);
                            break;
                        case Internal::ScratchLeaseKind::PoolMiss:
                            misses_.fetch_add(1, std::memory_order_relaxed);
                            break;
                        case Internal::ScratchLeaseKind::Unpooled:
                            unpooled_.fetch_add(1, std::memory_order_relaxed);
                            break;
                    }
                    Internal::count_scratch_lease(kind);
                }

                /** @brief Returns how many leases an idle block answered. */
                [[nodiscard]] std::uint64_t hits() const noexcept
                {
                    return hits_.load(std::memory_order_relaxed);
                }

                /** @brief Returns how many pooled leases found their class empty and allocated. */
                [[nodiscard]] std::uint64_t misses() const noexcept
                {
                    return misses_.load(std::memory_order_relaxed);
                }

                /** @brief Returns how many leases above the size classes allocated. */
                [[nodiscard]] std::uint64_t unpooled() const noexcept
                {
                    return unpooled_.load(std::memory_order_relaxed);
                }

            private:
                /// @brief How many leases an idle block answered.
                std::atomic<std::uint64_t> hits_{0};

                /// @brief How many pooled leases found their class empty.
                std::atomic<std::uint64_t> misses_{0};

                /// @brief How many leases were above the pooled size and allocated.
                std::atomic<std::uint64_t> unpooled_{0};
        };
    } // namespace Detail
} // namespace SushiBLAS
