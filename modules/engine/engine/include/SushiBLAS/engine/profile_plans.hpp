/**************************************************************************/
/* profile_plans.hpp                                                      */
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
 * @file profile_plans.hpp
 * @brief Declares ProfilePlans, the plans of one recorded task kept per device Profile.
 * @author Mustafa Garip
 */

#pragma once

#include <deque>
#include <mutex>
#include <cstddef>
#include <utility>

#include <SushiBLAS/launch/device_policy.hpp>

namespace SushiBLAS
{
    /**
     * @brief Keeps the plan of one recorded task for each device Profile, named by the address
     *        Device::profile_for keeps for the process; a body shares one through a shared pointer.
     * @tparam Plan Copyable value a plan function returns.
     * @see modules/engine/engine/README.md
     */
    template<typename Plan>
    class ProfilePlans final
    {
        public:
            ProfilePlans() = default;
            ProfilePlans(const ProfilePlans&) = delete;
            ProfilePlans& operator=(const ProfilePlans&) = delete;
            ProfilePlans(ProfilePlans&&) = delete;
            ProfilePlans& operator=(ProfilePlans&&) = delete;
            ~ProfilePlans() = default;

            /**
             * @brief Returns the plan kept for @p profile, made by @p make on first sight.
             * @param make Callable `(const Device::Profile&) -> Plan`; called at most once per Profile.
             * @return A reference valid for the life of this object.
             */
            template<typename Make>
            [[nodiscard]] const Plan& plan_for(const Device::Profile& profile, Make&& make)
            {
                const std::lock_guard<std::mutex> lock(guard_);
                for (const Entry& entry : plans_)
                {
                    if (entry.first == &profile)
                        return entry.second;
                }
                plans_.emplace_back(&profile, std::forward<Make>(make)(profile));
                return plans_.back().second;
            }

            /** @brief Returns how many Profiles hold a plan. */
            [[nodiscard]] std::size_t size() const
            {
                const std::lock_guard<std::mutex> lock(guard_);
                return plans_.size();
            }

        private:
            /// @brief One Profile and its plan.
            using Entry = std::pair<const Device::Profile*, Plan>;

            /// @brief Serialises every read and write of plans_.
            mutable std::mutex guard_;

            /// @brief The plans, one per Profile; a deque so a returned reference never moves.
            std::deque<Entry> plans_;
    };
} // namespace SushiBLAS
