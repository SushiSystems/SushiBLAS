/**************************************************************************/
/* host_work_sharing_switch.hpp                                           */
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
 * @file host_work_sharing_switch.hpp
 * @brief Declares HostWorkSharingSwitch, the adapter of a host engine, which keeps the sharing it is given.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiBLAS/engine/work_sharing.hpp>
#include <SushiBLAS/engine/work_sharing_switch.hpp>

namespace SushiBLAS
{
    /**
     * @brief Keeps the last sharing applied and counts the calls: a host engine runs on one
     *        device and shares nothing.
     * @see modules/engine/engine/README.md
     */
    class HostWorkSharingSwitch final : public WorkSharingSwitch
    {
        public:
            HostWorkSharingSwitch() = default;

            /** @brief Keeps @p sharing as the last one applied. */
            void apply(WorkSharing sharing) override
            {
                applied_ = sharing;
                ++apply_count_;
            }

            /** @brief Returns the last sharing applied, or Off before any. */
            [[nodiscard]] WorkSharing applied() const noexcept { return applied_; }

            /** @brief Returns how many times apply() was called. */
            [[nodiscard]] std::size_t apply_count() const noexcept { return apply_count_; }

        private:
            /// @brief The last sharing applied.
            WorkSharing applied_ = WorkSharing::Off;

            /// @brief The number of apply() calls.
            std::size_t apply_count_ = 0;
    };
} // namespace SushiBLAS
