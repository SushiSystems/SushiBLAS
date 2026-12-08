/**************************************************************************/
/* runtime_work_sharing_switch.hpp                                        */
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
 * @file runtime_work_sharing_switch.hpp
 * @brief Declares RuntimeWorkSharingSwitch, the adapter that passes the sharing to a SushiRuntime::Runtime.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/engine/work_sharing.hpp>
#include <SushiBLAS/engine/work_sharing_switch.hpp>

namespace SushiRuntime
{
    class Runtime;
} // namespace SushiRuntime

namespace SushiBLAS
{
    /**
     * @brief Passes every sharing it is given to Runtime::set_work_sharing.
     * @see modules/engine/engine/README.md
     */
    class RuntimeWorkSharingSwitch final : public WorkSharingSwitch
    {
        public:
            /**
             * @brief Binds the switch to the runtime it sets.
             * @param runtime Must outlive the switch.
             */
            explicit RuntimeWorkSharingSwitch(SushiRuntime::Runtime& runtime) noexcept
                : runtime_(&runtime)
            {

            }

            /** @brief Sets the runtime's sharing to the enumerator of the same name. */
            void apply(WorkSharing sharing) override;

        private:
            /// @brief The runtime set; never null.
            SushiRuntime::Runtime* runtime_;
    };
} // namespace SushiBLAS
