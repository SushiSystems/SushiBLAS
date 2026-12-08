/**************************************************************************/
/* work_sharing_switch.hpp                                                */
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
 * @file work_sharing_switch.hpp
 * @brief Declares WorkSharingSwitch, the port Engine::set_work_sharing hands the sharing to.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/engine/work_sharing.hpp>

namespace SushiBLAS
{
    /**
     * @brief Applies a WorkSharing to whatever runs the engine's graphs.
     *
     * RuntimeWorkSharingSwitch passes it to a SushiRuntime::Runtime; HostWorkSharingSwitch keeps
     * it, since a host engine runs on one device. An Engine owns one, given by its constructor.
     * @see modules/engine/engine/README.md
     */
    class WorkSharingSwitch
    {
        public:
            WorkSharingSwitch(const WorkSharingSwitch&) = delete;
            WorkSharingSwitch& operator=(const WorkSharingSwitch&) = delete;
            WorkSharingSwitch(WorkSharingSwitch&&) = delete;
            WorkSharingSwitch& operator=(WorkSharingSwitch&&) = delete;
            virtual ~WorkSharingSwitch() = default;

            /** @brief Applies @p sharing to every graph run from now on. */
            virtual void apply(WorkSharing sharing) = 0;

        protected:
            /** @brief Lets an adapter construct itself; the port is never built alone. */
            WorkSharingSwitch() = default;
    };
} // namespace SushiBLAS
