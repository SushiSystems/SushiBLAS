/**************************************************************************/
/* runtime_work_sharing_switch.cpp                                        */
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
 * @file runtime_work_sharing_switch.cpp
 * @brief Defines RuntimeWorkSharingSwitch::apply, which sets the sharing of a SushiRuntime::Runtime.
 * @author Mustafa Garip
 */


#include <SushiRuntime/api/runtime/runtime.hpp>
#include <SushiRuntime/core/work_sharing.hpp>

#include "runtime_work_sharing_switch.hpp"

namespace SushiBLAS
{
    namespace
    {
        /** @brief Returns the runtime's enumerator of the same name as @p sharing. */
        [[nodiscard]] SushiRuntime::WorkSharing to_runtime(WorkSharing sharing) noexcept
        {
            switch (sharing)
            {
                case WorkSharing::Off:
                    return SushiRuntime::WorkSharing::Off;
                case WorkSharing::Time:
                    return SushiRuntime::WorkSharing::Time;
                case WorkSharing::Energy:
                    return SushiRuntime::WorkSharing::Energy;
            }
            return SushiRuntime::WorkSharing::Off;
        }
    } // namespace

    void RuntimeWorkSharingSwitch::apply(WorkSharing sharing)
    {
        runtime_->set_work_sharing(to_runtime(sharing));
    }
} // namespace SushiBLAS
