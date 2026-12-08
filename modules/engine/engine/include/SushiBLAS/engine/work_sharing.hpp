/**************************************************************************/
/* work_sharing.hpp                                                       */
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
 * @file work_sharing.hpp
 * @brief Declares WorkSharing, whether and for what the runtime shares one operation among devices.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

namespace SushiBLAS
{
    /**
     * @brief Names whether the runtime cuts a node that states a split into parts on several
     *        devices, and what it sizes the parts for.
     * @see modules/engine/engine/README.md
     */
    enum class WorkSharing : std::uint8_t
    {
        Off,   /**< Every node runs whole on one device. */
        Time,  /**< Parts are sized so the node ends soonest. */
        Energy /**< Parts are sized so the node spends the least energy. */
    };
} // namespace SushiBLAS
