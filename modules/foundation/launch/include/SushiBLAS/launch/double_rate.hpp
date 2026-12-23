/**************************************************************************/
/* double_rate.hpp                                                        */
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
 * @file double_rate.hpp
 * @brief Declares has_fast_doubles, which tells the compute architectures by their FLOAT64 rate.
 * @author Mustafa Garip
 * @see modules/foundation/launch/README.md
 */

#pragma once

#include <SushiBLAS/launch/device_architecture.hpp>

namespace SushiBLAS
{
    namespace Device
    {
        /**
         * @brief Returns whether a unit of @p architecture runs FLOAT64 arithmetic at half its
         *        FLOAT32 rate or more; false for an architecture this function does not name.
         */
        [[nodiscard]] constexpr bool has_fast_doubles(Architecture architecture) noexcept
        {
            switch (architecture)
            {
                case Architecture::NvidiaSm70:
                case Architecture::NvidiaSm80:
                case Architecture::NvidiaSm90:
                case Architecture::AmdGfx908:
                case Architecture::AmdGfx90a:
                case Architecture::AmdGfx942:
                case Architecture::IntelPVC:
                    return true;
                default:
                    return false;
            }
        }
    } // namespace Device
} // namespace SushiBLAS
