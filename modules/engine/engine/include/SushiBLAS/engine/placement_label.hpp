/**************************************************************************/
/* placement_label.hpp                                                    */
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
 * @file placement_label.hpp
 * @brief Declares PlacementLabel and NodePlacement, the placement class and key a recorded node carries.
 * @author Mustafa Garip
 */

#pragma once

#include <string>
#include <cstdint>
#include <string_view>

namespace SushiBLAS
{
    /**
     * @brief Names a placement class by a dotted name, such as "sushiai.replica".
     * @see modules/engine/engine/README.md
     */
    class PlacementLabel final
    {
        public:
            /** @brief Holds a copy of the dotted name. */
            explicit PlacementLabel(std::string_view name) : name_(name)
            {

            }

            /** @brief Returns the dotted name. */
            [[nodiscard]] const std::string& name() const noexcept { return name_; }

            /** @brief Returns whether both labels hold the same name. */
            [[nodiscard]] bool operator==(const PlacementLabel& other) const noexcept
            {
                return name_ == other.name_;
            }

            /** @brief Returns whether the labels hold different names. */
            [[nodiscard]] bool operator!=(const PlacementLabel& other) const noexcept
            {
                return name_ != other.name_;
            }

        private:
            /// @brief The dotted name of the class.
            std::string name_;
    };

    /**
     * @brief Holds the placement class and key one recorded node carries.
     * @see modules/engine/engine/README.md
     */
    struct NodePlacement
    {
        PlacementLabel label;  /**< The class the node belongs to. */
        std::uint64_t key = 0; /**< The index within the class, such as a replica; 0 is a key too. */
    };
} // namespace SushiBLAS
