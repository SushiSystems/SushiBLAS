/**************************************************************************/
/* slowest_part.hpp                                                       */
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
 * @file slowest_part.hpp
 * @brief Declares SlowestPart, which tells how far the parts of a work are behind their best.
 * @author Mustafa Garip
 * @see applications/benchmarks/device_ceilings/README.md
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>

namespace SushiBLAS
{
    namespace Ceilings
    {
        /**
         * @brief Compares each part of a repeated work with the best time that part has had. In
         *        the sum of the parts, one the memory bounds hides a core that runs slow.
         * @tparam Parts How many parts the work has; at least 1.
         */
        template<std::size_t Parts>
        class SlowestPart final
        {
            static_assert(Parts > 0, "a work has at least one part");

            public:
                /** @brief Starts without a best time. */
                SlowestPart() noexcept
                {
                    best_.fill(std::numeric_limits<double>::infinity());
                }

                /**
                 * @brief Takes the time of each part of one run, in the same order every time.
                 * @pre Every time is above 0.
                 * @return How many times its best the slowest part took; 1 when none is behind.
                 */
                [[nodiscard]] double behind(const std::array<double, Parts>& seconds) noexcept
                {
                    double most = 1.0;
                    for (std::size_t part = 0; part < Parts; ++part)
                    {
                        best_[part] = std::min(best_[part], seconds[part]);
                        most = std::max(most, seconds[part] / best_[part]);
                    }
                    return most;
                }

            private:
                /// @brief The shortest time of each part so far.
                std::array<double, Parts> best_;
        };
    } // namespace Ceilings
} // namespace SushiBLAS
