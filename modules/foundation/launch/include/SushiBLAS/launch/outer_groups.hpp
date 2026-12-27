/**************************************************************************/
/* outer_groups.hpp                                                       */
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
 * @file outer_groups.hpp
 * @brief Declares the most work-groups an outer axis of a launch takes, OuterFold and submit_in_batches.
 * @author Mustafa Garip
 * @see modules/foundation/launch/README.md
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

namespace SushiBLAS
{
    namespace Launch
    {
        namespace Detail
        {
            /** @brief Holds the most work-groups every axis but the last takes: a CUDA grid's 65,535. */
            inline constexpr std::size_t K_MOST_OUTER_GROUPS = 65535;

            /** @brief Holds how the outer axis of a two-dimensional launch is laid beside itself. */
            struct OuterFold
            {
                std::size_t outer = 0;  /**< The outer extent that is launched. */
                std::size_t copies = 1; /**< The outer indices one launched outer index covers. */
            };

            /**
             * @brief Returns the fold of an outer extent into at most K_MOST_OUTER_GROUPS indices.
             * @see modules/foundation/launch/README.md
             */
            [[nodiscard]] constexpr OuterFold fold_outer(std::size_t extent) noexcept
            {
                if (extent <= K_MOST_OUTER_GROUPS)
                    return OuterFold{extent, 1};

                const std::size_t copies = (extent - 1) / K_MOST_OUTER_GROUPS + 1;
                return OuterFold{(extent - 1) / copies + 1, copies};
            }

            /**
             * @brief Submits count batch entries in runs of at most most, each run after the one before.
             * @param submit Callable `(int64_t first, int64_t entries, const std::vector<sycl::event>& deps)
             *        -> sycl::event`.
             * @pre count and most are above zero.
             * @return The event of the last run, which completes after every other.
             */
            template<typename Submit>
            [[nodiscard]] sycl::event submit_in_batches(std::int64_t count, std::int64_t most,
                                                        const std::vector<sycl::event>& deps,
                                                        const Submit& submit)
            {
                sycl::event last = submit(std::int64_t{0}, std::min(count, most), deps);
                for (std::int64_t first = most; first < count; first += most)
                    last = submit(first, std::min(count - first, most),
                                  std::vector<sycl::event>{last});
                return last;
            }
        } // namespace Detail
    } // namespace Launch
} // namespace SushiBLAS
