/**************************************************************************/
/* working_set_sizes.hpp                                                  */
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
 * @file working_set_sizes.hpp
 * @brief Declares the working-set sizes a sweep of the memory hierarchy visits.
 * @author Mustafa Garip
 * @see applications/benchmarks/device_ceilings/README.md
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

namespace SushiBLAS
{
    namespace Ceilings
    {
        /** @brief Holds the smallest working set of a sweep, in bytes. */
        inline constexpr std::uint64_t K_SMALLEST_SET = 16U * 1024U;

        /**
         * @brief Returns the sizes from K_SMALLEST_SET up to @p largest, each twice the one before.
         * @return At least K_SMALLEST_SET.
         */
        [[nodiscard]] inline std::vector<std::uint64_t> working_set_sizes(std::uint64_t largest)
        {
            std::vector<std::uint64_t> sizes{K_SMALLEST_SET};
            while (sizes.back() * 2U <= largest)
                sizes.push_back(sizes.back() * 2U);
            return sizes;
        }

        /**
         * @brief Returns the largest working set to sweep on @p device: past its caches and at
         *        least @p wanted, within what one allocation may take of its memory.
         */
        [[nodiscard]] inline std::uint64_t largest_working_set(const sycl::device& device,
                                                               std::uint64_t wanted)
        {
            constexpr std::uint64_t K_PAST_CACHE = 4U;
            const std::uint64_t cache =
                device.get_info<sycl::info::device::global_mem_cache_size>();
            const std::uint64_t room =
                std::min<std::uint64_t>(device.get_info<sycl::info::device::max_mem_alloc_size>(),
                                        device.get_info<sycl::info::device::global_mem_size>() / 4U);
            return std::min(std::max(wanted, cache * K_PAST_CACHE), room);
        }
    } // namespace Ceilings
} // namespace SushiBLAS
