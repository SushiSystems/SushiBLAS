/**************************************************************************/
/* working_set_walk.hpp                                                   */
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
 * @file working_set_walk.hpp
 * @brief Declares how the work-groups of the memory kernels walk a working set
 * @author Mustafa Garip
 * @see applications/benchmarks/device_ceilings/README.md
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>

#include <span_meter.hpp>

namespace SushiBLAS
{
    namespace Ceilings
    {
        /** @brief Returns the largest power of two that is at most @p value; at least 1. */
        [[nodiscard]] constexpr std::size_t power_of_two_at_most(std::size_t value) noexcept
        {
            std::size_t power = 1;
            while (power * 2U <= value)
                power *= 2U;
            return power;
        }

        /**
         * @brief Returns the run a work-group reads first, spread over the set.
         * @pre runs is a power of two.
         */
        [[nodiscard]] constexpr std::uint64_t first_run(std::uint64_t group,
                                                        std::uint64_t runs) noexcept
        {
            return ((group * 0x9E3779B97F4A7C15U) >> 32U) & (runs - 1U);
        }

        /**
         * @brief Returns the run a work-group reads after @p run. Each group has an order of its
         *        own, and reads every run once before it reads one again.
         * @pre runs is a power of two.
         */
        [[nodiscard]] constexpr std::uint64_t next_run(std::uint64_t run, std::uint64_t group,
                                                       std::uint64_t runs) noexcept
        {
            return (run * 5U + group * 2U + 1U) & (runs - 1U);
        }

        /** @brief Names how the work-groups of a copy share the rows of a buffer. */
        enum class RowOrder : std::uint8_t
        {
            Contiguous, /**< Each group has a run of neighbouring rows, as a prefetcher wants. */
            Interleaved /**< Neighbouring rows belong to neighbouring groups, as a GPU wants. */
        };

        /**
         * @brief Returns how many of @p groups work-groups of @p local items run at once on a
         *        device that holds @p items; all of them when that is unknown, zero.
         */
        [[nodiscard]] constexpr std::size_t resident_groups(std::size_t groups, std::size_t local,
                                                            std::size_t items) noexcept
        {
            if (items == 0)
                return groups;
            const std::size_t held = items < local ? 1U : items / local;
            return held < groups ? held : groups;
        }

        /** @brief Returns the work-items an Intel GPU holds at once; zero for any other device. */
        [[nodiscard]] inline std::size_t work_items_held(
            [[maybe_unused]] const sycl::device& device,
            [[maybe_unused]] std::size_t sub_group_size)
        {
#if defined(SYCL_EXT_INTEL_DEVICE_INFO)
            namespace Intel = sycl::ext::intel::info::device;
            if (device.has(sycl::aspect::ext_intel_gpu_eu_count) &&
                device.has(sycl::aspect::ext_intel_gpu_hw_threads_per_eu))
                return static_cast<std::size_t>(device.get_info<Intel::gpu_eu_count>()) *
                       device.get_info<Intel::gpu_hw_threads_per_eu>() * sub_group_size;
#endif
            return 0;
        }

        /**
         * @brief Holds the shape of a memory kernel's launch.
         * @tparam WordT What one work-item moves at once.
         * @tparam ROWS Rows of a block; a row holds one word of each work-item of a group.
         */
        template<typename WordT, std::size_t ROWS>
        struct Walk
        {
            using Word = WordT; /**< What one work-item moves at once. */

            /** @brief Holds the rows a work-item reads in one step. */
            static constexpr std::size_t K_ROWS = ROWS;

            std::size_t groups;   /**< Work-groups of a launch that shares no rows out. */
            std::size_t local;    /**< Work-items of a group, a power of two. */
            std::size_t resident; /**< Groups the device runs at once, at most groups. */
            RowOrder order;       /**< How groups that share rows out divide them. */

            /** @brief Returns the bytes of a row. */
            [[nodiscard]] constexpr std::size_t row_bytes() const noexcept
            {
                return local * sizeof(Word);
            }

            /** @brief Returns the bytes of a block. */
            [[nodiscard]] constexpr std::size_t block_bytes() const noexcept
            {
                return row_bytes() * ROWS;
            }
        };

        /**
         * @brief Calls @p visitor with the Walk that suits the device: one 32-bit word a work-item
         *        in groups of the sub-group width on a CPU, four words in groups of 256 on a GPU.
         */
        template<typename Visitor>
        decltype(auto) visit_walk(const SpanMeter& spans, Visitor&& visitor)
        {
            constexpr std::size_t K_GPU_ITEMS = 256;
            const sycl::device device = spans.queue().get_device();
            const Device::Profile profile = Device::profile_for(device);
            const std::size_t units = spans.compute_units();
            if (profile.is_cpu)
                return std::forward<Visitor>(visitor)(Walk<std::uint32_t, 8>{
                    units * 4U, power_of_two_at_most(profile.sub_group_size), units,
                    RowOrder::Contiguous});
            const std::size_t local =
                power_of_two_at_most(std::min(K_GPU_ITEMS, profile.max_work_group_size));
            const std::size_t held = work_items_held(device, profile.sub_group_size);
            return std::forward<Visitor>(visitor)(Walk<sycl::uint4, 4>{
                units * 8U, local, resident_groups(units * 8U, local, held),
                RowOrder::Interleaved});
        }
    } // namespace Ceilings
} // namespace SushiBLAS
