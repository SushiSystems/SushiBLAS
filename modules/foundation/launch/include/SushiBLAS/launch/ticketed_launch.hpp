/**************************************************************************/
/* ticketed_launch.hpp                                                    */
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
 * @file ticketed_launch.hpp
 * @brief Declares how a launch whose groups wait on smaller tickets is sized and submitted.
 * @author Mustafa Garip
 * @see modules/foundation/launch/README.md
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/logger.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/launch/recording_queue.hpp>

namespace SushiBLAS
{
    namespace Launch
    {
        /**
         * @brief Runs Kernel with `use_root_sync`, so every group of the launch is resident at
         *        once; on CUDA it is a cooperative launch.
         */
        template<typename Kernel>
        struct RootSynchronised
        {
            /** @brief The kernel each item runs. */
            Kernel kernel;

            /** @brief Runs the kernel for @p item. */
            SUSHIBLAS_ALWAYS_INLINE void operator()(sycl::nd_item<1> item) const
            {
                kernel(item);
            }

            /** @brief Returns the launch property that places every group at once. */
            [[nodiscard]] auto get(sycl::ext::oneapi::experimental::properties_tag) const
            {
                return sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};
            }
        };

        /** @brief Holds the groups a ticketed launch runs and how; 0 groups when it cannot run. */
        struct TicketedLaunch
        {
            std::uint32_t groups = 0;       /**< Work-groups launched; each loops over tickets. */
            bool root_synchronised = false; /**< Whether the launch takes RootSynchronised. */
        };

        /**
         * @brief Returns how a launch of @p tickets tickets runs on the device of @p profile.
         *
         * A device that promises work-group progress runs one group a ticket; any other runs at
         * most the groups @p co_resident returns, root-synchronised, and none when it returns 0.
         * @param co_resident Callable `std::size_t()`, called only when the device promises none.
         */
        template<typename CoResident>
        [[nodiscard]] TicketedLaunch plan_ticketed_launch(const Device::Profile& profile,
                                                          std::size_t tickets,
                                                          CoResident&& co_resident)
        {
            constexpr std::size_t K_MOST = std::numeric_limits<std::uint32_t>::max();
            if (tickets == 0)
                return TicketedLaunch{};
            if (profile.supports_group_progress)
                return TicketedLaunch{static_cast<std::uint32_t>(std::min(tickets, K_MOST)), false};

            const std::size_t resident = std::min(co_resident(), K_MOST);
            if (resident == 0)
                return TicketedLaunch{};
            return TicketedLaunch{static_cast<std::uint32_t>(std::min(tickets, resident)), true};
        }

        /**
         * @brief Returns how many groups of @p items items and @p local_bytes of local memory
         *        the device of @p queue holds at once for RootSynchronised<Kernel>, or 0.
         *
         * The answer is kept per device and size, since the query builds a kernel bundle.
         */
        template<typename Kernel>
        [[nodiscard]] std::size_t co_resident_groups(sycl::queue& queue, std::size_t items,
                                                     std::size_t local_bytes)
        {
            namespace Experimental = sycl::ext::oneapi::experimental;
            using Launched = RootSynchronised<Kernel>;
            struct Known
            {
                sycl::device device;     /**< The device asked. */
                std::size_t items;       /**< Items of one group. */
                std::size_t local_bytes; /**< Local memory of one group. */
                std::size_t groups;      /**< The answer. */
            };
            static std::mutex guard;
            static std::vector<Known> known;

            const sycl::device device = queue.get_device();
            const std::lock_guard<std::mutex> lock(guard);
            for (const Known& entry : known)
            {
                if (entry.device == device && entry.items == items &&
                    entry.local_bytes == local_bytes)
                    return entry.groups;
            }

            std::size_t groups = 0;
            try
            {
                const sycl::kernel_id id = sycl::get_kernel_id<Launched>();
                const auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
                    queue.get_context(), {device}, {id});
                groups = bundle.get_kernel(id)
                             .template ext_oneapi_get_info<
                                 Experimental::info::kernel_queue_specific::max_num_work_groups>(
                                 queue, sycl::range<1>{items}, local_bytes);
            }
            catch (const sycl::exception&)
            {
                groups = 0;
            }
            known.push_back(Known{device, items, local_bytes, groups});
            return groups;
        }

        /**
         * @brief Submits @p launch groups of @p items items, root-synchronised when it says so.
         * @param make Callable `Kernel(sycl::handler&, std::uint32_t groups)`; it allocates the
         *        kernel's local memory on the handler.
         * @pre launch.groups > 0.
         * @throws std::runtime_error when a root-synchronised launch meets a queue that records:
         *         a command graph holds no cooperative launch.
         */
        template<typename Kernel, typename Make>
        [[nodiscard]] sycl::event submit_ticketed(sycl::queue& queue, const TicketedLaunch& launch,
                                                  std::size_t items,
                                                  const std::vector<sycl::event>& deps,
                                                  Make&& make)
        {
            SB_THROW_IF(launch.root_synchronised && Device::records_commands(queue),
                        "A launch whose groups are resident at once is not recorded into a command "
                        "graph.");
            const sycl::nd_range<1> range{
                sycl::range<1>{static_cast<std::size_t>(launch.groups) * items},
                sycl::range<1>{items}};
            return queue.submit([&](sycl::handler& h)
            {
                h.depends_on(deps);
                Kernel kernel = make(h, launch.groups);
                if (launch.root_synchronised)
                    h.parallel_for(range, RootSynchronised<Kernel>{std::move(kernel)});
                else
                    h.parallel_for(range, std::move(kernel));
            });
        }
    } // namespace Launch
} // namespace SushiBLAS
