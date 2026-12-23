/**************************************************************************/
/* kernel_group_limit.hpp                                                 */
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
 * @file kernel_group_limit.hpp
 * @brief Declares most_group_items, the largest work-group a device gives one kernel.
 * @author Mustafa Garip
 * @see modules/foundation/launch/README.md
 */

#pragma once

#include <cstddef>
#include <mutex>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

namespace SushiBLAS
{
    namespace Launch
    {
        /**
         * @brief Returns the most work-items a group of Kernel may hold on the device of
         *        @p queue, or 0 where the kernel cannot be built; a kernel of many registers gets
         *        fewer than the device's own limit.
         *
         * The answer is kept per device, since the query builds a kernel bundle.
         */
        template<typename Kernel>
        [[nodiscard]] std::size_t most_group_items(const sycl::queue& queue)
        {
            static std::mutex guard;
            static std::vector<std::pair<sycl::device, std::size_t>> known;

            const sycl::device device = queue.get_device();
            const std::lock_guard<std::mutex> lock(guard);
            for (const std::pair<sycl::device, std::size_t>& answer : known)
            {
                if (answer.first == device)
                    return answer.second;
            }

            std::size_t items = 0;
            try
            {
                const sycl::kernel_id id = sycl::get_kernel_id<Kernel>();
                const auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
                    queue.get_context(), {device}, {id});
                items = bundle.get_kernel(id)
                            .template get_info<
                                sycl::info::kernel_device_specific::work_group_size>(device);
            }
            catch (const sycl::exception&)
            {
                items = 0;
            }
            known.emplace_back(device, items);
            return items;
        }
    } // namespace Launch
} // namespace SushiBLAS
