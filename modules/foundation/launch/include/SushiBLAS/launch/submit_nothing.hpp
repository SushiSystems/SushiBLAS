/**************************************************************************/
/* submit_nothing.hpp                                                     */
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
 * @file submit_nothing.hpp
 * @brief Declares submit_nothing, the event of a kernel that has no element to write.
 * @author Mustafa Garip
 * @see modules/foundation/launch/README.md
 */

#pragma once

#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/recording_queue.hpp>

namespace SushiBLAS
{
    namespace Launch
    {
        namespace Detail
        {
            /** @brief Does nothing in one work-item. */
            struct NothingKernel
            {
                /** @brief Returns at once. */
                void operator()() const noexcept
                {

                }
            };

            /**
             * @brief Returns an event that completes after every event of deps and writes nothing.
             * @tparam Kernel The empty kernel, compiled by the sources that call this alone.
             * @return A completed event when deps is empty, with nothing submitted; on a queue that
             *         records, the event of a kernel of its graph.
             * @see modules/foundation/launch/README.md
             */
            template <typename Kernel = NothingKernel>
            [[nodiscard]] sycl::event submit_nothing(sycl::queue& queue,
                                                     const std::vector<sycl::event>& deps)
            {
                if (deps.empty() && !Device::records_commands(queue))
                    return sycl::event();

                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    h.single_task(Kernel{});
                });
            }
        } // namespace Detail
    } // namespace Launch
} // namespace SushiBLAS
