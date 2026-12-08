/**************************************************************************/
/* sycl_work_watcher.hpp                                                  */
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
 * @file sycl_work_watcher.hpp
 * @brief Declares SyclWorkWatcher, the ScratchWorkWatcher that asks SYCL.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/engine/scratch_work_watcher.hpp>

namespace SushiBLAS
{
    namespace Detail
    {
        /**
         * @brief Reads an event's execution status and waits through SYCL.
         * @see modules/engine/engine/README.md
         */
        class SyclWorkWatcher final : public ScratchWorkWatcher
        {
            public:
                /** @brief Builds the watcher; it holds nothing. */
                SyclWorkWatcher() = default;

                /** @brief Reports whether the event's command status is complete. */
                [[nodiscard]] bool has_completed(const sycl::event& event) const override
                {
                    return event.get_info<sycl::info::event::command_execution_status>() ==
                           sycl::info::event_command_status::complete;
                }

                /** @brief Waits on the events, then on the whole queue when one is given. */
                void wait(const std::vector<sycl::event>& events, sycl::queue* queue) const override
                {
                    sycl::event::wait(events);
                    if (queue != nullptr)
                        queue->wait();
                }
        };
    } // namespace Detail
} // namespace SushiBLAS
