/**************************************************************************/
/* held_event.hpp                                                         */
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
 * @file held_event.hpp
 * @brief Declares HeldEvent, an event that stays incomplete until a test releases it.
 * @author Mustafa Garip
 */

#pragma once

#include <future>

#include <sycl/sycl.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Owns a host task that waits for release(), so a test can hand its event out as a dependency not yet met. */
        class HeldEvent final
        {
            public:
                /** @brief Submits the waiting host task to queue. */
                explicit HeldEvent(sycl::queue& queue)
                    : event_(queue.submit([gate = gate_.get_future().share()](sycl::handler& h)
                      {
                          h.host_task([gate] { gate.wait(); });
                      }))
                {

                }

                /** @brief Releases the host task and waits for it. */
                ~HeldEvent()
                {
                    release();
                    event_.wait();
                }

                HeldEvent(const HeldEvent&) = delete;
                HeldEvent& operator=(const HeldEvent&) = delete;
                HeldEvent(HeldEvent&&) = delete;
                HeldEvent& operator=(HeldEvent&&) = delete;

                /** @brief Returns the event of the host task. */
                [[nodiscard]] const sycl::event& event() const noexcept
                {
                    return event_;
                }

                /** @brief Lets the host task end; a second call does nothing. */
                void release()
                {
                    if (released_)
                        return;
                    released_ = true;
                    gate_.set_value();
                }

            private:
                /// @brief Opens the wait of the host task.
                std::promise<void> gate_;

                /// @brief The event of the host task.
                sycl::event event_;

                /// @brief Whether gate_ is open.
                bool released_ = false;
        };

        /** @brief Returns whether the command behind event has completed. */
        [[nodiscard]] inline bool is_complete(const sycl::event& event)
        {
            return event.get_info<sycl::info::event::command_execution_status>() ==
                   sycl::info::event_command_status::complete;
        }
    } // namespace Test
} // namespace SushiBLAS
