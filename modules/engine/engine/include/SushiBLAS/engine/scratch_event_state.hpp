/**************************************************************************/
/* scratch_event_state.hpp                                                */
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
 * @file scratch_event_state.hpp
 * @brief Declares how the scratch shelf reads and waits on the events of the work on a block.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <vector>
#include <exception>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/tensor/owner_queue.hpp>
#include <SushiBLAS/engine/engine_log_category.hpp>
#include <SushiBLAS/engine/scratch_work_watcher.hpp>

namespace SushiBLAS
{
    namespace Detail
    {
        /** @brief Names where the work on a returned scratch block stands. */
        enum class ScratchWorkState : std::uint8_t
        {
            Running,  /**< An event has not completed. */
            Complete, /**< Every event completed. */
            Failed    /**< A query or a wait on an event threw. */
        };

        /**
         * @brief Returns the state of the work @p events end, read through @p watcher.
         *
         * A query that throws is logged and reads as Failed.
         */
        [[nodiscard]] inline ScratchWorkState
        scratch_work_state(const std::vector<sycl::event>& events,
                           const ScratchWorkWatcher& watcher) noexcept
        {
            ScratchWorkState state = ScratchWorkState::Complete;
            for (const sycl::event& event : events)
            {
                try
                {
                    if (!watcher.has_completed(event))
                        state = ScratchWorkState::Running;
                }
                catch (const std::exception& error)
                {
                    SB_LOG_WARN(K_ENGINE_LOG_CATEGORY,
                                "A scratch block's event could not be queried: {}", error.what());
                    return ScratchWorkState::Failed;
                }
                catch (...)
                {
                    SB_LOG_WARN(K_ENGINE_LOG_CATEGORY,
                                "A scratch block's event could not be queried.");
                    return ScratchWorkState::Failed;
                }
            }
            return state;
        }

        /**
         * @brief Waits through @p watcher for every event in @p events and for @p queue when it names one.
         * @return Failed when a wait threw, which is logged; else Complete.
         */
        [[nodiscard]] inline ScratchWorkState
        wait_for_scratch_work(const std::vector<sycl::event>& events, OwnerQueue queue,
                              const ScratchWorkWatcher& watcher) noexcept
        {
            try
            {
                watcher.wait(events, queue);
                return ScratchWorkState::Complete;
            }
            catch (const std::exception& error)
            {
                SB_LOG_WARN(K_ENGINE_LOG_CATEGORY,
                            "A wait on a scratch block's work failed: {}", error.what());
            }
            catch (...)
            {
                SB_LOG_WARN(K_ENGINE_LOG_CATEGORY, "A wait on a scratch block's work failed.");
            }
            return ScratchWorkState::Failed;
        }
    } // namespace Detail
} // namespace SushiBLAS
