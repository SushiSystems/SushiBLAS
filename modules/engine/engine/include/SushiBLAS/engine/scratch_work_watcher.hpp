/**************************************************************************/
/* scratch_work_watcher.hpp                                               */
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
 * @file scratch_work_watcher.hpp
 * @brief Declares ScratchWorkWatcher, the port the scratch shelf reads and waits on work through.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/tensor/owner_queue.hpp>

namespace SushiBLAS
{
    namespace Detail
    {
        /**
         * @brief Reads and waits on the events of the work on a scratch block; SyclWorkWatcher
         *        asks SYCL, a test double answers as it is told.
         * @see modules/engine/engine/README.md
         */
        class ScratchWorkWatcher
        {
            public:
                ScratchWorkWatcher(const ScratchWorkWatcher&) = delete;
                ScratchWorkWatcher& operator=(const ScratchWorkWatcher&) = delete;
                ScratchWorkWatcher(ScratchWorkWatcher&&) = delete;
                ScratchWorkWatcher& operator=(ScratchWorkWatcher&&) = delete;
                virtual ~ScratchWorkWatcher() = default;

                /**
                 * @brief Reports whether @p event has completed.
                 * @throws std::exception when the event cannot be queried.
                 */
                [[nodiscard]] virtual bool has_completed(const sycl::event& event) const = 0;

                /**
                 * @brief Waits for every event in @p events and, when @p queue names one, for all
                 *        of its work.
                 * @throws std::exception when a wait fails.
                 */
                virtual void wait(const std::vector<sycl::event>& events,
                                  OwnerQueue queue) const = 0;

            protected:
                /** @brief Lets an adapter construct itself; the port is never built alone. */
                ScratchWorkWatcher() = default;
        };
    } // namespace Detail
} // namespace SushiBLAS
