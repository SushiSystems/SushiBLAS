/**************************************************************************/
/* scripted_work_watcher.hpp                                              */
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
 * @file scripted_work_watcher.hpp
 * @brief Declares ScriptedWorkWatcher, a ScratchWorkWatcher that answers as a test tells it.
 * @author Mustafa Garip
 */

#pragma once

#include <atomic>
#include <future>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include <sycl/sycl.hpp>

#include <SushiBLAS/engine/scratch_work_watcher.hpp>
#include <SushiBLAS/tensor/owner_queue.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Names what a ScriptedWorkWatcher reports for every event. */
        enum class ScriptedAnswer : std::uint8_t
        {
            Complete, /**< Every event has completed. */
            Running,  /**< No event has completed. */
            Throws    /**< Every query throws std::runtime_error. */
        };

        /** @brief Answers every query as told and blocks every wait until a gate opens. */
        class ScriptedWorkWatcher final : public SushiBLAS::Detail::ScratchWorkWatcher
        {
            public:
                /** @brief Answers @p answer and lets every wait through. */
                explicit ScriptedWorkWatcher(ScriptedAnswer answer) : answer_(answer)
                {

                }

                /** @brief Reports the scripted answer for any event. */
                [[nodiscard]] bool has_completed(const sycl::event&) const override
                {
                    queries_asked_.fetch_add(1);
                    const ScriptedAnswer answer = answer_.load();
                    if (answer == ScriptedAnswer::Throws)
                        throw std::runtime_error("The scripted query failed.");
                    return answer == ScriptedAnswer::Complete;
                }

                /** @brief Counts the wait, then blocks until the gate, when one is set, opens. */
                void wait(const std::vector<sycl::event>&, OwnerQueue) const override
                {
                    waits_entered_.fetch_add(1);
                    if (gate_.valid())
                        gate_.wait();
                }

                /** @brief Changes the answer every later query gets. */
                void answer(ScriptedAnswer answer) noexcept { answer_.store(answer); }

                /** @brief Makes every later wait block until @p gate is ready. */
                void hold_waits(std::shared_future<void> gate) { gate_ = std::move(gate); }

                /** @brief Returns how many events have been asked about. */
                [[nodiscard]] std::size_t queries_asked() const noexcept
                {
                    return queries_asked_.load();
                }

                /** @brief Returns how many waits have started. */
                [[nodiscard]] std::size_t waits_entered() const noexcept
                {
                    return waits_entered_.load();
                }

            private:
                /// @brief The answer every query gets.
                std::atomic<ScriptedAnswer> answer_;

                /// @brief The gate every wait blocks on; invalid lets waits through.
                std::shared_future<void> gate_;

                /// @brief How many waits have started; a wait is observed through a const call.
                mutable std::atomic<std::size_t> waits_entered_{0};

                /// @brief How many events have been asked about, through a const call.
                mutable std::atomic<std::size_t> queries_asked_{0};
        };
    } // namespace Test
} // namespace SushiBLAS
