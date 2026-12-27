/**************************************************************************/
/* run_work_recorder.hpp                                                  */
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
 * @file run_work_recorder.hpp
 * @brief Declares RunWorkRecorder, the run observer that sums what the runs of a row dispatched.
 * @author Mustafa Garip
 * @see modules/operations/benchmark_harness/README.md
 */

#pragma once

#include <algorithm>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <SushiRuntime/report/node_event_record.hpp>
#include <SushiRuntime/report/node_table.hpp>
#include <SushiRuntime/report/run_observer.hpp>

#include <SushiBLAS/benchmark_harness/result_row.hpp>

namespace SushiBLAS
{
    namespace Bench
    {
        /**
         * @brief Adds up the stated costs, the dispatches and the node names of the runs it sees.
         *
         * A node states the cost of one dispatch, and a run leaves one record a dispatch, so the
         * cost counts once for each record. Host records are left out.
         * @see modules/operations/benchmark_harness/README.md
         */
        class RunWorkRecorder final : public SushiRuntime::RunObserver
        {
            public:
                /** @brief Adds the dispatches of one run. */
                void on_run(const SushiRuntime::RunObservation& run) noexcept override
                {
                    const std::lock_guard<std::mutex> lock(mutex_);
                    for (const SushiRuntime::NodeEventRecord& record : run.events)
                    {
                        if (record.device_index == SushiRuntime::K_HOST_DEVICE_INDEX)
                            continue;
                        add(run.table ? run.table->find(record.node_index) : nullptr);
                    }
                }

                /**
                 * @brief Returns the work of one iteration of the runs seen since the last call,
                 *        and starts again from nothing.
                 * @param iterations How many iterations those runs were; at least 1.
                 */
                [[nodiscard]] RowWork take(double iterations)
                {
                    const std::lock_guard<std::mutex> lock(mutex_);
                    RowWork work = std::exchange(total_, RowWork{});
                    work.dispatches /= iterations;
                    if (std::exchange(uncosted_, false) || !work.cost)
                    {
                        work.cost.reset();
                        return work;
                    }
                    work.cost->operations /= iterations;
                    work.cost->read_bytes /= iterations;
                    work.cost->written_bytes /= iterations;
                    return work;
                }

            private:
                /** @brief Adds one dispatch of the node @p node describes; null when none does. */
                void add(const SushiRuntime::NodeTableRow* node)
                {
                    total_.dispatches += 1.0;
                    if (node != nullptr && std::find(total_.kernels.begin(), total_.kernels.end(),
                                                     node->name) == total_.kernels.end())
                        total_.kernels.push_back(node->name);
                    if (node == nullptr || !node->cost)
                    {
                        uncosted_ = true;
                        return;
                    }
                    if (!total_.cost)
                        total_.cost.emplace();
                    total_.cost->operations += static_cast<double>(node->cost->operations);
                    total_.cost->read_bytes += static_cast<double>(node->cost->read_bytes);
                    total_.cost->written_bytes += static_cast<double>(node->cost->written_bytes);
                }

                /// @brief Guards the sums, which a runtime thread writes.
                std::mutex mutex_;

                /// @brief The sums since the last take(); its variants stay empty.
                RowWork total_;

                /// @brief Whether a dispatch since the last take() stated no cost.
                bool uncosted_ = false;
        };
    } // namespace Bench
} // namespace SushiBLAS
