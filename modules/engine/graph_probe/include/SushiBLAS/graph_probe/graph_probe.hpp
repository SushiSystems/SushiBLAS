/**************************************************************************/
/* graph_probe.hpp                                                        */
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
 * @file graph_probe.hpp
 * @brief Declares GraphProbe, a graph a test owns so it can read what its record calls added.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <SushiRuntime/api/graph/plan_view.hpp>
#include <SushiRuntime/core/node_cost.hpp>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/core/result.hpp>
#include <SushiRuntime/region/buffer_region.hpp>

#include <SushiBLAS/engine/runtime_node_buffer_source.hpp>
#include <SushiBLAS/engine/runtime_scratch_source.hpp>
#include <SushiBLAS/engine/scratch_pool.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/part_kernel_table.hpp>
#include <SushiBLAS/engine_fixture/recording_fixture.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /**
         * @brief Holds what the compiled plan reports for one recorded task.
         * @see modules/engine/graph_probe/README.md
         */
        struct RecordedTask
        {
            /** @brief The label the task reports under. */
            std::string name;

            /** @brief The operation the task names; a default id names none. */
            SushiRuntime::OperationID operation;

            /** @brief How many recorded tasks the task waits for. */
            std::size_t dependency_count = 0;

            /** @brief The regions the task declared as read, in the order given. */
            std::vector<SushiRuntime::BufferRegion> reads;

            /** @brief The regions the task declared as written, in the order given. */
            std::vector<SushiRuntime::BufferRegion> writes;

            /** @brief What the task stated about its work; empty when it stated none. */
            std::optional<SushiRuntime::NodeCost> cost;

            /** @brief The origin the task was recorded under; empty when no scope was open. */
            std::string origin;

            /** @brief Whether the task stated that the runtime may cut it into parts. */
            bool splittable = false;
        };

        /**
         * @brief Owns a scratch pool and a recording fixture over it on the test runtime.
         * @see modules/engine/graph_probe/README.md
         */
        class GraphProbe final
        {
            public:
                /**
                 * @brief Builds an empty graph whose recorder records under mode.
                 * @param part_kernels Takes the part kernels of split tasks and must outlive the
                 *        probe; without one every task states no split.
                 */
                explicit GraphProbe(ExecutionMode mode = ExecutionMode::Auto,
                                    PartKernelTable* part_kernels = nullptr)
                    : source_(TestEnvironment::runtime()), node_buffers_(TestEnvironment::runtime()),
                      scratch_pool_(source_),
                      fixture_(TestEnvironment::runtime(), scratch_pool_, mode, part_kernels,
                               &node_buffers_)
                {

                }

                GraphProbe(const GraphProbe&) = delete;
                GraphProbe& operator=(const GraphProbe&) = delete;
                GraphProbe(GraphProbe&&) = delete;
                GraphProbe& operator=(GraphProbe&&) = delete;
                ~GraphProbe() = default;

                /** @brief Returns the recorder a view or a seam records on this graph through. */
                [[nodiscard]] TaskRecorder& recorder() noexcept { return fixture_.recorder(); }

                /** @brief Returns the pool tasks recorded here lease their scratch from. */
                [[nodiscard]] ScratchPool& scratch_pool() noexcept { return scratch_pool_; }

                /** @brief Returns how many tasks are recorded and have not run. */
                [[nodiscard]] std::size_t recorded_count() const noexcept
                {
                    return fixture_.recorded_count();
                }

                /** @brief Returns how many tasks wait on the graph and drops them. */
                [[nodiscard]] std::size_t take_recorded_count()
                {
                    return fixture_.discard();
                }

                /**
                 * @brief Returns the recorded tasks that have not run, in record order, building
                 *        the plan of the graph when none is current.
                 * @return The tasks, none when nothing is recorded, or the error that kept the
                 *         graph from compiling.
                 * @see modules/engine/graph_probe/README.md
                 */
                [[nodiscard]] SushiRuntime::Result<std::vector<RecordedTask>> recorded_tasks()
                {
                    if (fixture_.is_empty())
                        return std::vector<RecordedTask>{};

                    SushiRuntime::Result<SushiRuntime::PlanView> plan = fixture_.plan();
                    if (!plan)
                        return SushiRuntime::make_error(std::move(plan.error()));

                    std::vector<RecordedTask> tasks;
                    tasks.reserve(plan->nodes.size());
                    for (SushiRuntime::PlanNode& node : plan->nodes)
                    {
                        tasks.push_back(RecordedTask{std::move(node.name), node.operation,
                                                     node.predecessor_count,
                                                     std::move(node.reads),
                                                     std::move(node.writes), node.cost,
                                                     std::string(node.origin),
                                                     node.splittable});
                    }
                    return tasks;
                }

                /**
                 * @brief Returns how many recorded tasks each recorded task waits for, in record
                 *        order.
                 * @return The counts, or the error recorded_tasks() returns.
                 */
                [[nodiscard]] SushiRuntime::Result<std::vector<std::size_t>> dependency_counts()
                {
                    SushiRuntime::Result<std::vector<RecordedTask>> tasks = recorded_tasks();
                    if (!tasks)
                        return SushiRuntime::make_error(std::move(tasks.error()));

                    std::vector<std::size_t> counts;
                    counts.reserve(tasks->size());
                    for (const RecordedTask& task : *tasks)
                        counts.push_back(task.dependency_count);
                    return counts;
                }

                /**
                 * @brief Runs the recorded graph, returns when it has finished and leaves it empty.
                 * @return Nothing, also when no task was recorded, or the error that ended the run.
                 */
                [[nodiscard]] SushiRuntime::Result<void> execute()
                {
                    return fixture_.run();
                }

            private:
                /// @brief The source of the blocks the pool lends, on the test runtime.
                RuntimeScratchSource source_;

                /// @brief The source of the buffers a recorded node owns, on the test runtime.
                RuntimeNodeBufferSource node_buffers_;

                /// @brief The pool the recorder hands to operations that lease scratch.
                ScratchPool scratch_pool_;

                /// @brief The graph the test reads and the recorder over it, bound to
                ///        scratch_pool_.
                RecordingFixture fixture_;
        };
    } // namespace Test
} // namespace SushiBLAS
