/**************************************************************************/
/* recording_fixture.hpp                                                  */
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
 * @file recording_fixture.hpp
 * @brief Declares RecordingFixture, a RecordingGraph a test owns, with its GoogleTest helpers.
 * @author Mustafa Garip
 * @see modules/engine/engine_fixture/README.md
 */

#pragma once

#include <cstddef>

#include <gtest/gtest.h>
#include <SushiRuntime/api/graph/plan_view.hpp>
#include <SushiRuntime/api/runtime/runtime.hpp>
#include <SushiRuntime/core/result.hpp>

#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/part_kernel_table.hpp>
#include <SushiBLAS/engine/node_buffer_source.hpp>
#include <SushiBLAS/engine/scratch_pool.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/recording_graph/recording_graph.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /**
         * @brief Holds a RecordingGraph for a test and adds the GoogleTest assertion on a run.
         * @see modules/engine/engine_fixture/README.md
         */
        class RecordingFixture final
        {
            public:
                /**
                 * @brief Builds an empty graph on a runtime and a recorder over it.
                 * @param runtime Must outlive the fixture.
                 * @param mode The execution mode the recorder records under.
                 * @param part_kernels Takes the part kernels of split tasks and must outlive the
                 *        fixture; without one every task runs whole.
                 * @param node_buffers Allocates the buffers nodes own; it must outlive the fixture.
                 */
                RecordingFixture(SushiRuntime::Runtime& runtime, ScratchPool& scratch_pool,
                                 ExecutionMode mode = ExecutionMode::Auto,
                                 PartKernelTable* part_kernels = nullptr,
                                 NodeBufferSource* node_buffers = nullptr)
                    : graph_(runtime, scratch_pool, mode, part_kernels, node_buffers)
                {

                }

                /**
                 * @brief Builds an empty graph on a runtime and a recorder over it that borrows
                 *        the scratch pool, the node buffer source, the execution mode and the part
                 *        kernel table of an engine
                 *        built on that runtime.
                 * @param runtime Must outlive the fixture.
                 * @param engine Must outlive the fixture.
                 */
                RecordingFixture(SushiRuntime::Runtime& runtime, Engine& engine)
                    : graph_(runtime, engine.scratch_pool(), engine.mode(), engine.part_kernels(),
                             &engine.node_buffers())
                {

                }

                RecordingFixture(const RecordingFixture&) = delete;
                RecordingFixture& operator=(const RecordingFixture&) = delete;
                RecordingFixture(RecordingFixture&&) = delete;
                RecordingFixture& operator=(RecordingFixture&&) = delete;
                ~RecordingFixture() = default;

                /** @brief Returns the recorder a view or a seam records on this graph through. */
                [[nodiscard]] TaskRecorder& recorder() noexcept { return graph_.recorder(); }

                /** @brief Returns how many tasks are recorded and have not run. */
                [[nodiscard]] std::size_t recorded_count() const noexcept
                {
                    return graph_.recorded_count();
                }

                /** @brief Reports whether a run would have nothing to do and nothing to report. */
                [[nodiscard]] bool is_empty() const noexcept { return graph_.is_empty(); }

                /** @brief Returns what the plan orders, as RecordingGraph::plan() does. */
                [[nodiscard]] SushiRuntime::Result<SushiRuntime::PlanView> plan()
                {
                    return graph_.plan();
                }

                /** @brief Runs the recorded graph as RecordingGraph::run() does. */
                [[nodiscard]] SushiRuntime::Result<void> run() { return graph_.run(); }

                /**
                 * @brief Runs the recorded graph as run() does and reports whether it succeeded.
                 * @return Success, or a failure that carries the runtime's message.
                 */
                [[nodiscard]] ::testing::AssertionResult run_succeeds()
                {
                    const SushiRuntime::Result<void> ran = run();
                    if (ran)
                        return ::testing::AssertionSuccess();
                    return ::testing::AssertionFailure()
                           << "the graph did not run: " << ran.error().message;
                }

                /** @brief Drops every recorded task as RecordingGraph::discard() does. */
                std::size_t discard() { return graph_.discard(); }

            private:
                /// @brief The graph and recorder this fixture holds.
                RecordingGraph graph_;
        };
    } // namespace Test
} // namespace SushiBLAS
