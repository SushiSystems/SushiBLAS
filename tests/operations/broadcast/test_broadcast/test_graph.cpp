/**************************************************************************/
/* test_graph.cpp                                                         */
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
 * @file test_graph.cpp
 * @brief Tests that broadcasts on a graph give the reference bits with and without replay.
 * @author Mustafa Garip
 */

#include <vector>

#include <gtest/gtest.h>
#include <SushiRuntime/report/run_report.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/broadcast/broadcast.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

#include "support/layered_graph_run.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Records two independent trailing adds, then one over the first result. */
            std::vector<Tensor> record_trailing_adds(Engine& engine, TaskRecorder& recorder)
            {
                BroadcastOps ops(recorder);
                const Tensor a = quarter_tensor(engine, {13, 79}, 1);
                const Tensor v = quarter_tensor(engine, {79}, 2);
                const Tensor w = quarter_tensor(engine, {79}, 3);
                Tensor first = engine.create_tensor({13, 79}, Core::DataType::Float32);
                Tensor second = engine.create_tensor({13, 79}, Core::DataType::Float32);
                Tensor total = engine.create_tensor({13, 79}, Core::DataType::Float32);
                ops.add(a, v, first, BroadcastAxis::Trailing);
                ops.add(a, w, second, BroadcastAxis::Trailing);
                ops.add(first, w, total, BroadcastAxis::Trailing);
                return {first, second, total};
            }

            /** @brief Records broadcasts whose vector has stride zero along the inner index. */
            std::vector<Tensor> record_leading_broadcasts(Engine& engine, TaskRecorder& recorder)
            {
                BroadcastOps ops(recorder);
                const Tensor a = quarter_tensor(engine, {13, 79}, 1);
                const Tensor v = quarter_tensor(engine, {13}, 2);
                const Tensor w = quarter_tensor(engine, {13}, 3);
                Tensor first = engine.create_tensor({13, 79}, Core::DataType::Float32);
                Tensor second = engine.create_tensor({13, 79}, Core::DataType::Float32);
                Tensor total = engine.create_tensor({13, 79}, Core::DataType::Float32);
                ops.add(a, v, first, BroadcastAxis::Leading);
                ops.mul(a, w, second, BroadcastAxis::Leading);
                ops.sub(first, w, total, BroadcastAxis::Leading);
                return {first, second, total};
            }

            /// @brief The rows of the table.
            constexpr GraphRow K_ROWS[] = {GraphRow{"TrailingAdds", &record_trailing_adds},
                                           GraphRow{"LeadingAxis", &record_leading_broadcasts}};
        } // namespace

        /** @brief Runs one row on the graph without replay. */
        using Medium_BroadcastGraph = LayeredGraphTest;

        /** @brief Runs one row on the graph with replay allowed. */
        using Medium_BroadcastGraphReplay = ReplayedGraphTest;

        TEST_P(Medium_BroadcastGraph, RunsOnTheChainWithTheReferenceBits)
        {
            expect_reference_bytes_on(SushiRuntime::ExecutionLayer::Chain);
        }

        TEST_P(Medium_BroadcastGraphReplay, ReplaysWithTheReferenceBits)
        {
            expect_reference_bytes_on(SushiRuntime::ExecutionLayer::Replay);
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_BroadcastGraph, ::testing::ValuesIn(K_ROWS),
                                 graph_row_name);

        INSTANTIATE_TEST_SUITE_P(, Medium_BroadcastGraphReplay, ::testing::ValuesIn(K_ROWS),
                                 graph_row_name);
    } // namespace Test
} // namespace SushiBLAS
