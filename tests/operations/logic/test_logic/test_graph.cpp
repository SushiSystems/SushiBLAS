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
 * @brief Tests that logic operations on a graph give the reference bits with and without replay.
 * @author Mustafa Garip
 */

#include <vector>

#include <gtest/gtest.h>
#include <SushiRuntime/report/run_report.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/logic/logic.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

#include "support/layered_graph_run.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Records greater and less of one pair, then the or of the two masks. */
            std::vector<Tensor> record_comparisons(Engine& engine, TaskRecorder& recorder)
            {
                LogicOps ops(recorder);
                const Tensor a = quarter_tensor(engine, {1027}, 1);
                const Tensor b = quarter_tensor(engine, {1027}, 2);
                Tensor above = engine.create_tensor({1027}, Core::DataType::Float32);
                Tensor below = engine.create_tensor({1027}, Core::DataType::Float32);
                Tensor unequal = engine.create_tensor({1027}, Core::DataType::Float32);
                ops.greater(a, b, above);
                ops.less(a, b, below);
                ops.logical_or(above, below, unequal);
                return {above, below, unequal};
            }

            /** @brief Records a mask and an independent selection, then where under the mask. */
            std::vector<Tensor> record_selections(Engine& engine, TaskRecorder& recorder)
            {
                LogicOps ops(recorder);
                const Tensor a = quarter_tensor(engine, {1027}, 1);
                const Tensor b = quarter_tensor(engine, {1027}, 2);
                const Tensor condition = quarter_tensor(engine, {1027}, 3);
                Tensor mask = engine.create_tensor({1027}, Core::DataType::Float32);
                Tensor picked = engine.create_tensor({1027}, Core::DataType::Float32);
                Tensor larger = engine.create_tensor({1027}, Core::DataType::Float32);
                ops.greater(a, b, mask);
                ops.where(condition, a, b, picked);
                ops.where(mask, a, b, larger);
                return {mask, picked, larger};
            }

            /// @brief The rows of the table.
            constexpr GraphRow K_ROWS[] = {GraphRow{"Comparisons", &record_comparisons},
                                           GraphRow{"Selections", &record_selections}};
        } // namespace

        /** @brief Runs one row on the graph without replay. */
        using Medium_LogicGraph = LayeredGraphTest;

        /** @brief Runs one row on the graph with replay allowed. */
        using Medium_LogicGraphReplay = ReplayedGraphTest;

        TEST_P(Medium_LogicGraph, RunsOnTheChainWithTheReferenceBits)
        {
            expect_reference_bytes_on(SushiRuntime::ExecutionLayer::Chain);
        }

        TEST_P(Medium_LogicGraphReplay, ReplaysWithTheReferenceBits)
        {
            expect_reference_bytes_on(SushiRuntime::ExecutionLayer::Replay);
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_LogicGraph, ::testing::ValuesIn(K_ROWS), graph_row_name);

        INSTANTIATE_TEST_SUITE_P(, Medium_LogicGraphReplay, ::testing::ValuesIn(K_ROWS),
                                 graph_row_name);
    } // namespace Test
} // namespace SushiBLAS
