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
 * @brief Tests that nonlinear operations on a graph give the reference bits, replayed or not.
 * @author Mustafa Garip
 */

#include <vector>

#include <gtest/gtest.h>
#include <SushiRuntime/report/run_report.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/nonlinear/nonlinear.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

#include "support/layered_graph_run.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Records relu of x and of dy, then the backward of relu that reads both. */
            std::vector<Tensor> record_relu(Engine& engine, TaskRecorder& recorder)
            {
                NonLinearOps ops(recorder);
                Tensor x = quarter_tensor(engine, {1027}, 1);
                Tensor dy = quarter_tensor(engine, {1027}, 2);
                Tensor dx = engine.create_tensor({1027}, Core::DataType::Float32);
                ops.relu(x);
                ops.relu(dy);
                ops.relu_backward(dy, x, dx);
                return {x, dy, dx};
            }

            /** @brief Records leaky_relu of x and of dy, then the backward that reads both. */
            std::vector<Tensor> record_leaky_relu(Engine& engine, TaskRecorder& recorder)
            {
                NonLinearOps ops(recorder);
                Tensor x = quarter_tensor(engine, {1027}, 1);
                Tensor dy = quarter_tensor(engine, {1027}, 2);
                Tensor dx = engine.create_tensor({1027}, Core::DataType::Float32);
                ops.leaky_relu(x, 0.5);
                ops.leaky_relu(dy, 0.5);
                ops.leaky_relu_backward(dy, x, dx, 0.5);
                return {x, dy, dx};
            }

            /// @brief The rows of the table.
            constexpr GraphRow K_ROWS[] = {GraphRow{"Relu", &record_relu},
                                           GraphRow{"LeakyRelu", &record_leaky_relu}};
        } // namespace

        /** @brief Runs one row on the graph without replay. */
        using Medium_NonLinearGraph = LayeredGraphTest;

        /** @brief Runs one row on the graph with replay allowed. */
        using Medium_NonLinearGraphReplay = ReplayedGraphTest;

        TEST_P(Medium_NonLinearGraph, RunsOnTheChainWithTheReferenceBits)
        {
            expect_reference_bytes_on(SushiRuntime::ExecutionLayer::Chain);
        }

        TEST_P(Medium_NonLinearGraphReplay, ReplaysWithTheReferenceBits)
        {
            expect_reference_bytes_on(SushiRuntime::ExecutionLayer::Replay);
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_NonLinearGraph, ::testing::ValuesIn(K_ROWS),
                                 graph_row_name);

        INSTANTIATE_TEST_SUITE_P(, Medium_NonLinearGraphReplay, ::testing::ValuesIn(K_ROWS),
                                 graph_row_name);
    } // namespace Test
} // namespace SushiBLAS
