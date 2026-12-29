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
 * @brief Tests that recorded fills and shuffles give the reference bits on a chain and on a replay.
 * @author Mustafa Garip
 */

#include <vector>
#include <cstdint>

#include <gtest/gtest.h>
#include <SushiRuntime/report/run_report.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/rng_stream.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/random/random.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

#include "support/layered_graph_run.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief The seed every row starts its stream at.
            constexpr std::uint64_t K_SEED = 29;

            /** @brief Records a constant and a fill of drawn whole numbers. */
            std::vector<Tensor> record_fills(Engine& engine, TaskRecorder& recorder)
            {
                RNGStream stream;
                RandomOps ops(recorder, stream);
                ops.set_seed(K_SEED);
                Tensor constant = engine.create_tensor({1027}, Core::DataType::Float32);
                Tensor drawn = engine.create_tensor({1027}, Core::DataType::Float32);
                ops.constant(constant, 1.25);
                ops.discrete_uniform(drawn, -50, 50);
                return {constant, drawn};
            }

            /** @brief Records the shuffle of a tensor. */
            std::vector<Tensor> record_shuffle(Engine& engine, TaskRecorder& recorder)
            {
                RNGStream stream;
                RandomOps ops(recorder, stream);
                ops.set_seed(K_SEED);
                Tensor shuffled = quarter_tensor(engine, {1027}, 1);
                ops.shuffle(shuffled);
                return {shuffled};
            }

            /// @brief The rows of the table.
            constexpr GraphRow K_ROWS[] = {GraphRow{"Fills", &record_fills},
                                           GraphRow{"Shuffle", &record_shuffle}};
        } // namespace

        /** @brief Runs one row on the graph without replay. */
        using Medium_RandomGraph = LayeredGraphTest;

        /** @brief Runs one row on the graph with replay allowed. */
        using Medium_RandomGraphReplay = ReplayedGraphTest;

        TEST_P(Medium_RandomGraph, RunsOnTheChainWithTheReferenceBits)
        {
            expect_reference_bytes_on(SushiRuntime::ExecutionLayer::Chain);
        }

        TEST_P(Medium_RandomGraphReplay, ReplaysWithTheReferenceBits)
        {
            expect_reference_bytes_on(SushiRuntime::ExecutionLayer::Replay);
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_RandomGraph, ::testing::ValuesIn(K_ROWS), graph_row_name);

        INSTANTIATE_TEST_SUITE_P(, Medium_RandomGraphReplay, ::testing::ValuesIn(K_ROWS),
                                 graph_row_name);
    } // namespace Test
} // namespace SushiBLAS
