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
 * @brief Tests that recorded reductions give the reference bits on a chain and on a replay.
 * @author Mustafa Garip
 */

#include <vector>

#include <gtest/gtest.h>
#include <SushiRuntime/report/run_report.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/reductions/reductions.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

#include "support/layered_graph_run.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Records the sum of one long tensor. */
            std::vector<Tensor> record_sum(Engine& engine, TaskRecorder& recorder)
            {
                Tensor t = quarter_tensor(engine, {50021}, 1);
                Tensor sum = engine.create_tensor({1}, Core::DataType::Float32);
                ReductionOps(recorder).sum(t, sum);
                return {sum};
            }

            /** @brief Records the largest value of one long tensor. */
            std::vector<Tensor> record_max(Engine& engine, TaskRecorder& recorder)
            {
                Tensor t = quarter_tensor(engine, {50021}, 5);
                Tensor largest = engine.create_tensor({1}, Core::DataType::Float32);
                ReductionOps(recorder).max(t, largest);
                return {largest};
            }

            /** @brief Records a sum over the first axis, whose elements lie a row apart. */
            std::vector<Tensor> record_strided_sum(Engine& engine, TaskRecorder& recorder)
            {
                Tensor t = quarter_tensor(engine, {4096, 5}, 2);
                Tensor sums = engine.create_tensor({5}, Core::DataType::Float32);
                ReductionOps(recorder).sum_along(t, 0, sums);
                return {sums};
            }

            /** @brief Records the position of the largest value over the first axis. */
            std::vector<Tensor> record_strided_argmax(Engine& engine, TaskRecorder& recorder)
            {
                Tensor t = quarter_tensor(engine, {4096, 5}, 3);
                Tensor positions = engine.create_tensor({5}, Core::DataType::Int64);
                ReductionOps(recorder).argmax_along(t, 0, positions);
                return {positions};
            }

            /** @brief Records the mask of the three largest values of each row. */
            std::vector<Tensor> record_top_k_mask(Engine& engine, TaskRecorder& recorder)
            {
                Tensor t = quarter_tensor(engine, {64, 29}, 4);
                Tensor mask = engine.create_tensor({64, 29}, Core::DataType::Float32);
                ReductionOps(recorder).top_k_mask_along(t, 3, mask);
                return {mask};
            }

            /// @brief The rows of the table; each writes the same bytes however often it runs.
            constexpr GraphRow K_ROWS[] = {GraphRow{"Sum", &record_sum, true},
                                           GraphRow{"Max", &record_max, true},
                                           GraphRow{"StridedSum", &record_strided_sum, true},
                                           GraphRow{"StridedArgmax", &record_strided_argmax, true},
                                           GraphRow{"TopKMask", &record_top_k_mask}};
        } // namespace

        /** @brief Runs one row on the graph without replay. */
        using Medium_ReductionGraph = LayeredGraphTest;

        /** @brief Runs one row on the graph with replay allowed. */
        using Medium_ReductionGraphReplay = ReplayedGraphTest;

        TEST_P(Medium_ReductionGraph, RunsOnTheChainWithTheReferenceBits)
        {
            expect_reference_bytes_on(SushiRuntime::ExecutionLayer::Chain);
        }

        TEST_P(Medium_ReductionGraphReplay, EachReplayOfOneRecordingGivesTheReferenceBits)
        {
            expect_reference_bytes_on(SushiRuntime::ExecutionLayer::Replay, 3);
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_ReductionGraph, ::testing::ValuesIn(K_ROWS),
                                 graph_row_name);

        INSTANTIATE_TEST_SUITE_P(, Medium_ReductionGraphReplay, ::testing::ValuesIn(K_ROWS),
                                 graph_row_name);
    } // namespace Test
} // namespace SushiBLAS
