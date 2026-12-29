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
 * @brief Tests that recorded row gathers and scatters give the reference bits on a chain and on a
 *        replay.
 * @author Mustafa Garip
 */

#include <vector>
#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>
#include <SushiRuntime/report/run_report.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/gather/gather.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

#include "support/layered_graph_run.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief The rows of the table the indices name.
            constexpr std::int64_t K_TABLE_ROWS = 32;

            /// @brief The indices of one tensor.
            constexpr std::int64_t K_INDICES = 200;

            /** @brief Returns K_INDICES indices that name every row of the table more than once. */
            Tensor repeating_index(Engine& engine)
            {
                Tensor index = engine.create_tensor({K_INDICES}, Core::DataType::Int64);
                std::vector<std::int64_t> rows(static_cast<std::size_t>(K_INDICES));
                for (std::size_t i = 0; i < rows.size(); ++i)
                    rows[i] = static_cast<std::int64_t>((i * 11) % K_TABLE_ROWS);
                copy_host_to_tensor(index, rows.data(), rows.size() * sizeof(std::int64_t));
                return index;
            }

            /** @brief Records the rows a table is read at. */
            std::vector<Tensor> record_take_rows(Engine& engine, TaskRecorder& recorder)
            {
                Tensor table = quarter_tensor(engine, {K_TABLE_ROWS, 7}, 1);
                Tensor rows = engine.create_tensor({K_INDICES, 7}, Core::DataType::Float32);
                RowIndexOps(recorder).take_rows(table, repeating_index(engine), rows);
                return {rows};
            }

            /** @brief Records rows added into a cleared table, several of them to one row. */
            std::vector<Tensor> record_add_rows(Engine& engine, TaskRecorder& recorder)
            {
                Tensor rows = quarter_tensor(engine, {K_INDICES, 7}, 2);
                Tensor table = engine.create_tensor({K_TABLE_ROWS, 7}, Core::DataType::Float32);
                RowIndexOps(recorder).add_rows(rows, repeating_index(engine), table);
                return {table};
            }

            /// @brief The rows of the table; each writes the same bytes however often it runs.
            constexpr GraphRow K_ROWS[] = {GraphRow{"TakeRows", &record_take_rows},
                                           GraphRow{"AddRows", &record_add_rows, true}};
        } // namespace

        /** @brief Runs one row on the graph without replay. */
        using Medium_GatherGraph = LayeredGraphTest;

        /** @brief Runs one row on the graph with replay allowed. */
        using Medium_GatherGraphReplay = ReplayedGraphTest;

        TEST_P(Medium_GatherGraph, RunsOnTheChainWithTheReferenceBits)
        {
            expect_reference_bytes_on(SushiRuntime::ExecutionLayer::Chain);
        }

        TEST_P(Medium_GatherGraphReplay, EachReplayOfOneRecordingGivesTheReferenceBits)
        {
            expect_reference_bytes_on(SushiRuntime::ExecutionLayer::Replay, 3);
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_GatherGraph, ::testing::ValuesIn(K_ROWS), graph_row_name);

        INSTANTIATE_TEST_SUITE_P(, Medium_GatherGraphReplay, ::testing::ValuesIn(K_ROWS),
                                 graph_row_name);
    } // namespace Test
} // namespace SushiBLAS
