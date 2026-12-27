/**************************************************************************/
/* test_run_work_recorder.cpp                                             */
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
 * @file test_run_work_recorder.cpp
 * @brief Tests what RunWorkRecorder sums over runs written by hand.
 * @author Mustafa Garip
 * @see tests/operations/benchmark_harness/README.md
 */

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <SushiRuntime/core/node_cost.hpp>
#include <SushiRuntime/report/node_event_record.hpp>
#include <SushiRuntime/report/node_table.hpp>
#include <SushiRuntime/report/run_observer.hpp>

#include <SushiBLAS/benchmark_harness/result_row.hpp>
#include <SushiBLAS/benchmark_harness/run_work_recorder.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns a node that states @p operations, 8 bytes read and 4 written. */
            SushiRuntime::NodeTableRow costed_node(std::uint32_t index, const char* name,
                                                   std::uint64_t operations)
            {
                SushiRuntime::NodeTableRow node;
                node.index = index;
                node.name = name;
                node.cost.emplace();
                node.cost->operations = operations;
                node.cost->read_bytes = 8;
                node.cost->written_bytes = 4;
                return node;
            }

            /** @brief Returns a node that states no cost. */
            SushiRuntime::NodeTableRow silent_node(std::uint32_t index, const char* name)
            {
                SushiRuntime::NodeTableRow node;
                node.index = index;
                node.name = name;
                return node;
            }

            /** @brief Returns a run of @p nodes, with a dispatch of each index on @p device. */
            SushiRuntime::RunObservation run_of(std::vector<SushiRuntime::NodeTableRow> nodes,
                                                const std::vector<std::uint32_t>& dispatched,
                                                std::uint32_t device = 0)
            {
                SushiRuntime::RunObservation run;
                run.table = std::make_shared<const SushiRuntime::NodeTable>(std::move(nodes));
                for (const std::uint32_t index : dispatched)
                {
                    SushiRuntime::NodeEventRecord record;
                    record.node_index = index;
                    record.device_index = device;
                    run.events.push_back(record);
                }
                return run;
            }
        } // namespace

        TEST(Small_RunWorkRecorder, ANodesCostCountsOnceForEachDispatch)
        {
            Bench::RunWorkRecorder recorder;
            recorder.on_run(run_of({costed_node(0, "gemm", 100)}, {0, 0, 0}));

            EXPECT_DOUBLE_EQ(recorder.take(1.0).cost.value().operations, 300.0);
        }

        TEST(Small_RunWorkRecorder, TheWorkIsThatOfOneIteration)
        {
            Bench::RunWorkRecorder recorder;
            for (int run = 0; run < 4; ++run)
                recorder.on_run(run_of({costed_node(0, "gemm", 100)}, {0}));

            const Bench::RowWork work = recorder.take(4.0);

            EXPECT_DOUBLE_EQ(work.dispatches, 1.0);
            EXPECT_DOUBLE_EQ(work.cost.value().read_bytes, 8.0);
            EXPECT_DOUBLE_EQ(work.cost.value().written_bytes, 4.0);
        }

        TEST(Small_RunWorkRecorder, OneDispatchWithNoStatedCostLeavesTheRowWithout)
        {
            Bench::RunWorkRecorder recorder;
            recorder.on_run(run_of({costed_node(0, "gemm", 100), silent_node(1, "trsm")}, {0, 1}));

            EXPECT_EQ(recorder.take(1.0).cost, std::nullopt);
        }

        TEST(Small_RunWorkRecorder, AHostRecordIsNoDispatch)
        {
            Bench::RunWorkRecorder recorder;
            recorder.on_run(run_of({silent_node(0, "host")}, {0}, SushiRuntime::K_HOST_DEVICE_INDEX));

            EXPECT_DOUBLE_EQ(recorder.take(1.0).dispatches, 0.0);
        }

        TEST(Small_RunWorkRecorder, ANodeIsNamedOnceHoweverOftenItRan)
        {
            Bench::RunWorkRecorder recorder;
            recorder.on_run(run_of({costed_node(0, "gemm", 1), costed_node(1, "scal", 1)}, {0, 1, 0}));

            EXPECT_EQ(recorder.take(1.0).kernels, (std::vector<std::string>{"gemm", "scal"}));
        }

        TEST(Small_RunWorkRecorder, TakingTheWorkStartsAgainFromNothing)
        {
            Bench::RunWorkRecorder recorder;
            recorder.on_run(run_of({silent_node(0, "trsm")}, {0}));
            static_cast<void>(recorder.take(1.0));
            recorder.on_run(run_of({costed_node(0, "gemm", 100)}, {0}));

            EXPECT_DOUBLE_EQ(recorder.take(1.0).cost.value().operations, 100.0);
        }
    } // namespace Test
} // namespace SushiBLAS
