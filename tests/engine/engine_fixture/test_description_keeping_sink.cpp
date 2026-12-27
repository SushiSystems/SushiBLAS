/**************************************************************************/
/* test_description_keeping_sink.cpp                                      */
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
 * @file test_description_keeping_sink.cpp
 * @brief Tests that DescriptionKeepingSink keeps each recorded task and states splits as built.
 * @author Mustafa Garip
 */


#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>
#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/cost/cost_shape.hpp>

#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/node_stamp.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/engine_fixture/description_keeping_sink.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_DescriptionKeepingSink, StatesSplitsAsBuilt)
        {
            EXPECT_TRUE(DescriptionKeepingSink(true).states_splits());
            EXPECT_FALSE(DescriptionKeepingSink(false).states_splits());
        }

        TEST(Small_DescriptionKeepingSink, KeepsEachTaskInRecordingOrder)
        {
            DescriptionKeepingSink sink(false);
            const NodeStamp stamp{};
            TaskDescription first;
            first.name = "kept.first";
            TaskDescription second;
            second.name = "kept.second";

            sink.add_pair(first, OperandSet{}, ExecutionMode::Auto, stamp, {});
            sink.add_pair(second, OperandSet{}, ExecutionMode::Auto, stamp, {});

            ASSERT_EQ(sink.descriptions.size(), std::size_t{2});
            EXPECT_STREQ(sink.descriptions[0].name, "kept.first");
            EXPECT_STREQ(sink.descriptions[1].name, "kept.second");
            EXPECT_EQ(sink.bound_counts[0], std::size_t{0});
            EXPECT_EQ(sink.written_bytes[1], std::uint64_t{0});
        }

        TEST(Small_DescriptionKeepingSink, KeepsTheCostEachTaskStates)
        {
            DescriptionKeepingSink sink(false);
            TaskDescription add;

            add.operation =
                SushiRuntime::OperationID(SushiRuntime::OperationID::hash("math.ew.add", 11));
            add.shape = ElementwiseShape{4, Core::DataType::Float32};

            sink.add_pair(add, OperandSet{}, ExecutionMode::Auto, NodeStamp{}, {});

            ASSERT_EQ(sink.costs.size(), std::size_t{1});
            EXPECT_EQ(sink.costs[0].flops, std::uint64_t{4});
        }
    } // namespace Test
} // namespace SushiBLAS
