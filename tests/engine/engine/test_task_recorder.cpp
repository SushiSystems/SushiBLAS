/**************************************************************************/
/* test_task_recorder.cpp                                                 */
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
 * @file test_task_recorder.cpp
 * @brief Tests that a placed scope of TaskRecorder stamps the tasks it records, nests and restores,
 *        and that every recorder draws its identity from one counter.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <optional>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/engine/host_task_sink.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/placement_label.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Records empty tasks through a recorder over a HostTaskSink. */
        class Small_TaskRecorderPlaced : public ::testing::Test
        {
            protected:
                /** @brief Records one task that runs nothing. */
                void record_one()
                {
                    TaskDescription description;
                    description.name = "placed.probe";
                    (void)recorder.record_pair(
                        description, OperandSet(), "Probe",
                        [](const KernelPairDispatcher&, const std::vector<sycl::event>&)
                        { return sycl::event(); });
                }

                /** @brief Returns the placement of the task recorded at @p index. */
                [[nodiscard]] std::optional<NodePlacement> placement_of(std::size_t index) const
                {
                    return sink.records().at(index).placement;
                }

                /// @brief The sink the tasks are kept in; declared first, used by recorder.
                HostTaskSink sink;

                /// @brief The recorder under test.
                TaskRecorder recorder{sink};
        };

        TEST_F(Small_TaskRecorderPlaced, ATaskRecordedOutsideAScopeCarriesNoPlacement)
        {
            record_one();

            EXPECT_FALSE(placement_of(0).has_value());
        }

        TEST_F(Small_TaskRecorderPlaced, APlacedScopeStampsItsClassAndKey)
        {
            {
                const TaskRecorder::PlacedScope scope =
                    recorder.placed(PlacementLabel("attention"), 7);
                record_one();
            }

            ASSERT_TRUE(placement_of(0).has_value());
            EXPECT_EQ(placement_of(0)->label, PlacementLabel("attention"));
            EXPECT_EQ(placement_of(0)->key, std::uint64_t{7});
        }

        TEST_F(Small_TaskRecorderPlaced, TheInnerScopeWins)
        {
            const TaskRecorder::PlacedScope outer = recorder.placed(PlacementLabel("outer"), 1);
            const TaskRecorder::PlacedScope inner = recorder.placed(PlacementLabel("inner"), 2);
            record_one();

            EXPECT_EQ(placement_of(0)->label, PlacementLabel("inner"));
            EXPECT_EQ(placement_of(0)->key, std::uint64_t{2});
        }

        TEST_F(Small_TaskRecorderPlaced, ClosingTheInnerScopeRestoresTheOuter)
        {
            const TaskRecorder::PlacedScope outer = recorder.placed(PlacementLabel("outer"), 1);
            {
                const TaskRecorder::PlacedScope inner =
                    recorder.placed(PlacementLabel("inner"), 2);
            }
            record_one();

            EXPECT_EQ(placement_of(0)->label, PlacementLabel("outer"));
            EXPECT_EQ(placement_of(0)->key, std::uint64_t{1});
        }

        TEST_F(Small_TaskRecorderPlaced, ClosingTheLastScopeClearsThePlacement)
        {
            {
                const TaskRecorder::PlacedScope scope = recorder.placed(PlacementLabel("once"), 3);
            }
            record_one();

            EXPECT_FALSE(placement_of(0).has_value());
        }

        TEST(Small_RecorderIdentity, ADirectCallAndARecorderShareOneCounter)
        {
            const std::uint64_t before = Internal::Detail::next_recorder_identity();
            {
                HostTaskSink sink;
                const TaskRecorder recorder(sink);
                (void)recorder;
            }
            const std::uint64_t after = Internal::Detail::next_recorder_identity();

            EXPECT_NE(before, std::uint64_t{0});
            EXPECT_EQ(after, before + 2);
        }
    } // namespace Test
} // namespace SushiBLAS
