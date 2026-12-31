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
 * @brief Tests the placed scopes of TaskRecorder, its kernels without a kernel sink and its identity.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <optional>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/core/product_precision.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/host_graph_sink.hpp>
#include <SushiBLAS/engine/host_task_sink.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/engine/kernel_run.hpp>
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

        /** @brief Stands for a one-kernel body: both of its forms run nothing. */
        struct IdleKernel
        {
            /** @brief Returns an empty event, the form a TaskSink runs. */
            sycl::event operator()(const KernelPairDispatcher&, const std::vector<sycl::event>&) const
            {
                return sycl::event();
            }

            /** @brief Launches nothing, the form a KernelSink runs. */
            void launch(KernelRun&) const
            {

            }
        };

        TEST(Small_TaskRecorderKernel, ARecorderWithNoKernelSinkRecordsAKernelAsAPair)
        {
            HostGraphSink sink;
            TaskRecorder recorder(sink, nullptr, nullptr, ExecutionMode::ForceSYCL);
            TaskDescription description;
            description.name = "kernel.probe";

            (void)recorder.record_kernel(description, OperandSet(), "Probe", IdleKernel());

            ASSERT_EQ(sink.pairs().records().size(), std::size_t{1});
            EXPECT_EQ(sink.pairs().records().front().name, "kernel.probe");
        }

        TEST(Small_TaskRecorderCommandGraph, ARecorderExpectsACommandGraphOnlyWhenItIsTold)
        {
            HostTaskSink sink;
            TaskRecorder recorder(sink);
            const bool expected_at_first = recorder.expects_command_graph();

            recorder.set_expects_command_graph(true);

            EXPECT_FALSE(expected_at_first);
            EXPECT_TRUE(recorder.expects_command_graph());
        }

        TEST(Small_TaskRecorderPrecision, FactorsKeepEveryBitUntilACallerAsksForLess)
        {
            HostTaskSink sink;
            TaskRecorder recorder(sink);
            const Core::ProductPrecision at_first = recorder.product_precision();

            recorder.set_product_precision(Core::ProductPrecision::TensorFloat32);

            EXPECT_EQ(at_first, Core::ProductPrecision::Float32);
            EXPECT_EQ(recorder.product_precision(), Core::ProductPrecision::TensorFloat32);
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
