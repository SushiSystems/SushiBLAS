/**************************************************************************/
/* test_all_any_shared_fold.cpp                                           */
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
 * @file test_all_any_shared_fold.cpp
 * @brief Tests that all and any recorded through a sink that states splits carries the shared fold, its kernels and its slots.
 * @author Mustafa Garip
 */


#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <SushiRuntime/machine/split_join.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/host_node_buffer_source.hpp>
#include <SushiBLAS/engine/host_scratch_source.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/scratch_pool.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/engine_fixture/description_keeping_sink.hpp>
#include <SushiBLAS/reduction/leaf_fold.hpp>
#include <SushiBLAS/tensor/tensor_factory.hpp>

#include <SushiBLAS/logic/logic.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief The element count of the recorded truth reductions: three leaves, the last short.
            constexpr std::int64_t K_SHARED_COUNT = 2 * static_cast<std::int64_t>(Reduce::K_FOLD_LEAF) + 5;

            /** @brief Records all and then any of K_SHARED_COUNT FLOAT32 elements through sink under mode. */
            void record_all_and_any(DescriptionKeepingSink& sink, ExecutionMode mode)
            {
                HostScratchSource source;
                ScratchPool pool(source);
                HostNodeBufferSource node_buffers;
                TaskRecorder recorder(sink, &pool, nullptr, mode, nullptr, &node_buffers);
                const TensorFactory factory{TensorFactory::Host{}};
                const std::int64_t dims[] = {K_SHARED_COUNT};
                const std::int64_t one[] = {1};
                const Tensor t = factory.create(dims, Core::DataType::Float32);
                Tensor every = factory.create(one, Core::DataType::Float32);
                Tensor some = factory.create(one, Core::DataType::Float32);

                LogicOps logic(recorder);
                (void)logic.all(t, every);
                (void)logic.any(t, some);
            }
        } // namespace

        TEST(Small_AllAnySharedFold, AllAndAnyRecordedWithATableCarryAFoldSplitTheirKernelsAndTheirSlots)
        {
            DescriptionKeepingSink sink(true);

            record_all_and_any(sink, ExecutionMode::Auto);

            ASSERT_EQ(sink.descriptions.size(), std::size_t{2});
            for (std::size_t task = 0; task < sink.descriptions.size(); ++task)
            {
                const TaskDescription& description = sink.descriptions[task];
                ASSERT_NE(description.split, nullptr);
                EXPECT_EQ(description.split->join.kind, SushiRuntime::JoinKind::Fold);
                EXPECT_TRUE(description.split->join.fold.is_named());
                EXPECT_EQ(description.split->extent, std::uint64_t{3});
                EXPECT_NE(description.part_kernel, nullptr);
                EXPECT_NE(description.fold_kernel, nullptr);
                ASSERT_EQ(sink.bound_counts[task], std::size_t{3});
                ASSERT_EQ(description.split->writes.size(), std::size_t{1});
                EXPECT_EQ(description.split->writes[0].operand, std::uint32_t{2});
            }
        }

        TEST(Small_AllAnySharedFold, ASinkWithoutATableGetsNoSplitAndNoSlots)
        {
            DescriptionKeepingSink sink(false);

            record_all_and_any(sink, ExecutionMode::Auto);

            ASSERT_EQ(sink.descriptions.size(), std::size_t{2});
            for (std::size_t task = 0; task < sink.descriptions.size(); ++task)
            {
                EXPECT_EQ(sink.descriptions[task].split, nullptr);
                EXPECT_EQ(sink.bound_counts[task], std::size_t{2});
            }
        }

        TEST(Small_AllAnySharedFold, AForceReferenceTaskStatesNoSplit)
        {
            DescriptionKeepingSink sink(true);

            record_all_and_any(sink, ExecutionMode::ForceReference);

            ASSERT_EQ(sink.descriptions.size(), std::size_t{2});
            for (const TaskDescription& description : sink.descriptions)
                EXPECT_EQ(description.split, nullptr);
        }
    } // namespace Test
} // namespace SushiBLAS
