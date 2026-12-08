/**************************************************************************/
/* test_shared_fold.cpp                                                   */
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
 * @file test_shared_fold.cpp
 * @brief Tests that state_shared_fold binds the leaf slots and states the split only for a recorder that states splits, outside ForceReference.
 * @author Mustafa Garip
 */


#include <array>
#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/machine/split_join.hpp>

#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/host_node_buffer_source.hpp>
#include <SushiBLAS/engine/host_scratch_source.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/scratch_pool.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/engine_fixture/description_keeping_sink.hpp>
#include <SushiBLAS/operands/leaf_fold_part.hpp>
#include <SushiBLAS/operands/shared_fold.hpp>
#include <SushiBLAS/reduction/leaf_fold.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief The term count: three leaves, the last short.
            constexpr std::int64_t K_SHARED_COUNT = 2 * static_cast<std::int64_t>(Reduce::K_FOLD_LEAF) + 5;

            /** @brief Reads term i as element i of the one input. */
            struct FirstTerm
            {
                /** @brief Returns the reader of in. */
                template<typename W, typename T>
                [[nodiscard]] auto reader(const Reduce::LeafReads<T, 1>& in) const
                {
                    const Reduce::StridedRead<T> read = in.at[0];
                    return [=](std::size_t i) { return static_cast<W>(read(i)); };
                }
            };

            /** @brief Returns the folded value unchanged. */
            struct SameValue
            {
                /** @brief Returns value. */
                float operator()(float value, std::size_t) const noexcept { return value; }
            };

            /** @brief Holds what state_shared_fold left behind. */
            struct Stated
            {
                bool stated;              /**< What state_shared_fold returned. */
                TaskDescription description; /**< The description it was given. */
                std::size_t bound;        /**< The operands bound afterwards. */
            };

            /** @brief Calls state_shared_fold over two bound operands through a recorder on sink under mode. */
            Stated state_fold(DescriptionKeepingSink& sink, ExecutionMode mode)
            {
                HostScratchSource source;
                ScratchPool pool(source);
                HostNodeBufferSource node_buffers;
                TaskRecorder recorder(sink, &pool, nullptr, mode, nullptr, &node_buffers);
                TaskDescription description;
                description.operation = SushiRuntime::OperationID(77u);
                OperandSet operands;
                const OperandBinding in{0, 0};
                const OperandBinding out{1, 0};
                const Dispatch::LeafFoldDispatch<Reduce::CompensatedSum, FirstTerm, SameValue> dispatch{};

                const bool stated = Dispatch::state_shared_fold<float, float, float>(
                    recorder, description, operands, dispatch, K_SHARED_COUNT,
                    std::array<Dispatch::LeafFoldInput, 1>{{Dispatch::LeafFoldInput{in, 1}}}, out);
                return Stated{stated, description, operands.bound_handles().size()};
            }
        } // namespace

        TEST(Small_SharedFold, ARecorderThatStatesSplitsGetsAFoldSplitItsKernelsAndItsSlots)
        {
            DescriptionKeepingSink sink(true);

            const Stated result = state_fold(sink, ExecutionMode::Auto);

            ASSERT_TRUE(result.stated);
            ASSERT_NE(result.description.split, nullptr);
            EXPECT_EQ(result.description.split->join.kind, SushiRuntime::JoinKind::Fold);
            EXPECT_EQ(result.description.split->extent, std::uint64_t{3});
            EXPECT_NE(result.description.part_kernel, nullptr);
            EXPECT_NE(result.description.fold_kernel, nullptr);
            EXPECT_EQ(result.bound, std::size_t{1});
        }

        TEST(Small_SharedFold, ARecorderWithoutATableGetsNoSplitAndNoSlots)
        {
            DescriptionKeepingSink sink(false);

            const Stated result = state_fold(sink, ExecutionMode::Auto);

            EXPECT_FALSE(result.stated);
            EXPECT_EQ(result.description.split, nullptr);
            EXPECT_EQ(result.bound, std::size_t{0});
        }

        TEST(Small_SharedFold, AForceReferenceTaskStatesNoSplit)
        {
            DescriptionKeepingSink sink(true);

            const Stated result = state_fold(sink, ExecutionMode::ForceReference);

            EXPECT_FALSE(result.stated);
            EXPECT_EQ(result.description.split, nullptr);
        }
    } // namespace Test
} // namespace SushiBLAS
