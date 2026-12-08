/**************************************************************************/
/* test_leaf_fold_bindings.cpp                                            */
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
 * @file test_leaf_fold_bindings.cpp
 * @brief Tests that a shared fold's input reads at increment 1 unless told, its bindings hold one input per N, an index-typed band reads in its own element size and a whole input maps and costs every byte.
 * @author Mustafa Garip
 */


#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>
#include <SushiRuntime/machine/byte_runs.hpp>
#include <SushiRuntime/machine/split_part.hpp>

#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/operands/leaf_fold_bindings.hpp>
#include <SushiBLAS/reduction/leaf_fold.hpp>
#include <SushiBLAS/reduction/leaf_fold_split.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_LeafFoldBindings, AnInputReadsAtIncrementOneUnlessTold)
        {
            const Dispatch::LeafFoldInput input{OperandBinding{2, 16}};

            EXPECT_EQ(input.increment, std::int64_t{1});
            EXPECT_EQ(input.at.slot, std::size_t{2});
        }

        TEST(Small_LeafFoldBindings, TheBindingsHoldOneInputPerN)
        {
            const Dispatch::LeafFoldBindings<2> where{};

            EXPECT_EQ(where.in.size(), std::size_t{2});
            EXPECT_EQ(where.slots.slot, OperandBinding::K_ABSENT);
        }

        TEST(Small_LeafFoldBindings, AnIndexTypedBandReadsItsLeavesInItsOwnElementSize)
        {
            const Dispatch::BandFoldInput<std::int32_t> indices{Dispatch::LeafFoldInput{OperandBinding{1, 8}, 1}};
            const Reduce::LeafInput input = indices.split_input(1);
            const SushiRuntime::ByteRuns second =
                input.read_of(3 * Reduce::K_FOLD_LEAF).map.region_of(SushiRuntime::SplitPart{0, 1, 2, 1, 3});

            EXPECT_EQ(input.element_bytes, sizeof(std::int32_t));
            EXPECT_EQ(second.start, 8 + Reduce::K_FOLD_LEAF * sizeof(std::int32_t));
            EXPECT_EQ(second.bytes(), Reduce::K_FOLD_LEAF * sizeof(std::int32_t));
            EXPECT_EQ(input.leaf_bytes(), Reduce::K_FOLD_LEAF * sizeof(std::int32_t));
        }

        TEST(Small_LeafFoldBindings, AWholeInputMapsEveryByteToItsLastElementAndCostsThemPerPart)
        {
            const Dispatch::WholeFoldInput<double> y{Dispatch::LeafFoldInput{OperandBinding{2, 16}, 3}, 10};
            const Reduce::LeafWholeInput input = y.split_input(1);

            EXPECT_TRUE(y.splits());
            EXPECT_EQ(input.operand, std::uint32_t{2});
            EXPECT_EQ(input.bytes, std::uint64_t{16 + (9 * 3 + 1) * sizeof(double)});
            EXPECT_EQ(input.read_of(5000).map.region_of(SushiRuntime::SplitPart{0, 3, 4, 3, 5}),
                      (SushiRuntime::ByteRuns{0, input.bytes, input.bytes, 1}));
            EXPECT_EQ(input.part_bytes(), input.bytes);
            EXPECT_EQ(input.leaf_bytes(), std::uint64_t{0});
        }

        TEST(Small_LeafFoldBindings, AWholeInputWithoutElementsOrAPositiveIncrementDoesNotSplit)
        {
            EXPECT_FALSE((Dispatch::WholeFoldInput<float>{Dispatch::LeafFoldInput{OperandBinding{0, 0}, 1}, 0}.splits()));
            EXPECT_FALSE((Dispatch::WholeFoldInput<float>{Dispatch::LeafFoldInput{OperandBinding{0, 0}, -1}, 4}.splits()));
        }
    } // namespace Test
} // namespace SushiBLAS
