/**************************************************************************/
/* test_leaf_fold_split.cpp                                               */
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
 * @file test_leaf_fold_split.cpp
 * @brief Tests the split of a shared fold: its leaves, the band each part reads cut at the end, a whole input and its fixed cost, and the slots it writes.
 * @author Mustafa Garip
 */


#include <array>
#include <cstddef>
#include <cstdint>
#include <tuple>

#include <gtest/gtest.h>
#include <SushiRuntime/machine/byte_runs.hpp>
#include <SushiRuntime/machine/split_part.hpp>

#include <SushiBLAS/reduction/leaf_fold_split.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief Terms of the split under test: two whole leaves and three elements.
        constexpr std::uint64_t K_SPLIT_TERMS = 2 * Reduce::K_FOLD_LEAF + 3;

        TEST(Small_LeafFoldSplit, TheAxisCountsLeavesAndTheJoinFolds)
        {
            const SushiRuntime::NodeSplit split =
                Reduce::leaf_fold_split_of(K_SPLIT_TERMS, std::array<Reduce::LeafInput, 1>{{Reduce::LeafInput{0, 16, 4, 1}}}, 2, 8);

            EXPECT_EQ(split.extent, std::uint64_t{3});
            EXPECT_EQ(split.grain, std::uint64_t{1});
            EXPECT_EQ(split.join.kind, SushiRuntime::JoinKind::Fold);
            ASSERT_EQ(split.writes.size(), std::size_t{1});
            EXPECT_EQ(split.writes[0].operand, std::uint32_t{2});
        }

        TEST(Small_LeafFoldSplit, APartWritesTheSlotsOfItsLeaves)
        {
            const SushiRuntime::NodeSplit split =
                Reduce::leaf_fold_split_of(K_SPLIT_TERMS, std::array<Reduce::LeafInput, 1>{{Reduce::LeafInput{0, 16, 4, 1}}}, 2, 8);

            EXPECT_EQ(split.writes[0].map.region_of(SushiRuntime::SplitPart{0, 1, 3, 1, 2}),
                      (SushiRuntime::ByteRuns{8, 16, 16, 1}));
        }

        TEST(Small_LeafFoldSplit, TheLastPartReadsNoBytePastTheInput)
        {
            const SushiRuntime::NodeSplit split =
                Reduce::leaf_fold_split_of(K_SPLIT_TERMS, std::array<Reduce::LeafInput, 1>{{Reduce::LeafInput{0, 16, 4, 1}}}, 2, 8);
            const SushiRuntime::ByteRuns last = split.reads[0].map.region_of(SushiRuntime::SplitPart{0, 2, 3, 1, 2});

            EXPECT_EQ(last.start, 16 + 2 * Reduce::K_FOLD_LEAF * 4);
            EXPECT_EQ(last.bytes(), std::uint64_t{3 * 4});
        }

        TEST(Small_LeafFoldSplit, AStridedInputReadsTheBandOfItsLeavesGapsIncluded)
        {
            const SushiRuntime::NodeSplit split =
                Reduce::leaf_fold_split_of(K_SPLIT_TERMS, std::array<Reduce::LeafInput, 1>{{Reduce::LeafInput{0, 0, 4, 3}}}, 1, 8);
            const SushiRuntime::ByteRuns first = split.reads[0].map.region_of(SushiRuntime::SplitPart{0, 0, 1, 0, 3});
            const SushiRuntime::ByteRuns last = split.reads[0].map.region_of(SushiRuntime::SplitPart{0, 2, 3, 2, 3});

            EXPECT_EQ(first.bytes(), std::uint64_t{Reduce::K_FOLD_LEAF * 3 * 4});
            EXPECT_EQ(last.start + last.bytes(), ((K_SPLIT_TERMS - 1) * 3 + 1) * 4);
        }
        TEST(Small_LeafFoldSplit, EachInputReadsTheBandOfItsOwnLeaves)
        {
            const std::array<Reduce::LeafInput, 2> inputs{{Reduce::LeafInput{0, 0, 4, 1}, Reduce::LeafInput{1, 8, 4, 2}}};
            const SushiRuntime::NodeSplit split = Reduce::leaf_fold_split_of(K_SPLIT_TERMS, inputs, 3, 8);

            ASSERT_EQ(split.reads.size(), std::size_t{2});
            EXPECT_EQ(split.reads[0].operand, std::uint32_t{0});
            EXPECT_EQ(split.reads[1].operand, std::uint32_t{1});
            const SushiRuntime::ByteRuns second = split.reads[1].map.region_of(SushiRuntime::SplitPart{0, 1, 2, 1, 3});
            EXPECT_EQ(second.start, 8 + Reduce::K_FOLD_LEAF * 2 * 4);
            EXPECT_EQ(split.cost.bytes.linear, Reduce::K_FOLD_LEAF * 4 * 2 + 8);
        }

        TEST(Small_LeafFoldSplit, TwoTermsPerElementHalveTheElementsOfALeaf)
        {
            constexpr std::uint64_t K_TERMS = 2 * Reduce::K_FOLD_LEAF + 4;
            const std::array<Reduce::LeafInput, 1> inputs{{Reduce::LeafInput{0, 0, 8, 3, 2}}};
            const SushiRuntime::NodeSplit split = Reduce::leaf_fold_split_of(K_TERMS, inputs, 1, 4);
            const SushiRuntime::ByteRuns last = split.reads[0].map.region_of(SushiRuntime::SplitPart{0, 2, 3, 2, 3});

            EXPECT_EQ(split.extent, std::uint64_t{3});
            EXPECT_EQ(last.start, Reduce::K_FOLD_LEAF / 2 * 2 * 3 * 8);
            EXPECT_EQ(last.start + last.bytes(), ((K_TERMS / 2 - 1) * 3 + 1) * 8);
        }

        TEST(Small_LeafFoldSplit, AWholeInputIsReadWholeByEveryPartAndCostsItsBytesOncePerPart)
        {
            const auto inputs = std::make_tuple(Reduce::LeafInput{0, 0, 4, 1}, Reduce::LeafWholeInput{1, 400});
            const SushiRuntime::NodeSplit split = Reduce::leaf_fold_split_of(K_SPLIT_TERMS, inputs, 2, 8);

            ASSERT_EQ(split.reads.size(), std::size_t{2});
            EXPECT_EQ(split.reads[1].operand, std::uint32_t{1});
            EXPECT_EQ(split.reads[1].map.region_of(SushiRuntime::SplitPart{0, 0, 1, 0, 3}),
                      (SushiRuntime::ByteRuns{0, 400, 400, 1}));
            EXPECT_EQ(split.reads[1].map.region_of(SushiRuntime::SplitPart{0, 2, 3, 2, 3}),
                      (SushiRuntime::ByteRuns{0, 400, 400, 1}));
            EXPECT_EQ(split.cost.bytes.fixed, std::uint64_t{400});
            EXPECT_EQ(split.cost.bytes.linear, Reduce::K_FOLD_LEAF * 4 + 8);
        }
    } // namespace Test
} // namespace SushiBLAS
