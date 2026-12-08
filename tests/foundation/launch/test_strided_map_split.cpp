/**************************************************************************/
/* test_strided_map_split.cpp                                             */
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
 * @file test_strided_map_split.cpp
 * @brief Tests strided_map_split_of on a hand-worked map of two inputs.
 * @author Mustafa Garip
 */

#include <array>
#include <cstdint>

#include <gtest/gtest.h>
#include <SushiRuntime/machine/byte_runs.hpp>
#include <SushiRuntime/machine/node_split.hpp>
#include <SushiRuntime/machine/split_part.hpp>

#include <SushiBLAS/launch/strided_map_split.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns the split of a map of 12 doubles into slot 0 from slots 1 and 2, the second 16 bytes in. */
            [[nodiscard]] SushiRuntime::NodeSplit sample_split()
            {
                return Launch::strided_map_split_of<2>(12, 8, Launch::ElementPlace{0, 0},
                                                       {Launch::ElementPlace{1, 0}, Launch::ElementPlace{2, 16}});
            }

            /// @brief Elements [4, 9).
            const SushiRuntime::SplitPart K_PART{0, 4, 9, 0, 1};
        } // namespace

        /** @brief Tests that a map is cut along its elements with any cut allowed. */
        TEST(Small_StridedMapSplit, AMapIsCutAlongItsElements)
        {
            const SushiRuntime::NodeSplit split = sample_split();

            EXPECT_EQ(split.extent, std::uint64_t{12});
            EXPECT_EQ(split.grain, std::uint64_t{1});
            EXPECT_EQ(split.join.kind, SushiRuntime::JoinKind::None);
        }

        /** @brief Tests that a part writes and reads one band of its elements per operand. */
        TEST(Small_StridedMapSplit, APartTouchesOneBandPerOperand)
        {
            const SushiRuntime::NodeSplit split = sample_split();

            EXPECT_EQ(split.writes.at(0).map.region_of(K_PART), (SushiRuntime::ByteRuns{32, 40, 40, 1}));
            EXPECT_EQ(split.reads.at(1).operand, std::uint32_t{2});
            EXPECT_EQ(split.reads.at(1).map.region_of(K_PART), (SushiRuntime::ByteRuns{48, 40, 40, 1}));
        }

        /** @brief Tests that an element costs one operation and the bytes of its three operands. */
        TEST(Small_StridedMapSplit, AnElementCostsOneOperationAndThreeElementsMoved)
        {
            const SushiRuntime::NodeSplit split = sample_split();

            EXPECT_EQ(split.cost.operations_of(K_PART), std::uint64_t{5});
            EXPECT_EQ(split.cost.bytes_of(K_PART), std::uint64_t{5 * 3 * 8});
        }
    } // namespace Test
} // namespace SushiBLAS
