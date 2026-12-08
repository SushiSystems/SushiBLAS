/**************************************************************************/
/* test_gemm_epilogue_split.cpp                                           */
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
 * @file test_gemm_epilogue_split.cpp
 * @brief Tests the maps of a GEMM epilogue's tensors in one part of a split GEMM.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <optional>

#include <gtest/gtest.h>
#include <SushiRuntime/machine/split_part.hpp>

#include <SushiBLAS/blas/gemm_epilogue_split.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        using Kernels::ProductSplitAxis;

        namespace
        {
            /** @brief Returns a write placed at strides (row_stride, column_stride), spanning span elements. */
            [[nodiscard]] Dispatch::EpilogueOperandSplit placed_write(int64_t row_stride, int64_t column_stride,
                                                                      int64_t span)
            {
                Dispatch::EpilogueOperandSplit write;
                write.written = true;
                write.placed = true;
                write.row_stride = row_stride;
                write.column_stride = column_stride;
                write.element_span = span;
                return write;
            }
        } // namespace

        /** @brief Tests that a read of 6 floats at element 2 is read whole, through its end, and costs 24 bytes once. */
        TEST(Small_GemmEpilogueSplitMaps, AReadIsTheWholeTensorThroughItsEnd)
        {
            Dispatch::EpilogueOperandSplit read;
            read.element_span = 6;

            const Dispatch::EpilogueSplitMaps maps = *Dispatch::epilogue_split_maps(
                Dispatch::GemmEpilogueSplit{{read}, {OperandBinding{4, 2 * sizeof(float)}}},
                ProductSplitAxis::Rows, 3, 6, sizeof(float));

            ASSERT_EQ(maps.reads.size(), std::size_t{1});
            EXPECT_EQ(maps.reads[0].operand, std::uint32_t{4});
            EXPECT_EQ(maps.reads[0].map.region_of(SushiRuntime::SplitPart{0, 1, 2, 0, 1}),
                      (SushiRuntime::ByteRuns{0, 8 * sizeof(float), 8 * sizeof(float), 1}));
            EXPECT_EQ(maps.whole_bytes, std::uint64_t{6 * sizeof(float)});
            EXPECT_TRUE(maps.writes.empty());
        }

        /**
         * @brief Tests that a column-major write (row stride 1, column stride 5) of a 4 x 3 C cut
         *        along its columns is the band of columns [1, 3): two lines of four elements, five apart.
         */
        TEST(Small_GemmEpilogueSplitMaps, AColumnMajorWriteCutAlongColumnsIsItsColumns)
        {
            const Dispatch::EpilogueSplitMaps maps = *Dispatch::epilogue_split_maps(
                Dispatch::GemmEpilogueSplit{{placed_write(1, 5, 15)}, {OperandBinding{3, 0}}},
                ProductSplitAxis::Columns, 4, 3, sizeof(float));

            ASSERT_EQ(maps.writes.size(), std::size_t{1});
            EXPECT_EQ(maps.writes[0].map.region_of(SushiRuntime::SplitPart{1, 1, 3, 0, 1}),
                      (SushiRuntime::ByteRuns{5 * sizeof(float), 4 * sizeof(float), 5 * sizeof(float), 2}));
            EXPECT_EQ(maps.unit_bytes, std::uint64_t{4 * sizeof(float)});
        }

        /** @brief Tests that a write declared with no place has no map. */
        TEST(Small_GemmEpilogueSplitMaps, AnUnplacedWriteHasNoMap)
        {
            Dispatch::EpilogueOperandSplit write;
            write.written = true;
            write.element_span = 12;

            EXPECT_FALSE(Dispatch::epilogue_split_maps(
                             Dispatch::GemmEpilogueSplit{{write}, {OperandBinding{3, 0}}},
                             ProductSplitAxis::Rows, 3, 4, sizeof(float))
                             .has_value());
        }

        /** @brief Tests that a placed write has no map along the batch, where every matrix writes it. */
        TEST(Small_GemmEpilogueSplitMaps, APlacedWriteHasNoMapAlongTheBatch)
        {
            EXPECT_FALSE(Dispatch::epilogue_split_maps(
                             Dispatch::GemmEpilogueSplit{{placed_write(4, 1, 12)}, {OperandBinding{3, 0}}},
                             ProductSplitAxis::Batch, 3, 4, sizeof(float))
                             .has_value());
        }
    } // namespace Test
} // namespace SushiBLAS
