/**************************************************************************/
/* test_product_split.cpp                                                 */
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
 * @file test_product_split.cpp
 * @brief Tests product_split_of on a hand-worked product cut along each side of C.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>
#include <SushiRuntime/machine/byte_runs.hpp>
#include <SushiRuntime/machine/node_split.hpp>
#include <SushiRuntime/machine/split_part.hpp>

#include <SushiBLAS/launch/split_maps.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_split.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns a row-major float product of m x n by depth 3, A, B and C in slots 0, 1, 2. */
            [[nodiscard]] Kernels::ProductSplitShape row_major_product(std::int64_t m, std::int64_t n)
            {
                Kernels::ProductSplitShape shape;
                shape.m = m;
                shape.n = n;
                shape.k = 3;
                shape.a = Launch::MatrixPlace{0, 0, 4, 3, true};
                shape.b = Launch::MatrixPlace{1, 0, 4, n, true};
                shape.c = Launch::MatrixPlace{2, 0, 4, n, true};
                return shape;
            }

            /// @brief Rows or columns [2, 4) of the axis.
            const SushiRuntime::SplitPart K_PART{0, 2, 4, 0, 1};
        } // namespace

        /** @brief Tests that a tall C is cut along its rows over its whole height. */
        TEST(Small_ProductSplit, ATallCIsCutAlongItsRows)
        {
            const SushiRuntime::NodeSplit split = Kernels::product_split_of<float>(row_major_product(6, 4));

            EXPECT_EQ(split.axis, static_cast<std::uint32_t>(Kernels::ProductSplitAxis::Rows));
            EXPECT_EQ(split.extent, std::uint64_t{6});
        }

        /** @brief Tests that a wide C is cut along its columns. */
        TEST(Small_ProductSplit, AWideCIsCutAlongItsColumns)
        {
            const SushiRuntime::NodeSplit split = Kernels::product_split_of<float>(row_major_product(4, 6));

            EXPECT_EQ(split.axis, static_cast<std::uint32_t>(Kernels::ProductSplitAxis::Columns));
            EXPECT_EQ(split.extent, std::uint64_t{6});
        }

        /** @brief Tests that the grain along the rows is the block rows of the Balanced tile. */
        TEST(Small_ProductSplit, TheGrainIsTheBlockOfTheTile)
        {
            constexpr Kernels::GemmTileTraits K_TILE =
                Kernels::gemm_tile_traits_of<float, Kernels::GemmTileRole::Balanced>();

            const SushiRuntime::NodeSplit split = Kernels::product_split_of<float>(row_major_product(6, 4));

            EXPECT_EQ(split.grain, static_cast<std::uint64_t>(K_TILE.block_m));
        }

        /** @brief Tests that a row part reads its rows of A and all of B, and writes its rows of C. */
        TEST(Small_ProductSplit, ARowPartReadsItsRowsOfAAndAllOfB)
        {
            const SushiRuntime::NodeSplit split = Kernels::product_split_of<float>(row_major_product(6, 4));

            ASSERT_EQ(split.reads.size(), std::size_t{2});
            ASSERT_EQ(split.writes.size(), std::size_t{1});
            EXPECT_EQ(split.reads[0].map.region_of(K_PART), (SushiRuntime::ByteRuns{2 * 3 * 4, 12, 12, 2}));
            EXPECT_EQ(split.reads[1].map.region_of(K_PART), (SushiRuntime::ByteRuns{0, 3 * 4 * 4, 3 * 4 * 4, 1}));
            EXPECT_EQ(split.writes[0].operand, std::uint32_t{2});
            EXPECT_EQ(split.writes[0].map.region_of(K_PART), (SushiRuntime::ByteRuns{2 * 4 * 4, 16, 16, 2}));
        }

        /** @brief Tests that a column part reads all of A and its columns of B, and writes its columns of C. */
        TEST(Small_ProductSplit, AColumnPartReadsAllOfAAndItsColumnsOfB)
        {
            const SushiRuntime::NodeSplit split = Kernels::product_split_of<float>(row_major_product(4, 6));

            EXPECT_EQ(split.reads[0].map.region_of(K_PART), (SushiRuntime::ByteRuns{0, 4 * 3 * 4, 4 * 3 * 4, 1}));
            EXPECT_EQ(split.reads[1].map.region_of(K_PART), (SushiRuntime::ByteRuns{2 * 4, 8, 6 * 4, 3}));
            EXPECT_EQ(split.writes[0].map.region_of(K_PART), (SushiRuntime::ByteRuns{2 * 4, 8, 6 * 4, 4}));
        }

        /** @brief Tests that a product that reads C reads the part's block of C too. */
        TEST(Small_ProductSplit, AProductThatReadsCReadsItsPartOfC)
        {
            Kernels::ProductSplitShape shape = row_major_product(6, 4);
            shape.reads_c = true;

            const SushiRuntime::NodeSplit split = Kernels::product_split_of<float>(shape);

            ASSERT_EQ(split.reads.size(), std::size_t{3});
            EXPECT_EQ(split.reads[2], split.writes[0]);
        }

        /** @brief Tests that a row of C costs 2 k n operations and k + n elements moved. */
        TEST(Small_ProductSplit, ARowCostsItsDotProductsAndItsElements)
        {
            const SushiRuntime::NodeSplit split = Kernels::product_split_of<float>(row_major_product(6, 4));

            EXPECT_EQ(split.cost.operations_of(K_PART), std::uint64_t{2 * 2 * 3 * 4});
            EXPECT_EQ(split.cost.bytes_of(K_PART), std::uint64_t{(3 * 4 + 2 * (3 + 4)) * 4});
        }
    } // namespace Test
} // namespace SushiBLAS
