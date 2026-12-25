/**************************************************************************/
/* test_matrix_fragment_layout.cpp                                        */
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
 * @file test_matrix_fragment_layout.cpp
 * @brief Tests the lane maps of the matrix instructions against the vendors' register layouts.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cstddef>
#include <set>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/typed_suite_naming/default_type_names.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_joint_matrix_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_fragment_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_tile_layout.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::AmdMfmaLanes;
            using Kernels::AmdWmmaGfx11Lanes;
            using Kernels::AmdWmmaGfx12Lanes;
            using Kernels::GemmJointMatrixSmallTile;
            using Kernels::GemmJointMatrixTile;
            using Kernels::LdmatrixFirst;
            using Kernels::LdmatrixSecond;
            using Kernels::MatrixSubGroupGrid;
            using Kernels::MatrixTilePoint;
            using Kernels::MmaAccumulatorLanes;
            using Kernels::TileOrder;

            /// @brief Coordinates a map names.
            using Cells = std::set<std::pair<int, int>>;

            /** @brief Returns every cell of a rows x cols grid. */
            [[nodiscard]] Cells grid(int rows, int cols)
            {
                Cells all;
                for (int r = 0; r < rows; ++r)
                    for (int c = 0; c < cols; ++c)
                        all.emplace(r, c);
                return all;
            }

            /** @brief Returns the (row, column) of every sum the lanes of an AMD wave hold. */
            template<typename Lanes>
            [[nodiscard]] Cells amd_sums()
            {
                Cells seen;
                for (int lane = 0; lane < Lanes::K_LANES; ++lane)
                    for (int value = 0; value < Lanes::K_VALUES; ++value)
                        seen.emplace(Lanes::row_of(lane, value), Lanes::col_of(lane));
                return seen;
            }

            /** @brief Returns the (line, K-step) of every element the lanes of a wave load. */
            template<typename Lanes>
            [[nodiscard]] Cells amd_loads()
            {
                Cells seen;
                for (int lane = 0; lane < Lanes::K_LANES; ++lane)
                    for (int step = 0; step < Lanes::K_RUN; ++step)
                        seen.emplace(Lanes::line_of(lane), Lanes::depth_of(lane) + step);
                return seen;
            }

            /** @brief Returns the (row, column) of every sum the lanes of a warp hold. */
            [[nodiscard]] Cells mma_sums()
            {
                Cells seen;
                for (int lane = 0; lane < 32; ++lane)
                    for (int value = 0; value < MmaAccumulatorLanes::K_VALUES; ++value)
                        seen.emplace(MmaAccumulatorLanes::row_of(lane, value),
                                     MmaAccumulatorLanes::col_of(lane, value));
                return seen;
            }

            /** @brief Returns whether the sub-groups own each cell of the block exactly once. */
            template<typename Block, int Lanes>
            [[nodiscard]] bool covers_block_once()
            {
                using Grid = MatrixSubGroupGrid<Block, Lanes>;
                std::vector<int> owners(static_cast<std::size_t>(Block::K_BLOCK_M * Block::K_BLOCK_N));
                for (int id = 0; id < Grid::K_SUB_GROUPS; ++id)
                    for (int r = 0; r < Grid::K_BLOCK_M; ++r)
                        for (int c = 0; c < Grid::K_BLOCK_N; ++c)
                        {
                            const int row = Grid::row_of(id) + r;
                            const int col = Grid::col_of(id) + c;
                            if (row < 0 || row >= Block::K_BLOCK_M || col < 0 ||
                                col >= Block::K_BLOCK_N)
                                return false;
                            ++owners[static_cast<std::size_t>(row * Block::K_BLOCK_N + col)];
                        }
                return std::all_of(owners.begin(), owners.end(),
                                   [](int count) { return count == 1; });
            }

            /** @brief Checks a line and a chunk. */
            void expect_point(const MatrixTilePoint& at, int line, int chunk)
            {
                EXPECT_EQ(at.line, line);
                EXPECT_EQ(at.chunk, chunk);
            }

            /// @brief Names an AMD lane map as a test parameter.
            using AmdLanes = ::testing::Types<AmdWmmaGfx11Lanes, AmdWmmaGfx12Lanes, AmdMfmaLanes>;
        } // namespace

        /** @brief Tests that the sub-groups of every width cover the large block once. */
        TEST(Small_MatrixFragmentLayout, TheSubGroupsOfEveryWidthCoverTheLargeBlockOnce)
        {
            EXPECT_TRUE((covers_block_once<GemmJointMatrixTile, 8>()));
            EXPECT_TRUE((covers_block_once<GemmJointMatrixTile, 16>()));
            EXPECT_TRUE((covers_block_once<GemmJointMatrixTile, 32>()));
            EXPECT_TRUE((covers_block_once<GemmJointMatrixTile, 64>()));
        }

        /** @brief Tests that the sub-groups of every width cover the small block once. */
        TEST(Small_MatrixFragmentLayout, TheSubGroupsOfEveryWidthCoverTheSmallBlockOnce)
        {
            EXPECT_TRUE((covers_block_once<GemmJointMatrixSmallTile, 8>()));
            EXPECT_TRUE((covers_block_once<GemmJointMatrixSmallTile, 16>()));
            EXPECT_TRUE((covers_block_once<GemmJointMatrixSmallTile, 32>()));
            EXPECT_TRUE((covers_block_once<GemmJointMatrixSmallTile, 64>()));
        }

        /** @brief Tests that registers 0 and 1 of A hold K-steps 0 to 7 of both row halves. */
        TEST(Small_MatrixFragmentLayoutLdmatrix, RegistersZeroAndOneOfAHoldTheFirstKSteps)
        {
            // Lanes 0, 8, 16 and 24 open registers 0, 1, 2 and 3; rows 32 to 47, K-steps 16 to 31.
            constexpr TileOrder K_DEPTH = TileOrder::DepthContiguous;
            expect_point(LdmatrixFirst::point_of<K_DEPTH>(32, 1, 0), 32, 2);
            expect_point(LdmatrixFirst::point_of<K_DEPTH>(32, 1, 8), 40, 2);
            expect_point(LdmatrixFirst::point_of<K_DEPTH>(32, 1, 16), 32, 3);
            expect_point(LdmatrixFirst::point_of<K_DEPTH>(32, 1, 24), 40, 3);
        }

        /** @brief Tests that an edge-contiguous A fills the same registers through a transpose. */
        TEST(Small_MatrixFragmentLayoutLdmatrix, AnEdgeContiguousAFillsTheSameRegisters)
        {
            constexpr TileOrder K_EDGE = TileOrder::EdgeContiguous;
            expect_point(LdmatrixFirst::point_of<K_EDGE>(32, 1, 0), 16, 4);
            expect_point(LdmatrixFirst::point_of<K_EDGE>(32, 1, 8), 16, 5);
            expect_point(LdmatrixFirst::point_of<K_EDGE>(32, 1, 16), 24, 4);
            expect_point(LdmatrixFirst::point_of<K_EDGE>(32, 1, 24), 24, 5);
        }

        /** @brief Tests that registers 0 and 1 of B hold 16 K-steps of its first 8 columns. */
        TEST(Small_MatrixFragmentLayoutLdmatrix, RegistersZeroAndOneOfBHoldTheFirstColumns)
        {
            constexpr TileOrder K_DEPTH = TileOrder::DepthContiguous;
            expect_point(LdmatrixSecond::point_of<K_DEPTH>(16, 0, 0), 16, 0);
            expect_point(LdmatrixSecond::point_of<K_DEPTH>(16, 0, 8), 16, 1);
            expect_point(LdmatrixSecond::point_of<K_DEPTH>(16, 0, 16), 24, 0);
            expect_point(LdmatrixSecond::point_of<K_DEPTH>(16, 0, 24), 24, 1);
        }

        /** @brief Tests that an edge-contiguous B fills the same registers through a transpose. */
        TEST(Small_MatrixFragmentLayoutLdmatrix, AnEdgeContiguousBFillsTheSameRegisters)
        {
            constexpr TileOrder K_EDGE = TileOrder::EdgeContiguous;
            expect_point(LdmatrixSecond::point_of<K_EDGE>(16, 0, 0), 0, 2);
            expect_point(LdmatrixSecond::point_of<K_EDGE>(16, 0, 8), 8, 2);
            expect_point(LdmatrixSecond::point_of<K_EDGE>(16, 0, 16), 0, 3);
            expect_point(LdmatrixSecond::point_of<K_EDGE>(16, 0, 24), 8, 3);
        }

        /** @brief Tests that the lanes of a warp hold each sum of a 16 x 8 product once. */
        TEST(Small_MatrixFragmentLayoutMma, TheLanesOfAWarpHoldEachSumOnce)
        {
            EXPECT_EQ(mma_sums(), grid(16, 8));
        }

        /** @brief Tests a lane against the PTX manual's accumulator figure. */
        TEST(Small_MatrixFragmentLayoutMma, LaneFiveHoldsRowsOneAndNineOfColumnsTwoAndThree)
        {
            EXPECT_EQ(MmaAccumulatorLanes::row_of(5, 0), 1);
            EXPECT_EQ(MmaAccumulatorLanes::row_of(5, 2), 9);
            EXPECT_EQ(MmaAccumulatorLanes::col_of(5, 0), 2);
            EXPECT_EQ(MmaAccumulatorLanes::col_of(5, 1), 3);
        }

        /// @brief Runs one AMD instruction's lane map.
        template<typename Lanes>
        class Small_MatrixFragmentLayoutAmd : public ::testing::Test
        {
        };

        SB_TYPED_TEST_SUITE(Small_MatrixFragmentLayoutAmd, AmdLanes);

        /** @brief Tests that the lanes of a wave hold each sum of a 16 x 16 product once. */
        TYPED_TEST(Small_MatrixFragmentLayoutAmd, TheLanesOfAWaveHoldEachSumOnce)
        {
            EXPECT_EQ(amd_sums<TypeParam>(), grid(16, 16));
            EXPECT_EQ(TypeParam::K_LANES * TypeParam::K_VALUES, 256);
        }

        /** @brief Tests that the lanes of a wave load every element of a 16 x 16 operand. */
        TYPED_TEST(Small_MatrixFragmentLayoutAmd, TheLanesOfAWaveLoadEveryElement)
        {
            EXPECT_EQ(amd_loads<TypeParam>(), grid(16, 16));
        }
    } // namespace Test
} // namespace SushiBLAS
