/**************************************************************************/
/* test_gemm_tile_candidates.cpp                                          */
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
 * @file test_gemm_tile_candidates.cpp
 * @brief Tests the geometry of the candidate GEMM tile shapes.
 * @author Mustafa Garip
 */

#include <complex>
#include <cstddef>
#include <type_traits>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_candidates.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_GemmTileCandidates, APrefetchedRoleKeepsTheGeometryOfTheRole)
        {
            using Role = Kernels::GemmTile<float, Kernels::GemmTileRole::Wide>;
            using Prefetched = Kernels::GemmPrefetchedTile<float, Kernels::GemmTileRole::Wide>;

            EXPECT_TRUE((std::is_same_v<Prefetched::Pipeline, Kernels::GemmPrefetchedPipeline>));
            EXPECT_EQ(Prefetched::K_BLOCK_M, Role::K_BLOCK_M);
            EXPECT_EQ(Prefetched::K_BLOCK_N, Role::K_BLOCK_N);
            EXPECT_EQ(Prefetched::K_TILE_K, Role::K_TILE_K);
            EXPECT_EQ(Prefetched::K_WG_ITEMS, Role::K_WG_ITEMS);
            EXPECT_EQ(Prefetched::local_mem_bytes(), Role::local_mem_bytes());
        }

        TEST(Small_GemmTileCandidates, ReplacingThePipelineTwiceGivesTheStagedShapeBack)
        {
            using Role = Kernels::GemmTile<double, Kernels::GemmTileRole::Balanced>;
            using Back = Kernels::GemmTileWithPipeline<
                Kernels::GemmPrefetchedTile<double, Kernels::GemmTileRole::Balanced>,
                Kernels::GemmStagedPipeline>::type;

            EXPECT_TRUE((std::is_same<Back, Role>::value));
        }

        TEST(Small_GemmTileCandidates, AStagedRoleKeepsTheGeometryOfTheRole)
        {
            using Role = Kernels::GemmTile<float, Kernels::GemmTileRole::Large>;
            using Staged = Kernels::GemmStagedTile<float, Kernels::GemmTileRole::Large>;

            EXPECT_TRUE((std::is_same_v<Staged::Pipeline, Kernels::GemmStagedPipeline>));
            EXPECT_EQ(Staged::K_BLOCK_M, Role::K_BLOCK_M);
            EXPECT_EQ(Staged::K_BLOCK_N, Role::K_BLOCK_N);
            EXPECT_EQ(Staged::local_mem_bytes(), Role::local_mem_bytes());
        }

        TEST(Small_GemmTileCandidates, AStagedRectangleKeepsItsAspect)
        {
            using Tall = Kernels::GemmStagedTile<float, Kernels::GemmTileRole::DenseTall>;
            using Wide = Kernels::GemmStagedTile<float, Kernels::GemmTileRole::DenseWide>;

            EXPECT_EQ(Tall::K_BLOCK_M, 128);
            EXPECT_EQ(Tall::K_BLOCK_N, 64);
            EXPECT_EQ(Wide::K_BLOCK_M, 64);
            EXPECT_EQ(Wide::K_BLOCK_N, 128);
        }

        TEST(Small_GemmTileCandidates, AnInlinedRoleKeepsTheGeometryAndThePipelineOfTheRole)
        {
            using Role = Kernels::GemmTile<float, Kernels::GemmTileRole::Large>;
            using Inlined = Kernels::GemmInlinedTile<float, Kernels::GemmTileRole::Large>;

            EXPECT_TRUE((std::is_same_v<Inlined::Fetch, Kernels::GemmInlinedFetch>));
            EXPECT_TRUE((std::is_same_v<Inlined::Pipeline, Role::Pipeline>));
            EXPECT_EQ(Inlined::K_BLOCK_M, Role::K_BLOCK_M);
            EXPECT_EQ(Inlined::K_BLOCK_N, Role::K_BLOCK_N);
            EXPECT_EQ(Inlined::local_mem_bytes(), Role::local_mem_bytes());
        }

        TEST(Small_GemmTileCandidates, ReplacingTheFetchTwiceGivesTheRoleBack)
        {
            using Role = Kernels::GemmTile<double, Kernels::GemmTileRole::Wide>;
            using Back = Kernels::GemmTileWithFetch<
                Kernels::GemmInlinedTile<double, Kernels::GemmTileRole::Wide>,
                Kernels::GemmCalledFetch>::type;

            EXPECT_TRUE((std::is_same<Back, Role>::value));
        }

        TEST(Small_GemmTileCandidates, TheThinWideTileIs32By128WithFourByEightPerWorkItem)
        {
            using Shape = Kernels::GemmThinWideTile<float, 16>;

            EXPECT_EQ(Shape::K_WG_ITEMS, 128);
            EXPECT_EQ(Shape::K_ITEM_ROWS, 4);
            EXPECT_EQ(Shape::K_ITEM_COLS, 8);
            EXPECT_EQ(Shape::K_BLOCK_M, 32);
            EXPECT_EQ(Shape::K_BLOCK_N, 128);
            EXPECT_EQ(Shape::local_mem_bytes(), std::size_t{(16 * 36 + 16 * 132) * 4});
        }

        TEST(Small_GemmTileCandidates, TheHalfLargeTileIs64By128WithEightByEightPerWorkItem)
        {
            using Shape = Kernels::GemmHalfLargeTile<float, 8>;

            EXPECT_EQ(Shape::K_WG_ITEMS, 128);
            EXPECT_EQ(Shape::K_ITEM_ROWS, 8);
            EXPECT_EQ(Shape::K_BLOCK_M, 64);
            EXPECT_EQ(Shape::K_BLOCK_N, 128);
            EXPECT_EQ(Shape::K_SHARE_A, 4);
            EXPECT_EQ(Shape::K_SHARE_B, 8);
            EXPECT_EQ(Shape::local_mem_bytes(), std::size_t{(8 * 68 + 8 * 132) * 4});
        }

        TEST(Small_GemmTileCandidates, TheDenseSmallTileIs64By64WithFourByFourPerWorkItem)
        {
            using Shape = Kernels::GemmDenseSmallTile<float, 32>;

            EXPECT_EQ(Shape::K_WG_ITEMS, 256);
            EXPECT_EQ(Shape::K_ITEM_ROWS, 4);
            EXPECT_EQ(Shape::K_BLOCK_M, 64);
            EXPECT_EQ(Shape::K_BLOCK_N, 64);
            EXPECT_EQ(Shape::K_SHARE_A, 8);
            EXPECT_EQ(Shape::local_mem_bytes(), std::size_t{(32 * 68 + 32 * 68) * 4});
        }

        TEST(Small_GemmTileCandidates, TheLargeWideTileGivesAComplexFloatFourByEightPerWorkItem)
        {
            // 4 x 8 complex floats are 256 bytes, the accumulator budget of a FLOAT32 Large item.
            using Wide = Kernels::GemmLargeWideTile<std::complex<float>, 8>;

            EXPECT_EQ(Wide::K_ITEM_ROWS, 4);
            EXPECT_EQ(Wide::K_ITEM_COLS, 8);
            EXPECT_EQ(Wide::K_BLOCK_M, 64);
            EXPECT_EQ(Wide::K_BLOCK_N, 128);
        }

        TEST(Small_GemmTileCandidates, TheLargeDepthTileKeepsTheLargeBlockAtEveryDepth)
        {
            using Shallow = Kernels::GemmLargeDepthTile<float, 8>;
            using Deep = Kernels::GemmLargeDepthTile<float, 32>;
            using Role = Kernels::GemmTile<float, Kernels::GemmTileRole::Large>;

            EXPECT_EQ(Shallow::K_BLOCK_M, Role::K_BLOCK_M);
            EXPECT_EQ(Deep::K_BLOCK_N, Role::K_BLOCK_N);
            EXPECT_EQ(Shallow::K_SHARE_A, 4);
            EXPECT_EQ(Deep::K_SHARE_B, 16);
            EXPECT_EQ(Shallow::local_mem_bytes(), std::size_t{(8 * 132 + 8 * 132) * 4});
            EXPECT_EQ(Deep::local_mem_bytes(), std::size_t{(32 * 132 + 32 * 132) * 4});
        }

        TEST(Small_GemmTileCandidates, TheLargeDepthTileAtSixteenWithTheInlinedFetchIsTheLargeRole)
        {
            using Shape = Kernels::GemmLargeDepthTile<float, 16, Kernels::GemmPrefetchedPipeline,
                                                      Kernels::GemmInlinedFetch>;
            using Role = Kernels::GemmTile<float, Kernels::GemmTileRole::Large>;

            EXPECT_TRUE((std::is_same<Shape, Role>::value));
        }
    } // namespace Test
} // namespace SushiBLAS
