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
    } // namespace Test
} // namespace SushiBLAS
