/**************************************************************************/
/* test_gemm_tile_shape.cpp                                               */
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
 * @file test_gemm_tile_shape.cpp
 * @brief Tests the sizes, the pipeline and the fetch GemmTileShape derives from its parameters.
 * @author Mustafa Garip
 */

#include <complex>
#include <cstddef>
#include <type_traits>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_shape.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_GemmTileShape, TheRegisterBlockIsTheLargestSquareThatFitsTheBudget)
        {
            EXPECT_EQ(Kernels::register_block_dim<float>(256, 8), 8);
            EXPECT_EQ(Kernels::register_block_dim<double>(256, 8), 4);
            EXPECT_EQ(Kernels::register_block_dim<std::complex<double>>(256, 8), 4);
            EXPECT_EQ(Kernels::register_block_dim<float>(64, 8), 4);
            EXPECT_EQ(Kernels::register_block_dim<float>(1024, 8), 8);
            EXPECT_EQ(Kernels::register_block_dim<double>(4, 8), 1);
        }

        TEST(Small_GemmTileShape, ARowAspectStretchesTheRegisterBlockDownTheRows)
        {
            using Shape = Kernels::GemmTileShape<float, 16, 16, 128, 16,
                                                 Kernels::GemmPrefetchedPipeline,
                                                 Kernels::GemmInlinedFetch, 1, 2>;

            EXPECT_EQ(Shape::K_ITEM_ROWS, 8);
            EXPECT_EQ(Shape::K_ITEM_COLS, 4);
            EXPECT_EQ(Shape::K_BLOCK_M, 128);
            EXPECT_EQ(Shape::K_BLOCK_N, 64);
        }

        TEST(Small_GemmTileShape, TheAccumulatorBytesAreThoseOfTheSumsOneItemHolds)
        {
            // HALF sums 8 x 8 values in FLOAT32; 4 x 4 doubles leave half of the budget unused.
            EXPECT_EQ((Kernels::GemmTileShape<sycl::half, 8, 8, 256, 16>::K_ACCUMULATOR_BYTES),
                      std::size_t{256});
            EXPECT_EQ((Kernels::GemmTileShape<double, 8, 8, 256, 16>::K_ACCUMULATOR_BYTES),
                      std::size_t{128});
        }

        TEST(Small_GemmTileShape, HALFTakesTheRegisterBlockOfItsFloat32Accumulator)
        {
            using Shape = Kernels::GemmTileShape<sycl::half, 8, 8, 256, 16>;

            EXPECT_EQ(Shape::K_ITEM_ROWS, 8);
            EXPECT_EQ(Shape::local_mem_bytes(), std::size_t{(16 * 72 + 16 * 72) * 2});
        }

        TEST(Small_GemmTileShape, BlocksAndPaddingFollowTheWorkGroupAndTheDepth)
        {
            using Shape = Kernels::GemmTileShape<double, 4, 16, 128, 8>;

            EXPECT_EQ(Shape::K_WG_ITEMS, 64);
            EXPECT_EQ(Shape::K_ITEM_ROWS, 4);
            EXPECT_EQ(Shape::K_BLOCK_M, 16);
            EXPECT_EQ(Shape::K_BLOCK_N, 64);
            EXPECT_EQ(Shape::K_TILE_A_LD, 18);
            EXPECT_EQ(Shape::K_TILE_B_LD, 66);
            EXPECT_EQ(Shape::local_mem_bytes(), std::size_t{(8 * 18 + 8 * 66) * 8});
        }

        TEST(Small_GemmTileShape, TheFragmentIsOne128BitLoadCappedAtTheRegisterBlock)
        {
            EXPECT_EQ((Kernels::GemmTileShape<float, 8, 8, 256, 16>::K_FRAGMENT), 4);
            EXPECT_EQ((Kernels::GemmTileShape<double, 8, 8, 256, 16>::K_FRAGMENT), 2);
            EXPECT_EQ((Kernels::GemmTileShape<sycl::half, 8, 8, 256, 16>::K_FRAGMENT), 8);
            EXPECT_EQ((Kernels::GemmTileShape<float, 8, 8, 16, 16>::K_FRAGMENT), 2);
            EXPECT_EQ((Kernels::GemmTileShape<std::complex<float>, 8, 8, 256, 16>::K_FRAGMENT), 1);
        }

        TEST(Small_GemmTileShape, AComplexFloatStagesTwoElementsALoadAndKeepsOneAFragment)
        {
            EXPECT_EQ(Kernels::GemmStagedLanes<std::complex<float>>::K_VALUE, 2);
            EXPECT_EQ(Kernels::GemmVectorLanes<std::complex<float>>::K_VALUE, 1);
        }

        TEST(Small_GemmTileShape, EveryOtherTypeStagesItsVectorLanes)
        {
            EXPECT_EQ(Kernels::GemmStagedLanes<float>::K_VALUE, 4);
            EXPECT_EQ(Kernels::GemmStagedLanes<double>::K_VALUE, 2);
            EXPECT_EQ(Kernels::GemmStagedLanes<std::complex<double>>::K_VALUE, 1);
        }

        TEST(Small_GemmTileShape, AScalarReadTypeKeepsTheOneAndTwoElementPadding)
        {
            using Shape = Kernels::GemmTileShape<std::complex<double>, 8, 8, 256, 16>;

            EXPECT_EQ(Shape::K_TILE_A_LD, Shape::K_BLOCK_M + 1);
            EXPECT_EQ(Shape::K_TILE_B_LD, Shape::K_BLOCK_N + 2);
        }

        TEST(Small_GemmTileShape, EveryWorkItemLoadsAnEqualShareOfEachTile)
        {
            using Balanced = Kernels::GemmTileShape<float, 8, 8, 256, 16>;
            using Large = Kernels::GemmTileShape<float, 16, 16, 256, 16>;

            EXPECT_EQ(Balanced::K_SHARE_A, 16);
            EXPECT_EQ(Balanced::K_SHARE_B, 16);
            EXPECT_EQ(Large::K_BLOCK_M, 128);
            EXPECT_EQ(Large::K_SHARE_A, 8);
            EXPECT_EQ(Large::K_SHARE_B, 8);
        }

        TEST(Small_GemmTileShape, AShapeIsStagedUnlessItNamesThePrefetchedPipeline)
        {
            using Staged = Kernels::GemmTileShape<float, 8, 8, 256, 16>;
            using Prefetched =
                Kernels::GemmTileShape<float, 8, 8, 256, 16, Kernels::GemmPrefetchedPipeline>;

            EXPECT_TRUE((std::is_same_v<Staged::Pipeline, Kernels::GemmStagedPipeline>));
            EXPECT_TRUE((std::is_same_v<Prefetched::Pipeline, Kernels::GemmPrefetchedPipeline>));
            EXPECT_EQ(Prefetched::local_mem_bytes(), Staged::local_mem_bytes());
        }

        TEST(Small_GemmTileShape, TheRegisterBlockWithAnAspectIsTheLargestRowEdgeThatFits)
        {
            EXPECT_EQ(Kernels::register_block_dim<float>(128, 8, 2), 4);
            EXPECT_EQ(Kernels::register_block_dim<double>(128, 8, 2), 2);
            EXPECT_EQ(Kernels::register_block_dim<float>(256, 8, 2), 4);
            EXPECT_EQ(Kernels::register_block_dim<float>(256, 8, 1), 8);
        }

        TEST(Small_GemmTileShape, AShapeWithAnAspectOfTwoHoldsTwiceAsManyColumnsAsRows)
        {
            using Shape = Kernels::GemmTileShape<float, 8, 16, 128, 16, Kernels::GemmStagedPipeline,
                                                 Kernels::GemmCalledFetch, 2>;

            EXPECT_EQ(Shape::K_ITEM_ROWS, 4);
            EXPECT_EQ(Shape::K_ITEM_COLS, 8);
            EXPECT_EQ(Shape::K_BLOCK_M, 32);
            EXPECT_EQ(Shape::K_BLOCK_N, 128);
            EXPECT_EQ(Shape::K_FRAGMENT, 4);
            EXPECT_EQ(Shape::K_TILE_A_LD, 36);
            EXPECT_EQ(Shape::K_TILE_B_LD, 132);
            EXPECT_EQ(Shape::K_SHARE_A, 4);
            EXPECT_EQ(Shape::K_SHARE_B, 16);
            EXPECT_EQ(Shape::local_mem_bytes(), std::size_t{(16 * 36 + 16 * 132) * 4});
        }

        TEST(Small_GemmTileShape, AShapeIsSquareUnlessItNamesAnAspect)
        {
            using Shape = Kernels::GemmTileShape<float, 8, 8, 256, 16>;

            EXPECT_EQ(Shape::K_ITEM_ASPECT, 1);
            EXPECT_EQ(Shape::K_ITEM_COLS, Shape::K_ITEM_ROWS);
        }

        TEST(Small_GemmTileShape, AShapeIsCalledUnlessItNamesTheInlinedFetch)
        {
            using Called = Kernels::GemmTileShape<float, 16, 16, 256, 16>;
            using Inlined = Kernels::GemmTileShape<float, 16, 16, 256, 16,
                                                   Kernels::GemmStagedPipeline,
                                                   Kernels::GemmInlinedFetch>;

            EXPECT_TRUE((std::is_same_v<Called::Fetch, Kernels::GemmCalledFetch>));
            EXPECT_TRUE((std::is_same_v<Inlined::Fetch, Kernels::GemmInlinedFetch>));
            EXPECT_EQ(Inlined::local_mem_bytes(), Called::local_mem_bytes());
        }
    } // namespace Test
} // namespace SushiBLAS
