/**************************************************************************/
/* test_gemm_joint_matrix_tile.cpp                                        */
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
 * @file test_gemm_joint_matrix_tile.cpp
 * @brief Tests the blocks of the matrix-unit HALF GEMM, when the small one is used and which
 *        extents fit.
 * @author Mustafa Garip
 */

#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_joint_matrix_tile.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::GemmJointMatrixSmallTile;
            using Kernels::GemmJointMatrixTile;

            /** @brief Returns a profile with HALF matrix units. */
            [[nodiscard]] Device::Profile matrix_units()
            {
                Device::Profile p;
                p.matrix_unit = Device::MatrixUnit::NvidiaMmaSm80;
                return p;
            }
        } // namespace

        /** @brief Tests that an item of the large block holds twice the accumulators of a small. */
        TEST(Small_GemmJointMatrixTile, AnItemHoldsSixtyFourSumsOfALargeBlockAndThirtyTwoOfASmall)
        {
            // 128 * 64 / 128 and 64 * 64 / 128.
            EXPECT_EQ(GemmJointMatrixTile::K_BLOCK_M * GemmJointMatrixTile::K_BLOCK_N /
                          GemmJointMatrixTile::K_WG_ITEMS,
                      64);
            EXPECT_EQ(GemmJointMatrixSmallTile::K_BLOCK_M * GemmJointMatrixSmallTile::K_BLOCK_N /
                          GemmJointMatrixSmallTile::K_WG_ITEMS,
                      32);
        }

        /** @brief Tests that fewer than two large blocks a unit ask for the small block. */
        TEST(Small_GemmJointMatrixTile, FewerThanTwoLargeBlocksAUnitAskForTheSmallBlock)
        {
            // 1024 x 1024 is 8 x 16 = 128 large blocks against 2 * 80 = 160.
            EXPECT_TRUE(Kernels::uses_small_matrix_block(80, 1024, 1024, 1));
        }

        /** @brief Tests that two large blocks a unit keep the large block. */
        TEST(Small_GemmJointMatrixTile, TwoLargeBlocksAUnitKeepTheLargeBlock)
        {
            // 128 blocks against 2 * 64 = 128.
            EXPECT_FALSE(Kernels::uses_small_matrix_block(64, 1024, 1024, 1));
        }

        /** @brief Tests that the blocks of every batch entry count. */
        TEST(Small_GemmJointMatrixTile, TheBlocksOfEveryBatchEntryCount)
        {
            EXPECT_FALSE(Kernels::uses_small_matrix_block(80, 1024, 1024, 2));
        }

        TEST(Small_GemmJointMatrixTile, SmallBlocksCoverSixtyFourRowsTighter)
        {
            EXPECT_TRUE(Kernels::small_matrix_block_covers_tighter(64));
        }

        TEST(Small_GemmJointMatrixTile, SmallBlocksCoverAHundredAndNinetyTwoRowsTighter)
        {
            // Three small blocks stage the 384 lines of two large ones and hold 64 rows fewer.
            EXPECT_TRUE(Kernels::small_matrix_block_covers_tighter(192));
        }

        TEST(Small_GemmJointMatrixTile, ALargeBlockThatIsFullStaysLarge)
        {
            EXPECT_FALSE(Kernels::small_matrix_block_covers_tighter(128));
        }

        TEST(Small_GemmJointMatrixTile, SmallBlocksThatStageMoreLinesAreNotTaken)
        {
            // Five small blocks stage 640 lines and three large ones 576.
            EXPECT_FALSE(Kernels::small_matrix_block_covers_tighter(320));
        }

        TEST(Small_GemmJointMatrixTile, AnOperandInWholeRunsOfEightFitsTheMatrixUnits)
        {
            EXPECT_TRUE(Kernels::matrix_fragment_strides_fit(24, 576));
        }

        TEST(Small_GemmJointMatrixTile, AnOperandWithNoLeadDoesNotFitTheMatrixUnits)
        {
            EXPECT_FALSE(Kernels::matrix_fragment_strides_fit(0, 0));
        }

        TEST(Small_GemmJointMatrixTile, ExtentsThatAreMultiplesOfTheFragmentOnMatrixUnitsFit)
        {
            EXPECT_TRUE(Kernels::joint_matrix_extents_fit(matrix_units(), 32, 48, 16));
        }

        TEST(Small_GemmJointMatrixTile, ADeviceWithoutMatrixUnitsFitsNoProduct)
        {
            EXPECT_FALSE(Kernels::joint_matrix_extents_fit(Device::Profile{}, 32, 48, 16));
        }

        TEST(Small_GemmJointMatrixTile, ExtentsThatAreNotMultiplesOfTheFragmentFit)
        {
            EXPECT_TRUE(Kernels::joint_matrix_extents_fit(matrix_units(), 24, 17, 8));
        }

        TEST(Small_GemmJointMatrixTile, AZeroExtentDoesNotFit)
        {
            EXPECT_FALSE(Kernels::joint_matrix_extents_fit(matrix_units(), 0, 48, 16));
        }

        TEST(Small_GemmJointMatrixTile, ANegativeExtentThatIsAMultipleOfTheFragmentDoesNotFit)
        {
            EXPECT_FALSE(Kernels::joint_matrix_extents_fit(matrix_units(), 32, -16, 16));
        }
    } // namespace Test
} // namespace SushiBLAS
