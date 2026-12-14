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
 * @brief Tests the geometry of the joint_matrix HALF GEMM and its extents-fit rule against hand values.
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
            using Kernels::GemmJointMatrixTile;

            /** @brief Returns a profile with the HALF matrix units. */
            [[nodiscard]] Device::Profile matrix_units()
            {
                Device::Profile p;
                p.supports_half_matrix = true;
                return p;
            }
        } // namespace

        TEST(Small_GemmJointMatrixTile, ASubGroupOwnsFourByTwoFragmentsOfSixteenAndAGroupTwoByTwoSubGroups)
        {
            // 16 * 4 = 64 rows, 16 * 2 = 32 columns per sub-group; 128 x 64 per work-group.
            EXPECT_EQ(GemmJointMatrixTile::K_SUB_BLOCK_M, 64);
            EXPECT_EQ(GemmJointMatrixTile::K_SUB_BLOCK_N, 32);
            EXPECT_EQ(GemmJointMatrixTile::K_BLOCK_M, 128);
            EXPECT_EQ(GemmJointMatrixTile::K_BLOCK_N, 64);
            EXPECT_EQ(GemmJointMatrixTile::K_TILE_K, 32);
            EXPECT_EQ(GemmJointMatrixTile::K_STAGES, 2);
        }

        TEST(Small_GemmJointMatrixTile, AWorkGroupHolds128WorkItems)
        {
            // 32 items per sub-group * 2 * 2 sub-groups.
            EXPECT_EQ(GemmJointMatrixTile::K_WG_ITEMS, 128);
        }

        TEST(Small_GemmJointMatrixTile, ExtentsThatAreMultiplesOfTheFragmentOnMatrixUnitsFit)
        {
            EXPECT_TRUE(Kernels::joint_matrix_extents_fit(matrix_units(), 32, 48, 16));
        }

        TEST(Small_GemmJointMatrixTile, ADeviceWithoutMatrixUnitsFitsNoProduct)
        {
            EXPECT_FALSE(Kernels::joint_matrix_extents_fit(Device::Profile{}, 32, 48, 16));
        }

        TEST(Small_GemmJointMatrixTile, ARowCountThatIsNotAMultipleOfTheFragmentDoesNotFit)
        {
            EXPECT_FALSE(Kernels::joint_matrix_extents_fit(matrix_units(), 24, 48, 16));
        }

        TEST(Small_GemmJointMatrixTile, AColumnCountThatIsNotAMultipleOfTheFragmentDoesNotFit)
        {
            EXPECT_FALSE(Kernels::joint_matrix_extents_fit(matrix_units(), 32, 17, 16));
        }

        TEST(Small_GemmJointMatrixTile, ADepthThatIsNotAMultipleOfTheFragmentDoesNotFit)
        {
            EXPECT_FALSE(Kernels::joint_matrix_extents_fit(matrix_units(), 32, 48, 8));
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
