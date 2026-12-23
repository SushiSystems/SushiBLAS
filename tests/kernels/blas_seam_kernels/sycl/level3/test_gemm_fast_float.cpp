/**************************************************************************/
/* test_gemm_fast_float.cpp                                               */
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
 * @file test_gemm_fast_float.cpp
 * @brief Tests how the FLOAT32 tile kernel stages its operands and which layouts it compiles.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/symmetric_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_fast_float.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace Fast = Kernels::SYCL::Detail;
            using Kernels::GemmTile;
            using Kernels::GemmTileRole;
            using Kernels::OperandAccess;
            using Symmetric = Kernels::SymmetricAccess<Kernels::Unconjugated>;

            /// @brief The FLOAT32 Large shape, 8 x 8 sums an item.
            using Large = GemmTile<float, GemmTileRole::Large>;

            /// @brief The FLOAT32 Dense shape, 4 x 4 sums an item.
            using Dense = GemmTile<float, GemmTileRole::Dense>;

            /** @brief Returns a pointer at an address no kernel reads. */
            [[nodiscard]] const float* at_address(std::uintptr_t address)
            {
                return reinterpret_cast<const float*>(address);
            }

            /** @brief Returns the layouts visit_fast_float_layouts hands its visitor. */
            template<typename AccessA, typename AccessB>
            [[nodiscard]] std::pair<bool, bool> visited(bool a_col, bool b_row)
            {
                return Fast::visit_fast_float_layouts<AccessA, AccessB>(
                    a_col, b_row, [](auto a, auto b)
                    { return std::pair(decltype(a)::value, decltype(b)::value); });
            }
        } // namespace

        TEST(Small_GemmFastFloat, TheKernelCompilesForAFloatShapeWithOneStridedOperand)
        {
            using Balanced = GemmTile<float, GemmTileRole::Balanced>;

            EXPECT_TRUE((Fast::runs_fast_float<float, Large, OperandAccess, OperandAccess>()));
            EXPECT_TRUE((Fast::runs_fast_float<float, Large, Symmetric, OperandAccess>()));
            EXPECT_FALSE((Fast::runs_fast_float<float, Large, Symmetric, Symmetric>()));
            EXPECT_FALSE((Fast::runs_fast_float<float, Balanced, OperandAccess, OperandAccess>()));
        }

        TEST(Small_GemmFastFloat, AnOperandIsStagedAlongTheAxisItIsContiguousIn)
        {
            const Fast::FastFloatStaging staging = Fast::fast_float_staging<Large>(
                at_address(64), OperandAccess{1, 128, false}, 0, at_address(64),
                OperandAccess{128, 1, false}, 0, 128, 128, 64);

            EXPECT_TRUE(staging.a_col);
            EXPECT_TRUE(staging.b_row);
        }

        TEST(Small_GemmFastFloat, ALoadIsAsWideAsTheExtentAndTheAlignmentAllow)
        {
            // 128 rows take loads of four; 130 columns are a multiple of two alone.
            const Fast::FastFloatStaging staging = Fast::fast_float_staging<Large>(
                at_address(64), OperandAccess{1, 128, false}, 0, at_address(64),
                OperandAccess{132, 1, false}, 0, 128, 130, 64);

            EXPECT_EQ(staging.a_width, 4);
            EXPECT_EQ(staging.b_width, 2);
        }

        TEST(Small_GemmFastFloat, ASmallItemUnrollsTheWholeTile)
        {
            EXPECT_EQ((Fast::fast_float_unroll<Dense, false, false, OperandAccess,
                                               OperandAccess>()),
                      Dense::K_TILE_K);
        }

        TEST(Small_GemmFastFloat, AWideItemUnrollsLessWithEachOperandLoadedThroughRegisters)
        {
            EXPECT_EQ((Fast::fast_float_unroll<Large, true, true, OperandAccess, OperandAccess>()),
                      Large::K_TILE_K);
            EXPECT_EQ((Fast::fast_float_unroll<Large, true, false, OperandAccess, OperandAccess>()),
                      2);
            EXPECT_EQ((Fast::fast_float_unroll<Large, false, false, OperandAccess,
                                               OperandAccess>()),
                      1);
            EXPECT_EQ((Fast::fast_float_unroll<Large, false, true, Symmetric, OperandAccess>()), 1);
        }

        TEST(Small_GemmFastFloat, FullWidthAsksTheStridedOperandsAlone)
        {
            EXPECT_TRUE((Fast::stages_full_width<OperandAccess, OperandAccess>(4, 4)));
            EXPECT_FALSE((Fast::stages_full_width<OperandAccess, OperandAccess>(4, 2)));
            EXPECT_TRUE((Fast::stages_full_width<Symmetric, OperandAccess>(1, 4)));
        }

        TEST(Small_GemmFastFloat, TheVisitorReceivesTheLayoutOfAStridedOperandOnly)
        {
            EXPECT_EQ((visited<OperandAccess, OperandAccess>(true, false)), std::pair(true, false));
            EXPECT_EQ((visited<OperandAccess, OperandAccess>(false, true)), std::pair(false, true));
            EXPECT_EQ((visited<Symmetric, OperandAccess>(true, true)), std::pair(false, true));
            EXPECT_EQ((visited<OperandAccess, Symmetric>(true, true)), std::pair(true, false));
        }
    } // namespace Test
} // namespace SushiBLAS
