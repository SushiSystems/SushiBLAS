/**************************************************************************/
/* test_gathered_operand_traits.cpp                                       */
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
 * @file test_gathered_operand_traits.cpp
 * @brief Tests that a gathered brick states the axis of its runs and is staged four elements a load
 *        only where its runs are whole, aligned and divide the extent.
 * @author Mustafa Garip
 */

#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/level3/gathered_operand_traits.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/operand_runs.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::OperandRuns;

            /** @brief Names a brick that only states how wide its runs are. */
            struct RunBrick
            {
                /** @brief Returns whether runs of @p width elements are whole. */
                [[nodiscard]] constexpr bool holds_whole_runs(int64_t width) const noexcept
                {
                    return run % width == 0;
                }

                int64_t run = 8; /**< Elements of the widest whole run. */
            };

            using AlongRows = Kernels::GatheredOperandTraits<RunBrick, OperandRuns::AlongRows>;
            using AlongColumns =
                Kernels::GatheredOperandTraits<RunBrick, OperandRuns::AlongColumns>;

            /// @brief Eight floats from a 16-byte boundary on.
            alignas(16) constexpr float K_VALUES[8] = {};
        } // namespace

        TEST(Small_GatheredOperandTraits, TheNamedAxisHoldsTheRuns)
        {
            EXPECT_EQ(AlongRows::K_RUNS, OperandRuns::AlongRows);
            EXPECT_TRUE(AlongRows::rows_contiguous(RunBrick{}));
            EXPECT_FALSE(AlongRows::columns_contiguous(RunBrick{}));
            EXPECT_FALSE(AlongColumns::rows_contiguous(RunBrick{}));
            EXPECT_TRUE(AlongColumns::columns_contiguous(RunBrick{}));
        }

        TEST(Small_GatheredOperandTraits, TheMatrixUnitsLoadRunsOfEightThatABatchKeepsWhole)
        {
            EXPECT_TRUE(AlongRows::matrix_fragments_fit(RunBrick{8}, 0));
            EXPECT_TRUE(AlongRows::matrix_fragments_fit(RunBrick{8}, 24));
            EXPECT_FALSE(AlongRows::matrix_fragments_fit(RunBrick{4}, 0));
            EXPECT_FALSE(AlongRows::matrix_fragments_fit(RunBrick{8}, 20));
        }

        TEST(Small_GatheredOperandTraits, WholeAlignedRunsThatDivideTheExtentAreReadByFour)
        {
            EXPECT_EQ(AlongRows::vector_stage_width(K_VALUES, RunBrick{}, 0, 144), 4);
        }

        TEST(Small_GatheredOperandTraits, ABrokenRunIsReadElementByElement)
        {
            EXPECT_EQ(AlongRows::vector_stage_width(K_VALUES, RunBrick{1}, 0, 144), 1);
        }

        TEST(Small_GatheredOperandTraits, AnExtentThatCutsARunIsReadElementByElement)
        {
            EXPECT_EQ(AlongRows::vector_stage_width(K_VALUES, RunBrick{}, 0, 146), 1);
        }

        TEST(Small_GatheredOperandTraits, ABaseOffASixteenByteBoundaryIsReadElementByElement)
        {
            EXPECT_EQ(AlongRows::vector_stage_width(K_VALUES + 1, RunBrick{}, 0, 144), 1);
        }

        TEST(Small_GatheredOperandTraits, ABatchThatShiftsTheRunsIsReadElementByElement)
        {
            EXPECT_EQ(AlongRows::vector_stage_width(K_VALUES, RunBrick{}, 6, 144), 1);
        }
    } // namespace Test
} // namespace SushiBLAS
