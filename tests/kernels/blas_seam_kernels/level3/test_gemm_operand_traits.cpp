/**************************************************************************/
/* test_gemm_operand_traits.cpp                                           */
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
 * @file test_gemm_operand_traits.cpp
 * @brief Tests that GemmOperandTraits denies every shortcut to an unknown brick and grants a strided operand what its strides allow.
 * @author Mustafa Garip
 */

#include <complex>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_operand_traits.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/operand_runs.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::GemmOperandTraits;
            using Kernels::OperandAccess;

            /** @brief Names a brick the traits know nothing of: it reads element (r, c) of a 4-column matrix. */
            struct ElementReader
            {
                /** @brief Returns the element at row r and column c of a row-major matrix of 4 columns. */
                [[nodiscard]] float at(const float* p, int64_t r, int64_t c) const noexcept
                {
                    return p[r * 4 + c];
                }
            };

            using Unknown = GemmOperandTraits<ElementReader>;
            using Strided = GemmOperandTraits<OperandAccess>;
        } // namespace

        TEST(Small_GemmOperandTraits, AnUnknownBrickIsNeverReadByVectorOrFragment)
        {
            EXPECT_FALSE(Unknown::K_VECTOR_FETCH);
            EXPECT_FALSE(Unknown::K_MATRIX_FRAGMENTS);
        }

        TEST(Small_GemmOperandTraits, OnlyAStridedOperandHoldsRunsOnTheAxisItsStridesName)
        {
            EXPECT_EQ(Unknown::K_RUNS, Kernels::OperandRuns::None);
            EXPECT_EQ(Strided::K_RUNS, Kernels::OperandRuns::EitherAxis);
        }

        TEST(Small_GemmOperandTraits, AnUnknownBrickIsContiguousNeitherAlongRowsNorColumns)
        {
            EXPECT_FALSE(Unknown::rows_contiguous(ElementReader{}));
            EXPECT_FALSE(Unknown::columns_contiguous(ElementReader{}));
        }

        TEST(Small_GemmOperandTraits, AnUnknownBrickNeverNarrowsABlockToThirtyTwoBits)
        {
            EXPECT_FALSE(Unknown::block_fits_int32(ElementReader{}, 1, 1));
        }

        TEST(Small_GemmOperandTraits, AnUnknownBrickNeverStagesByVector)
        {
            alignas(16) const float values[4] = {0.0F, 0.0F, 0.0F, 0.0F};

            EXPECT_FALSE(Unknown::stages_by_vector(values, ElementReader{}, 64));
        }

        TEST(Small_GemmOperandTraits, AnUnknownBrickLoadsAnInteriorElementThroughItsAt)
        {
            float values[16];
            for (int i = 0; i < 16; ++i)
                values[i] = static_cast<float>(i);

            // Block origin (1, 1) plus (1, 1) is element (2, 2) of 4 columns: offset 10.
            EXPECT_EQ(Unknown::load_interior(values, 1, 1, 1, 1, ElementReader{}, false), 10.0F);
        }

        TEST(Small_GemmOperandTraits, AStridedOperandIsReadByVectorAndLoadedAsFragments)
        {
            EXPECT_TRUE(Strided::K_VECTOR_FETCH);
            EXPECT_TRUE(Strided::K_MATRIX_FRAGMENTS);
        }

        TEST(Small_GemmOperandTraits, ANeighbouringColumnIsAdjacentWhenTheColumnStepIsOne)
        {
            EXPECT_TRUE(Strided::rows_contiguous(OperandAccess{4, 1, false}));
            EXPECT_FALSE(Strided::rows_contiguous(OperandAccess{1, 4, false}));
        }

        TEST(Small_GemmOperandTraits, ANeighbouringRowIsAdjacentWhenTheRowStepIsOne)
        {
            EXPECT_TRUE(Strided::columns_contiguous(OperandAccess{1, 4, false}));
            EXPECT_FALSE(Strided::columns_contiguous(OperandAccess{4, 1, false}));
        }

        TEST(Small_GemmOperandTraits, ABlockWhoseLastOffsetIsInt32MaxFitsThirtyTwoBits)
        {
            // Last offset (2 - 1) * 2^30 + 0 = 2^30.
            EXPECT_TRUE(Strided::block_fits_int32(OperandAccess{int64_t{1} << 30, 1, false}, 2, 1));
        }

        TEST(Small_GemmOperandTraits, ABlockWhoseLastOffsetPassesInt32MaxDoesNotFitThirtyTwoBits)
        {
            // Last offset (3 - 1) * 2^30 = 2^31, one past INT32_MAX.
            EXPECT_FALSE(Strided::block_fits_int32(OperandAccess{int64_t{1} << 30, 1, false}, 3, 1));
        }

        TEST(Small_GemmOperandTraits, AlignedFloatTilesWithAnAlignedBaseStageByVector)
        {
            alignas(16) const float values[8] = {};

            // A lead stride of 8 and a batch stride of 64 are multiples of the 4 float lanes.
            EXPECT_TRUE(Strided::stages_by_vector(values, OperandAccess{8, 1, false}, 64));
        }

        TEST(Small_GemmOperandTraits, AConjugatedOperandDoesNotStageByVector)
        {
            alignas(16) const float values[8] = {};

            EXPECT_FALSE(Strided::stages_by_vector(values, OperandAccess{8, 1, true}, 64));
        }

        TEST(Small_GemmOperandTraits, ABaseThatIsNotSixteenByteAlignedDoesNotStageByVector)
        {
            alignas(16) const float values[8] = {};

            // One float past a 16-byte boundary.
            EXPECT_FALSE(Strided::stages_by_vector(values + 1, OperandAccess{8, 1, false}, 64));
        }

        TEST(Small_GemmOperandTraits, ALeadStrideThatIsNotAMultipleOfTheLanesDoesNotStageByVector)
        {
            alignas(16) const float values[8] = {};

            EXPECT_FALSE(Strided::stages_by_vector(values, OperandAccess{6, 1, false}, 64));
        }

        TEST(Small_GemmOperandTraits, AnUnknownBrickStagesOneElementALoad)
        {
            alignas(16) const float values[4] = {};

            EXPECT_EQ(Unknown::vector_stage_width(values, ElementReader{}, 64, 1024), 1);
        }

        TEST(Small_GemmOperandTraits, AnAlignedFloatOperandOfWholeQuadsStagesFourFloatsALoad)
        {
            alignas(16) const float values[8] = {};

            EXPECT_EQ(Strided::vector_stage_width(values, OperandAccess{8, 1, false}, 64, 1024),
                      4);
        }

        TEST(Small_GemmOperandTraits, AnOperand722WideStagesTwoFloatsALoad)
        {
            alignas(16) const float values[8] = {};

            // 722 = 4 * 180 + 2: rows start 8 bytes apart from a 16-byte boundary.
            EXPECT_EQ(Strided::vector_stage_width(values, OperandAccess{722, 1, false}, 0, 722),
                      2);
        }

        TEST(Small_GemmOperandTraits, ABaseEightBytesPastSixteenStagesTwoFloatsALoad)
        {
            alignas(16) const float values[8] = {};

            EXPECT_EQ(Strided::vector_stage_width(values + 2, OperandAccess{8, 1, false}, 64, 1024),
                      2);
        }

        TEST(Small_GemmOperandTraits, AnOddExtentStagesOneFloatALoad)
        {
            alignas(16) const float values[8] = {};

            EXPECT_EQ(Strided::vector_stage_width(values, OperandAccess{8, 1, false}, 64, 723), 1);
        }

        TEST(Small_GemmOperandTraits, AConjugatedOperandStagesOneElementALoad)
        {
            alignas(16) const float values[8] = {};

            EXPECT_EQ(Strided::vector_stage_width(values, OperandAccess{8, 1, true}, 64, 1024), 1);
        }

        TEST(Small_GemmOperandTraits, ABatchStrideThatIsNotAMultipleOfTheLanesDoesNotStageByVector)
        {
            alignas(16) const float values[8] = {};

            EXPECT_FALSE(Strided::stages_by_vector(values, OperandAccess{8, 1, false}, 66));
        }

        TEST(Small_GemmOperandTraits, ATypeReadOneElementAtATimeDoesNotStageByVector)
        {
            alignas(16) const std::complex<double> values[4] = {};

            EXPECT_FALSE(Strided::stages_by_vector(values, OperandAccess{8, 1, false}, 64));
        }

        TEST(Small_GemmOperandTraits, AComplexFloatOperandAtAlignedStridesStagesByVector)
        {
            alignas(16) const std::complex<float> values[4] = {};

            EXPECT_TRUE(Strided::stages_by_vector(values, OperandAccess{8, 1, false}, 64));
        }

        TEST(Small_GemmOperandTraits, TheOffsetOfABlockElementIsTheSumOfItsStridedSteps)
        {
            // Row 3 * 5 + column 4 * 2 = 23, wide or narrow.
            EXPECT_EQ(Strided::block_offset(OperandAccess{5, 2, false}, 3, 4, false), 23);
            EXPECT_EQ(Strided::block_offset(OperandAccess{5, 2, false}, 3, 4, true), 23);
        }

        TEST(Small_GemmOperandTraits, AnInteriorElementIsReadFromTheOriginOfTheBlock)
        {
            float values[40];
            for (int i = 0; i < 40; ++i)
                values[i] = static_cast<float>(i);
            const OperandAccess access{5, 1, false};

            // Origin (1, 1) plus (1, 2) is element (2, 3) of 5 columns: offset 13.
            EXPECT_EQ(Strided::load_interior(values, 1, 1, 1, 2, access, false), 13.0F);
            EXPECT_EQ(Strided::load_interior(values, 1, 1, 1, 2, access, true), 13.0F);
        }

        TEST(Small_GemmOperandTraits, AConjugatedInteriorElementIsReadConjugated)
        {
            std::complex<float> values[40];
            for (int i = 0; i < 40; ++i)
                values[i] = std::complex<float>(static_cast<float>(i), 1.0F);
            const OperandAccess access{5, 1, true};

            const std::complex<float> expected(13.0F, -1.0F);

            EXPECT_EQ(Strided::load_interior(values, 1, 1, 1, 2, access, false), expected);
            EXPECT_EQ(Strided::load_interior(values, 1, 1, 1, 2, access, true), expected);
        }
    } // namespace Test
} // namespace SushiBLAS
