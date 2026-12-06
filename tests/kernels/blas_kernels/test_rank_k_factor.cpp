/**************************************************************************/
/* test_rank_k_factor.cpp                                                 */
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
 * @file test_rank_k_factor.cpp
 * @brief Tests that second_factor transposes op(Y) and conjugates it once more under Conjugated.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

#include <SushiBLAS/blas_kernels/rank_k_factor.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief Tests that the second factor swaps the row and the column step.
        TEST(Small_RankKFactor, TheSecondFactorSwapsTheSteps)
        {
            const Kernels::OperandAccess second =
                Kernels::second_factor<Kernels::Unconjugated>(Kernels::OperandAccess{5, 1, false});

            EXPECT_EQ(second.row, 1);
            EXPECT_EQ(second.col, 5);
        }

        /// @brief Tests that an unconjugated policy keeps the conjugation of op(Y).
        TEST(Small_RankKFactor, AnUnconjugatedPolicyKeepsTheConjugationOfTheOperand)
        {
            EXPECT_TRUE(Kernels::second_factor<Kernels::Unconjugated>(
                            Kernels::OperandAccess{5, 1, true})
                            .conjugated);
        }

        /// @brief Tests that a conjugated policy conjugates an unconjugated op(Y).
        TEST(Small_RankKFactor, AConjugatedPolicyConjugatesAPlainOperand)
        {
            EXPECT_TRUE(Kernels::second_factor<Kernels::Conjugated>(
                            Kernels::OperandAccess{5, 1, false})
                            .conjugated);
        }

        /// @brief Tests that a conjugated policy undoes the conjugation of a conjugate-transposed op(Y).
        TEST(Small_RankKFactor, AConjugatedPolicyUndoesAConjugateTranspose)
        {
            EXPECT_FALSE(Kernels::second_factor<Kernels::Conjugated>(
                             Kernels::OperandAccess{1, 5, true})
                             .conjugated);
        }
    } // namespace Test
} // namespace SushiBLAS
