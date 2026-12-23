/**************************************************************************/
/* test_describe_operand_strides.cpp                                      */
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
 * @file test_describe_operand_strides.cpp
 * @brief Tests what describe_operand_strides tells the product chooser of an operand with no address.
 * @author Mustafa Garip
 */

#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/describe_operand_strides.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::describe_operand_strides;
            using Kernels::OperandAccess;
            using Kernels::OperandTraits;

            /// @brief A row-major operand whose rows are 24 elements apart, three runs of eight.
            constexpr OperandAccess K_ROW_MAJOR{24, 1, false};

            /** @brief Names a brick the traits know nothing of. */
            struct ElementBrick
            {
                /** @brief Returns element (r, c). */
                template<typename T>
                [[nodiscard]] T at(const T* p, int64_t r, int64_t c) const noexcept
                {
                    return p[r + c];
                }
            };
        } // namespace

        TEST(Small_DescribeOperandStrides, AStridedOperandStatesItsLeadItsOrderAndItsVectorLoads)
        {
            const OperandTraits traits = describe_operand_strides(K_ROW_MAJOR, 0);

            EXPECT_EQ(traits.lead, 24);
            EXPECT_TRUE(traits.rows_contiguous);
            EXPECT_TRUE(traits.vector_fetch);
        }

        TEST(Small_DescribeOperandStrides, ALeadOfWholeRunsOfEightLoadsFragments)
        {
            EXPECT_TRUE(describe_operand_strides(K_ROW_MAJOR, 0).matrix_fragments);
        }

        TEST(Small_DescribeOperandStrides, ALeadThatBreaksARunOfEightLoadsNoFragments)
        {
            const OperandAccess broken{25, 1, false};

            EXPECT_FALSE(describe_operand_strides(broken, 0).matrix_fragments);
        }

        TEST(Small_DescribeOperandStrides, ABatchStrideThatBreaksARunOfEightLoadsNoFragments)
        {
            EXPECT_FALSE(describe_operand_strides(K_ROW_MAJOR, 24 * 24 + 4).matrix_fragments);
        }

        TEST(Small_DescribeOperandStrides, AnElementBrickStatesNoLeadAndNoFastLoad)
        {
            const OperandTraits traits = describe_operand_strides(ElementBrick{}, 0);

            EXPECT_EQ(traits.lead, 0);
            EXPECT_FALSE(traits.rows_contiguous);
            EXPECT_FALSE(traits.vector_fetch);
            EXPECT_FALSE(traits.matrix_fragments);
        }
    } // namespace Test
} // namespace SushiBLAS
