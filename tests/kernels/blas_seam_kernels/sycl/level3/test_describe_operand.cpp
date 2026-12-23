/**************************************************************************/
/* test_describe_operand.cpp                                              */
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
 * @file test_describe_operand.cpp
 * @brief Tests what describe_operand tells the product chooser of strided operands and of a brick.
 * @author Mustafa Garip
 */

#include <cstdint>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/describe_operand.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::OperandAccess;
            using Kernels::OperandTraits;

            /// @brief A row-major operand of 24 columns, three 16-byte runs of halves.
            constexpr OperandAccess K_ROW_MAJOR{24, 1, false};

            /// @brief The access of the same matrix transposed.
            constexpr OperandAccess K_TRANSPOSED{1, 24, false};

            /** @brief Reads an operand by element, a brick GemmOperandTraits does not know. */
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

        TEST(Small_DescribeOperand, ARowMajorOperandHasContiguousRowsAndItsLead)
        {
            const float element = 0.0f;

            const OperandTraits traits = Kernels::SYCL::describe_operand(&element, K_ROW_MAJOR, 0);

            EXPECT_TRUE(traits.rows_contiguous);
            EXPECT_TRUE(traits.vector_fetch);
            EXPECT_EQ(traits.lead, 24);
        }

        TEST(Small_DescribeOperand, ATransposedOperandHasNoContiguousRowsAndTheSameLead)
        {
            const float element = 0.0f;

            const OperandTraits traits = Kernels::SYCL::describe_operand(&element, K_TRANSPOSED, 0);

            EXPECT_FALSE(traits.rows_contiguous);
            EXPECT_EQ(traits.lead, 24);
        }

        TEST(Small_DescribeOperand, AHalfOperandOnA16ByteStartLoadsFragments)
        {
            alignas(16) const sycl::half elements[2] = {};

            EXPECT_TRUE(
                Kernels::SYCL::describe_operand(elements, K_ROW_MAJOR, 0).matrix_fragments);
        }

        TEST(Small_DescribeOperand, AHalfOperandOffA16ByteStartLoadsNoFragments)
        {
            alignas(16) const sycl::half elements[2] = {};

            EXPECT_FALSE(
                Kernels::SYCL::describe_operand(elements + 1, K_ROW_MAJOR, 0).matrix_fragments);
        }

        TEST(Small_DescribeOperand, AFloatOperandLoadsNoFragments)
        {
            alignas(16) const float elements[4] = {};

            EXPECT_FALSE(
                Kernels::SYCL::describe_operand(elements, K_ROW_MAJOR, 0).matrix_fragments);
        }

        TEST(Small_DescribeOperand, AnElementBrickHasNoLeadAndNoFastLoad)
        {
            alignas(16) const sycl::half elements[2] = {};

            const OperandTraits traits =
                Kernels::SYCL::describe_operand(elements, ElementBrick{}, 0);

            EXPECT_FALSE(traits.rows_contiguous);
            EXPECT_FALSE(traits.vector_fetch);
            EXPECT_FALSE(traits.matrix_fragments);
            EXPECT_EQ(traits.lead, 0);
        }
    } // namespace Test
} // namespace SushiBLAS
