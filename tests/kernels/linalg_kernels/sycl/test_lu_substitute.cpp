/**************************************************************************/
/* test_lu_substitute.cpp                                                 */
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
 * @file test_lu_substitute.cpp
 * @brief Tests the SYCL LU sweep and the two diagonal steps it ends a row with, against hand values.
 * @author Mustafa Garip
 */

#include <vector>
#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/linalg_kernels/sycl/lu_substitute.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace LuDiagonal = Kernels::SYCL::LuDiagonal;

        /** @brief Tests that Divide ends a row with `x / d`: 49 / 49 is 1. */
        TEST(Small_LuSubstitute, DivideEndsARowWithTheQuotient)
        {
            const double lu[] = {49.0};
            const std::uint32_t pivots[] = {0};
            double x[] = {49.0};

            Kernels::SYCL::lu_substitute<LuDiagonal::Divide>(lu, pivots, x, 1, 1);

            EXPECT_EQ(x[0], 1.0);
        }

        /** @brief Tests that MultiplyByReciprocal ends a row with `x * (1 / d)`: 49 * (1 / 49) rounds below 1. */
        TEST(Small_LuSubstitute, MultiplyByReciprocalEndsARowWithTheRoundedReciprocal)
        {
            const double lu[] = {49.0};
            const std::uint32_t pivots[] = {0};
            double x[] = {49.0};
            const double inverse = 1.0 / 49.0;

            Kernels::SYCL::lu_substitute<LuDiagonal::MultiplyByReciprocal>(lu, pivots, x, 1, 1);

            EXPECT_EQ(x[0], 49.0 * inverse);
            EXPECT_NE(x[0], 1.0);
        }

        /**
         * @brief Tests that a swapped 2 x 2 system solves to small integers in a strided column:
         *        P A = [[2, 1], [1, 1]] factors to L = [[1, 0], [0.5, 1]], U = [[2, 1], [0, 0.5]].
         */
        TEST(Small_LuSubstitute, ASwappedSystemSolvesInAStridedColumn)
        {
            const double lu[] = {2.0, 1.0, 0.5, 0.5};
            const std::uint32_t pivots[] = {1, 1};
            // A = [[1, 1], [2, 1]] and x = (3, 4) give b = (7, 10), stored at stride 2.
            std::vector<double> column = {7.0, -1.0, 10.0, -1.0};

            Kernels::SYCL::lu_substitute<LuDiagonal::Divide>(lu, pivots, column.data(), 2, 2);

            EXPECT_EQ(column, (std::vector<double>{3.0, -1.0, 4.0, -1.0}));
        }
    } // namespace Test
} // namespace SushiBLAS
