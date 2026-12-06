/**************************************************************************/
/* test_triangle_store.cpp                                                */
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
 * @file test_triangle_store.cpp
 * @brief Tests that the triangle store wants the blocks that touch its triangle and writes only inside it.
 * @author Mustafa Garip
 */

#include <array>
#include <complex>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/triangle_store.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief The store of a real upper triangle of a row-major 3 x 3 C, alpha 2 and beta 3.
        using UpperStore = Kernels::SYCL::Detail::TriangleStore<double, Kernels::Unconjugated,
                                                                double, double>;

        /// @brief The addressing of a row-major 3 x 3 C.
        constexpr Kernels::OperandAccess K_ROW_MAJOR{3, 1, false};

        /// @brief Runs the triangle store over a row-major 3 x 3 C of ones.
        class Small_TriangleStore : public ::testing::Test
        {
            protected:
                /** @brief The matrix written. */
                std::array<double, 9> c{1, 1, 1, 1, 1, 1, 1, 1, 1};
        };

        /// @brief Tests that a block that crosses the diagonal is wanted.
        TEST_F(Small_TriangleStore, WantsABlockThatCrossesTheDiagonal)
        {
            const UpperStore store(true, 2.0, 3.0, K_ROW_MAJOR);

            EXPECT_TRUE(store.wants(0, 2, 0, 2));
        }

        /// @brief Tests that a block wholly below the diagonal is skipped by the upper store.
        TEST_F(Small_TriangleStore, SkipsABlockWhollyBelowTheDiagonalOfTheUpperTriangle)
        {
            const UpperStore store(true, 2.0, 3.0, K_ROW_MAJOR);

            EXPECT_FALSE(store.wants(2, 1, 0, 1));
        }

        // 2 * 4 + 3 * 1 = 11.
        TEST_F(Small_TriangleStore, WritesAlphaSumPlusBetaCInsideTheTriangle)
        {
            const UpperStore store(true, 2.0, 3.0, K_ROW_MAJOR);

            store(c.data(), 0, 1, 4.0);

            EXPECT_EQ(c[1], 11.0);
        }

        /// @brief Tests that an element outside the triangle keeps its value.
        TEST_F(Small_TriangleStore, LeavesAnElementOutsideTheTriangleUntouched)
        {
            const UpperStore store(true, 2.0, 3.0, K_ROW_MAJOR);

            store(c.data(), 1, 0, 4.0);

            EXPECT_EQ(c[3], 1.0);
        }

        /// @brief Tests that a beta of zero never reads C, so a NaN there does not reach the result.
        TEST_F(Small_TriangleStore, ABetaOfZeroIgnoresANanInC)
        {
            const UpperStore store(true, 2.0, 0.0, K_ROW_MAJOR);
            c[1] = std::numeric_limits<double>::quiet_NaN();

            store(c.data(), 0, 1, 4.0);

            EXPECT_EQ(c[1], 8.0);
        }

        // (2 + 3i) + 1 * (1 + 5i) = 3 + 8i, whose real part is 3.
        TEST(Small_TriangleStoreHermitian, AConjugatedDiagonalKeepsOnlyItsRealPart)
        {
            using Complex = std::complex<double>;
            const Kernels::SYCL::Detail::TriangleStore<Complex, Kernels::Conjugated, double, double>
                store(false, 1.0, 1.0, Kernels::OperandAccess{1, 1, false});
            std::array<Complex, 1> c{Complex(1.0, 5.0)};

            store(c.data(), 0, 0, Complex(2.0, 3.0));

            EXPECT_EQ(c[0], Complex(3.0, 0.0));
        }
    } // namespace Test
} // namespace SushiBLAS
