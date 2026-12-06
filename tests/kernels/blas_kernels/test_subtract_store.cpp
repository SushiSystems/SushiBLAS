/**************************************************************************/
/* test_subtract_store.cpp                                                */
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
 * @file test_subtract_store.cpp
 * @brief Tests that SubtractStore writes the prior value less the sum at the element its access names, the prior widened to the accumulator and the result rounded once.
 * @author Mustafa Garip
 */

#include <complex>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

#include <SushiBLAS/blas_kernels/subtract_store.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Complex = std::complex<double>;
        } // namespace

        TEST(Small_SubtractStore, WritesThePriorIntegerLessTheSumAtTheNamedElement)
        {
            std::vector<int> c = {10, 20, 30, 40, 50, 60};
            const Kernels::SubtractStore<int> store{Kernels::OperandAccess{3, 1, false}};

            store(c.data(), 1, 2, 7);

            EXPECT_EQ(c, (std::vector<int>{10, 20, 30, 40, 50, 53}));
        }

        TEST(Small_SubtractStore, AColumnMajorAccessPlacesTheSameElementDownTheColumn)
        {
            std::vector<int> c = {10, 20, 30, 40, 50, 60};
            const Kernels::SubtractStore<int> store{Kernels::OperandAccess{1, 2, false}};

            store(c.data(), 0, 1, 7);

            EXPECT_EQ(c, (std::vector<int>{10, 20, 23, 40, 50, 60}));
        }

        TEST(Small_SubtractStore, ASumLargerThanThePriorGivesANegativeElement)
        {
            std::vector<int> c = {5};
            const Kernels::SubtractStore<int> store{Kernels::OperandAccess{1, 0, false}};

            store(c.data(), 0, 0, 12);

            EXPECT_EQ(c[0], -7);
        }

        TEST(Small_SubtractStore, SubtractsAGaussianIntegerFromTheElementAndNotItsConjugate)
        {
            std::vector<Complex> c = {Complex(5, 6)};
            const Kernels::SubtractStore<Complex> store{Kernels::OperandAccess{1, 0, true}};

            store(c.data(), 0, 0, Complex(2, 9));

            EXPECT_EQ(c[0], Complex(3, -3));
        }

        TEST(Small_SubtractStore, RoundsAHalfResultOnceFromTheFloatDifference)
        {
            std::vector<sycl::half> c(1, sycl::half(2048.0f));
            const Kernels::SubtractStore<sycl::half> store{Kernels::OperandAccess{1, 0, false}};

            // 2048 - 1.25 = 2046.75, between the half values 2046 and 2047, nearer 2047.
            store(c.data(), 0, 0, 1.25f);

            EXPECT_EQ(static_cast<float>(c[0]), 2047.0f);
        }

        TEST(Small_SubtractStore, EveryBlockIsWanted)
        {
            const Kernels::SubtractStore<int> store{Kernels::OperandAccess{1, 0, false}};

            EXPECT_TRUE(store.wants(0, 1, 0, 1));
            EXPECT_TRUE(store.wants(5, 4, 9, 3));
        }
    } // namespace Test
} // namespace SushiBLAS
