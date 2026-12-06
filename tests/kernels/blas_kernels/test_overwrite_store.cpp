/**************************************************************************/
/* test_overwrite_store.cpp                                               */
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
 * @file test_overwrite_store.cpp
 * @brief Tests that OverwriteStore writes the sum at the element its access names, rounded once to the element type, and never reads the prior value.
 * @author Mustafa Garip
 */

#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

#include <SushiBLAS/blas_kernels/overwrite_store.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Complex = std::complex<double>;

            /// @brief A prior value that fails any comparison it reaches, so a read shows.
            constexpr double K_NAN = std::numeric_limits<double>::quiet_NaN();
        } // namespace

        TEST(Small_OverwriteStore, WritesTheSumOfAnIntegerElementAtTheRowAndColumnItsAccessNames)
        {
            std::vector<int> c(6, 100);
            const Kernels::OverwriteStore<int> store{Kernels::OperandAccess{3, 1, false}};

            store(c.data(), 1, 2, 7);

            EXPECT_EQ(c, (std::vector<int>{100, 100, 100, 100, 100, 7}));
        }

        TEST(Small_OverwriteStore, AColumnMajorAccessPlacesTheSameElementDownTheColumn)
        {
            std::vector<int> c(6, 100);
            const Kernels::OverwriteStore<int> store{Kernels::OperandAccess{1, 2, false}};

            store(c.data(), 1, 2, 7);

            EXPECT_EQ(c, (std::vector<int>{100, 100, 100, 100, 100, 7}));
        }

        TEST(Small_OverwriteStore, AStrideOnTheColumnPlacesAVectorElement)
        {
            std::vector<int> c(7, 100);
            const Kernels::OverwriteStore<int> store{Kernels::OperandAccess{2, 0, false}};

            store(c.data(), 3, 0, -4);

            EXPECT_EQ(c, (std::vector<int>{100, 100, 100, 100, 100, 100, -4}));
        }

        TEST(Small_OverwriteStore, NeverReadsThePriorValueSoANanIsReplaced)
        {
            std::vector<double> c(2, K_NAN);
            const Kernels::OverwriteStore<double> store{Kernels::OperandAccess{1, 0, false}};

            store(c.data(), 0, 0, 20.0);

            EXPECT_EQ(c[0], 20.0);
            EXPECT_TRUE(std::isnan(c[1]));
        }

        TEST(Small_OverwriteStore, WritesAGaussianIntegerWithoutTheConjugationOfItsAccess)
        {
            std::vector<Complex> c(2, Complex(9, 9));
            const Kernels::OverwriteStore<Complex> store{Kernels::OperandAccess{1, 0, true}};

            store(c.data(), 1, 0, Complex(3, -4));

            EXPECT_EQ(c[0], Complex(9, 9));
            EXPECT_EQ(c[1], Complex(3, -4));
        }

        TEST(Small_OverwriteStore, RoundsAHalfSumOnceFromItsFloatAccumulator)
        {
            std::vector<sycl::half> c(1, sycl::half(0.0f));
            const Kernels::OverwriteStore<sycl::half> store{Kernels::OperandAccess{1, 0, false}};

            // 2049.5 lies between the half values 2048 and 2050, nearer 2050.
            store(c.data(), 0, 0, 2049.5f);

            EXPECT_EQ(static_cast<float>(c[0]), 2050.0f);
        }

        TEST(Small_OverwriteStore, EveryBlockIsWanted)
        {
            const Kernels::OverwriteStore<int> store{Kernels::OperandAccess{1, 0, false}};

            EXPECT_TRUE(store.wants(0, 1, 0, 1));
            EXPECT_TRUE(store.wants(5, 4, 9, 3));
        }
    } // namespace Test
} // namespace SushiBLAS
