/**************************************************************************/
/* test_blend_store.cpp                                                   */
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
 * @file test_blend_store.cpp
 * @brief Tests that BlendStore writes alpha * sum + beta * c at the element its access names.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

#include <SushiBLAS/blas_kernels/blend_store.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_BlendStore, WritesTheScaledSumPlusTheScaledElement)
        {
            std::vector<double> c = {5.0, 7.0};
            const Kernels::BlendStore<double> store{2.0, 3.0, Kernels::OperandAccess{1, 0, false}};

            store(c.data(), 1, 0, 10.0);

            EXPECT_EQ(c, (std::vector<double>{5.0, 41.0}));
        }

        TEST(Small_BlendStore, ABetaOfZeroNeverReadsTheElement)
        {
            std::vector<double> c = {std::numeric_limits<double>::quiet_NaN()};
            const Kernels::BlendStore<double> store{2.0, 0.0, Kernels::OperandAccess{1, 0, false}};

            store(c.data(), 0, 0, 10.0);

            EXPECT_EQ(c[0], 20.0);
        }

        TEST(Small_BlendStore, TheAccessPicksTheElementOfARowAndAColumn)
        {
            std::vector<double> c(6, 0.0);
            const Kernels::BlendStore<double> store{1.0, 0.0, Kernels::OperandAccess{3, 1, false}};

            store(c.data(), 1, 2, 4.0);

            EXPECT_EQ(c, (std::vector<double>{0, 0, 0, 0, 0, 4}));
        }

        TEST(Small_BlendStore, EveryBlockIsWanted)
        {
            const Kernels::BlendStore<double> store{1.0, 0.0, Kernels::OperandAccess{1, 0, false}};

            EXPECT_TRUE(store.wants(0, 1, 0, 1));
            EXPECT_TRUE(store.wants(5, 4, 9, 3));
        }
    } // namespace Test
} // namespace SushiBLAS
