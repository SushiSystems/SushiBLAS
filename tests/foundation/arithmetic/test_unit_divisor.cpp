/**************************************************************************/
/* test_unit_divisor.cpp                                                  */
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
 * @file test_unit_divisor.cpp
 * @brief Tests that UnitDivisor returns every value as it came.
 * @author Mustafa Garip
 */

#include <cmath>
#include <complex>
#include <limits>

#include <gtest/gtest.h>

#include <SushiBLAS/arithmetic/unit_divisor.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief Tests that a negative zero keeps its sign.
        TEST(Small_UnitDivisor, ANegativeZeroKeepsItsSign)
        {
            EXPECT_TRUE(std::signbit(Kernels::UnitDivisor<double>().refined(-0.0)));
        }

        /// @brief Tests that a complex infinity stays free of NaN, which a division by one adds.
        TEST(Small_UnitDivisor, AComplexInfinityKeepsItsParts)
        {
            using Complex = std::complex<float>;
            const Complex value(std::numeric_limits<float>::infinity(), 2.0F);

            EXPECT_EQ(Kernels::UnitDivisor<Complex>().quotient(value), value);
        }
    } // namespace Test
} // namespace SushiBLAS
