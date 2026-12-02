/**************************************************************************/
/* test_narrow.cpp                                                        */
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
 * @file test_narrow.cpp
 * @brief Tests that narrow rounds a host value to HALF to nearest even, subnormals included.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <limits>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/narrow.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns the bits of narrow<sycl::half>(value). */
            std::uint16_t half_bits_of(double value)
            {
                return sycl::bit_cast<std::uint16_t>(Kernels::narrow<sycl::half>(value));
            }
        } // namespace

        TEST(Small_Narrow, ASubnormalRoundsToTheNearestUnitOf2ToTheMinus24)
        {
            EXPECT_EQ(half_bits_of(0x1p-24 * 2.6), 0x0003);
            EXPECT_EQ(half_bits_of(0x1p-24 * 2.4), 0x0002);
            EXPECT_EQ(half_bits_of(-0x1p-24 * 2.6), 0x8003);
        }

        TEST(Small_Narrow, ATieRoundsToTheEvenNeighbour)
        {
            EXPECT_EQ(half_bits_of(0x1p-24 * 2.5), 0x0002);
            EXPECT_EQ(half_bits_of(0x1p-24 * 3.5), 0x0004);
            EXPECT_EQ(half_bits_of(1.0 + 0x1p-11), 0x3C00);
            EXPECT_EQ(half_bits_of(1.0 + 3 * 0x1p-11), 0x3C02);
        }

        TEST(Small_Narrow, TheLowestNormalExponentKeepsItsMantissa)
        {
            // Between 2^-14 and 2^-13 the step is 2^-24, as for a subnormal.
            EXPECT_EQ(half_bits_of(0x1p-14 + 0x1p-24 * 3.4), 0x0403);
            EXPECT_EQ(half_bits_of(0x1p-14 - 0x1p-26), 0x0400);
        }

        TEST(Small_Narrow, AMantissaCarryReachesTheNextExponent)
        {
            EXPECT_EQ(half_bits_of(2.0 - 0x1p-13), 0x4000);
            EXPECT_EQ(half_bits_of(65504.0), 0x7BFF);
        }

        TEST(Small_Narrow, PastTheLargestHalfIsInfinityAndNaNStaysNaN)
        {
            EXPECT_EQ(half_bits_of(65520.0), 0x7C00);
            EXPECT_EQ(half_bits_of(-1e9), 0xFC00);
            EXPECT_EQ(half_bits_of(std::numeric_limits<double>::quiet_NaN()) & 0x7C00, 0x7C00);
            EXPECT_NE(half_bits_of(std::numeric_limits<double>::quiet_NaN()) & 0x03FF, 0);
        }

        TEST(Small_Narrow, AnyOtherTypeIsAPlainConversion)
        {
            EXPECT_EQ(Kernels::narrow<float>(1.25), 1.25f);
            EXPECT_EQ(Kernels::narrow<int>(3.0), 3);
        }
    } // namespace Test
} // namespace SushiBLAS
