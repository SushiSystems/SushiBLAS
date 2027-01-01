/**************************************************************************/
/* test_mish.cpp                                                          */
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
 * @file test_mish.cpp
 * @brief Tests Mish and its slope against values of 50 digits rounded to double.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiBLAS/arithmetic/mish.hpp>
#include "tolerance.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Holds an argument and the values of the function and its slope there. */
            struct MishRow
            {
                double x;     /**< The argument. */
                double value; /**< Mish of x. */
                double slope; /**< The derivative at x. */
            };

            /** @brief Bounds the error of a handful of roundings at the magnitude of x. */
            constexpr double K_TOLERANCE = 16.0 * TestSupport::unit_roundoff<double>();

            class Small_Mish : public ::testing::TestWithParam<MishRow>
            {

            };
        } // namespace

        TEST_P(Small_Mish, TheValueAndTheSlopeAreThoseOfTheDefinition)
        {
            const MishRow& row = GetParam();

            EXPECT_NEAR(Math::mish(row.x), row.value, K_TOLERANCE * (1.0 + row.value));
            EXPECT_NEAR(Math::mish_slope(row.x), row.slope, K_TOLERANCE);
        }

        INSTANTIATE_TEST_SUITE_P(
            , Small_Mish,
            ::testing::Values(MishRow{-20.0, -4.1223072406287614006e-8, -3.9161918743489690753e-8},
                              MishRow{-3.0, -0.14564746127562458731, -0.093393114532320835573},
                              MishRow{-0.5, -0.22074377465172999682, 0.28951067791351219240},
                              MishRow{0.0, 0.0, 0.6},
                              MishRow{0.5, 0.37524521130489510482, 0.88642437535772725845},
                              MishRow{4.0, 3.9974128069762385243, 1.0044328769037500692},
                              MishRow{20.0, 19.999999999999999830, 1.0000000000000003314}));

        TEST(Small_MishRange, AnArgumentWhoseExponentialOverflowsIsReturned)
        {
            EXPECT_EQ(Math::mish(200.0f), 200.0f);
            EXPECT_EQ(Math::mish_slope(200.0f), 1.0f);
        }
    } // namespace Test
} // namespace SushiBLAS
