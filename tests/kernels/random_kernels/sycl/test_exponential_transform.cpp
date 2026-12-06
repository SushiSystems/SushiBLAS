/**************************************************************************/
/* test_exponential_transform.cpp                                         */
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
 * @file test_exponential_transform.cpp
 * @brief Tests that ExponentialTransform inverts the exponential distribution function on the unit values of a block.
 * @author Mustafa Garip
 */

#include <array>
#include <cmath>
#include <cstddef>

#include <gtest/gtest.h>

#include <SushiBLAS/random_kernels/sycl/exponential_transform.hpp>
#include <SushiBLAS/random_kernels/sycl/philox_counter.hpp>
#include "tolerance.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace Random = Kernels::SYCL::Random;

            /// @brief The rounded operations on the longest path of a value: the unit value, the transcendental functions and the scaling.
            constexpr std::size_t K_ROUNDED_OPERATIONS = 16;

            /** @brief Expects each value to lie within the rounding of the operations that made it of its hand-worked value. */
            void expect_within_the_rounding(const std::array<float, 4>& values,
                                            const std::array<double, 4>& expected)
            {
                for (std::size_t k = 0; k < 4; ++k)
                {
                    const double bound = static_cast<double>(K_ROUNDED_OPERATIONS) *
                                         TestSupport::unit_roundoff<float>() *
                                         (1.0 + std::fabs(expected[k]));
                    EXPECT_TRUE(TestSupport::is_within(
                        TestSupport::measure_error(values[k], expected[k], bound)))
                        << "element " << k;
                }
            }
        } // namespace

        TEST(Small_ExponentialTransform, ABlockOfTheZeroCounterIsMinusBetaTimesTheLogOfOneMinusTheUnitValue)
        {
            // Unit values 0.39904642, 0.88052016, 0.73571277, 0.60548180 of the zero counter's words.
            const Random::ExponentialTransform<float> transform{2.0F};

            expect_within_the_rounding(transform(Random::PhiloxCounter(0, 0), 0),
                                       {1.0184751742312679, 4.249215332679523, 2.661437524321437,
                                        1.8601800281496168});
        }
    } // namespace Test
} // namespace SushiBLAS
