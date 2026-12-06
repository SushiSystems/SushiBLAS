/**************************************************************************/
/* test_log_normal_transform.cpp                                          */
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
 * @file test_log_normal_transform.cpp
 * @brief Tests that LogNormalTransform gives the exponentials of the Box-Muller values of a block, against hand-worked values.
 * @author Mustafa Garip
 */

#include <array>
#include <cmath>
#include <cstddef>

#include <gtest/gtest.h>

#include <SushiBLAS/random_kernels/sycl/log_normal_transform.hpp>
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

        TEST(Small_LogNormalTransform, ABlockOfTheZeroCounterIsTheExponentialOfTheHandWorkedNormalValues)
        {
            // The normal values of mean 0.5 and stddev 0.25 of the zero counter's words, exponentiated.
            const Random::LogNormalTransform<float> transform{0.5F, 0.25F};

            expect_within_the_rounding(transform(Random::PhiloxCounter(0, 0), 0),
                                       {1.9827433479574217, 1.388038482405189, 1.195417154817537,
                                        1.2828097206935276});
        }
    } // namespace Test
} // namespace SushiBLAS
