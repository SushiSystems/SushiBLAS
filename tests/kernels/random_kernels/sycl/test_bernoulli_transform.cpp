/**************************************************************************/
/* test_bernoulli_transform.cpp                                           */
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
 * @file test_bernoulli_transform.cpp
 * @brief Tests that BernoulliTransform draws a one exactly where the unit value of a word is below p.
 * @author Mustafa Garip
 */

#include <array>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/random_kernels/sycl/bernoulli_transform.hpp>
#include <SushiBLAS/random_kernels/sycl/philox_counter.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace Random = Kernels::SYCL::Random;

            /// @brief The seed of the counter; with stream 0 and block 0 its words are the known answer of the zero counter.
            constexpr uint64_t K_ZERO = 0;

            /** @brief Returns the four draws of a transform of probability p on block 0 of the zero counter. */
            [[nodiscard]] std::array<float, 4> draw(float p)
            {
                return Random::BernoulliTransform<float>{p}(Random::PhiloxCounter(K_ZERO, K_ZERO), 0);
            }
        } // namespace

        // The zero counter's words give the unit values 0.39904642, 0.88052016, 0.73571277, 0.60548180.

        TEST(Small_BernoulliTransform, AOneFallsWhereTheUnitValueIsBelowP)
        {
            // Below 0.7: the first and the last value.
            EXPECT_EQ(draw(0.7F), (std::array<float, 4>{1.0F, 0.0F, 0.0F, 1.0F}));
        }

        TEST(Small_BernoulliTransform, AUnitValueEqualToPIsAZero)
        {
            // 0.3990464210510254 is the first unit value exactly, so it is not below itself.
            EXPECT_EQ(draw(0.3990464210510254F), (std::array<float, 4>{0.0F, 0.0F, 0.0F, 0.0F}));
        }

        TEST(Small_BernoulliTransform, AProbabilityOfZeroDrawsOnlyZeros)
        {
            EXPECT_EQ(draw(0.0F), (std::array<float, 4>{0.0F, 0.0F, 0.0F, 0.0F}));
        }

        TEST(Small_BernoulliTransform, AProbabilityOfOneDrawsOnlyOnes)
        {
            EXPECT_EQ(draw(1.0F), (std::array<float, 4>{1.0F, 1.0F, 1.0F, 1.0F}));
        }
    } // namespace Test
} // namespace SushiBLAS
