/**************************************************************************/
/* test_discrete_uniform_transform.cpp                                    */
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
 * @file test_discrete_uniform_transform.cpp
 * @brief Tests that DiscreteUniformTransform draws lo plus a 64-bit draw modulo the count of its range.
 * @author Mustafa Garip
 */

#include <array>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/random_kernels/sycl/discrete_uniform_transform.hpp>
#include <SushiBLAS/random_kernels/sycl/philox.hpp>
#include <SushiBLAS/random_kernels/sycl/philox_counter.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace Random = Kernels::SYCL::Random;
        } // namespace

        TEST(Small_DiscreteUniformTransform, TheZeroCounterDrawsTheHandReducedWordPairShiftedByLo)
        {
            // The words (w1, w0) of the zero counter join to 0xE169C58D6627E8D5, which is 9 modulo 11.
            const Random::DiscreteUniformTransform<int> transform{-5, 11};

            EXPECT_EQ(transform(Random::PhiloxCounter(0, 0), 0), (std::array<int, 1>{4}));
        }

        TEST(Small_DiscreteUniformTransform, ADrawIsTheDrawIndexOfTheSeedStreamAndBlockShiftedByLo)
        {
            const Random::DiscreteUniformTransform<int> transform{-5, 11};
            const int expected = -5 + static_cast<int>(Random::draw_index(7, 3, 5, 11));

            EXPECT_EQ(transform(Random::PhiloxCounter(7, 3), 5), (std::array<int, 1>{expected}));
        }

        TEST(Small_DiscreteUniformTransform, ARangeOfOneIntegerAlwaysDrawsLo)
        {
            const Random::DiscreteUniformTransform<int> transform{42, 1};

            EXPECT_EQ(transform(Random::PhiloxCounter(7, 3), 5), (std::array<int, 1>{42}));
        }
    } // namespace Test
} // namespace SushiBLAS
