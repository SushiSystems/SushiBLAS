/**************************************************************************/
/* test_uniform_transform.cpp                                             */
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
 * @file test_uniform_transform.cpp
 * @brief Tests that UniformTransform maps the words of a counter block to hand-worked values of [lo, hi).
 * @author Mustafa Garip
 */

#include <array>
#include <cstdint>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/random_kernels/sycl/philox.hpp>
#include <SushiBLAS/random_kernels/sycl/philox_counter.hpp>
#include <SushiBLAS/random_kernels/sycl/uniform_transform.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace Random = Kernels::SYCL::Random;

            /// @brief The seed of the counter; with stream 0 and block 0 its words are the known answer of the zero counter.
            constexpr uint64_t K_ZERO = 0;
        } // namespace

        TEST(Small_UniformTransform, TheUnitHalvesOfTheLargestWordsLieBelowOne)
        {
            const std::array<std::uint32_t, 4> words{0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU, 0U};

            const std::array<sycl::half, 4> units = Random::uniform01_block<sycl::half>(words);

            // The top 11 bits, 2047, over 2048.
            const sycl::half largest(2047.0F / 2048.0F);
            EXPECT_EQ(units, (std::array<sycl::half, 4>{largest, largest, largest, sycl::half(0.0F)}));
        }

        TEST(Small_UniformTransform, AFloatBlockOfTheZeroCounterIsTheHandScaledWords)
        {
            // Unit values (w >> 8) / 2^24 of the zero counter's words; times 8, minus 2 is exact in a float.
            const Random::UniformTransform<float> transform{-2.0F, 6.0F};

            const std::array<float, 4> values = transform(Random::PhiloxCounter(K_ZERO, K_ZERO), 0);

            EXPECT_EQ(values, (std::array<float, 4>{1.1923713684082031F, 5.044161319732666F,
                                                    3.885702133178711F, 2.8438544273376465F}));
        }

        TEST(Small_UniformTransform, ADoubleBlockOfTheZeroCounterIsTheHandScaledWordPairs)
        {
            // The word pairs (w1, w0) and (w3, w2) give the unit values 0.88052019788861 and 0.60548185387992.
            const Random::UniformTransform<double> transform{10.0, 14.0};

            const std::array<double, 2> values = transform(Random::PhiloxCounter(K_ZERO, K_ZERO), 0);

            EXPECT_DOUBLE_EQ(values[0], 13.522080791554457);
            EXPECT_DOUBLE_EQ(values[1], 12.421927415519685);
        }

        TEST(Small_UniformTransform, TheBlockIndexSelectsTheWordsOfThatBlock)
        {
            const Random::PhiloxCounter counter(7, 3);
            const Random::UniformTransform<float> transform{-2.0F, 6.0F};

            EXPECT_EQ(transform(counter, 5),
                      Random::uniform_from_words<float>(Random::philox_block(7, 3, 5), -2.0F, 6.0F));
        }
    } // namespace Test
} // namespace SushiBLAS
