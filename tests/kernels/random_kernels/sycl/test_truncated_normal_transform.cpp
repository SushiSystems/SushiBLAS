/**************************************************************************/
/* test_truncated_normal_transform.cpp                                    */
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
 * @file test_truncated_normal_transform.cpp
 * @brief Tests that TruncatedNormalTransform gives mean plus scale times the truncated standard normal draw, inside the interval the bounds map to.
 * @author Mustafa Garip
 */

#include <array>
#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/random_kernels/sycl/philox_counter.hpp>
#include <SushiBLAS/random_kernels/sycl/truncated_normal.hpp>
#include <SushiBLAS/random_kernels/sycl/truncated_normal_transform.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace Random = Kernels::SYCL::Random;

            /// @brief The seed of the counter below.
            constexpr uint64_t K_SEED = 7;

            /// @brief The stream of the counter below.
            constexpr uint64_t K_STREAM = 3;

            /// @brief The block the draws are taken from.
            constexpr uint64_t K_BLOCK = 5;
        } // namespace

        TEST(Small_TruncatedNormalTransform, EachValueIsTheMeanPlusTheScaleTimesTheStandardDraw)
        {
            const Random::TruncatedNormalTransform<float> transform{10.0F, -2.0F, -1.0F, 0.5F};
            const Random::DrawBlock<float> z =
                Random::draw_truncated_standard_normal<float>(K_SEED, K_STREAM, K_BLOCK, -1.0F, 0.5F);

            const Random::DrawBlock<float> values =
                transform(Random::PhiloxCounter(K_SEED, K_STREAM), K_BLOCK);

            EXPECT_EQ(values, (Random::DrawBlock<float>{10.0F + -2.0F * z[0], 10.0F + -2.0F * z[1],
                                                        10.0F + -2.0F * z[2], 10.0F + -2.0F * z[3]}));
        }

        TEST(Small_TruncatedNormalTransform, AMirroredIntervalLiesBetweenMeanMinusScaleTimesZHiAndMeanMinusScaleTimesZLo)
        {
            // Mean 10, scale -2 and z in [-1, 0.5] confine every value to [10 - 2 * 0.5, 10 + 2 * 1] = [9, 12].
            const Random::TruncatedNormalTransform<float> transform{10.0F, -2.0F, -1.0F, 0.5F};

            const Random::DrawBlock<float> values =
                transform(Random::PhiloxCounter(K_SEED, K_STREAM), K_BLOCK);

            EXPECT_GE(values[0], 9.0F);
            EXPECT_LE(values[0], 12.0F);
            EXPECT_GE(values[1], 9.0F);
            EXPECT_LE(values[1], 12.0F);
            EXPECT_GE(values[2], 9.0F);
            EXPECT_LE(values[2], 12.0F);
            EXPECT_GE(values[3], 9.0F);
            EXPECT_LE(values[3], 12.0F);
        }
    } // namespace Test
} // namespace SushiBLAS
