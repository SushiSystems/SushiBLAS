/**************************************************************************/
/* test_poisson_transform.cpp                                             */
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
 * @file test_poisson_transform.cpp
 * @brief Tests that PoissonTransform yields the draw of its element on either side of the PTRS threshold.
 * @author Mustafa Garip
 */

#include <array>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/random_kernels/reference/poisson_params.hpp>
#include <SushiBLAS/random_kernels/sycl/philox_counter.hpp>
#include <SushiBLAS/random_kernels/sycl/poisson.hpp>
#include <SushiBLAS/random_kernels/sycl/poisson_transform.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace Random = Kernels::SYCL::Random;
            namespace Params = Kernels::Reference::Random;

            /// @brief The seed of the counter below.
            constexpr uint64_t K_SEED = 7;

            /// @brief The stream of the counter below.
            constexpr uint64_t K_STREAM = 3;

            /// @brief The element, which is the block index of the transform.
            constexpr uint64_t K_ELEMENT = 5;
        } // namespace

        TEST(Small_PoissonTransform, ALambdaBelowTheThresholdYieldsTheKnuthDrawOfTheElement)
        {
            const Params::PoissonParams params = Params::make_poisson_params(3.0);
            const Random::PoissonTransform<float> transform{params};
            const float expected =
                static_cast<float>(Random::poisson_knuth(K_SEED, K_STREAM, K_ELEMENT, params));

            EXPECT_EQ(transform(Random::PhiloxCounter(K_SEED, K_STREAM), K_ELEMENT),
                      (std::array<float, 1>{expected}));
        }

        TEST(Small_PoissonTransform, ALambdaAtTheThresholdYieldsThePtrsDrawOfTheElement)
        {
            const Params::PoissonParams params = Params::make_poisson_params(10.0);
            const Random::PoissonTransform<float> transform{params};
            const float expected =
                static_cast<float>(Random::poisson_ptrs(K_SEED, K_STREAM, K_ELEMENT, params));

            EXPECT_EQ(transform(Random::PhiloxCounter(K_SEED, K_STREAM), K_ELEMENT),
                      (std::array<float, 1>{expected}));
        }

        TEST(Small_PoissonTransform, TheDrawIsAWholeNonNegativeCount)
        {
            const Random::PoissonTransform<float> transform{Params::make_poisson_params(25.0)};

            const float count = transform(Random::PhiloxCounter(K_SEED, K_STREAM), K_ELEMENT)[0];

            EXPECT_GE(count, 0.0F);
            EXPECT_EQ(count, static_cast<float>(static_cast<int64_t>(count)));
        }
    } // namespace Test
} // namespace SushiBLAS
