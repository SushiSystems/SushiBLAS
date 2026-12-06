/**************************************************************************/
/* test_constant_transform.cpp                                            */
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
 * @file test_constant_transform.cpp
 * @brief Tests that ConstantTransform yields its one value for every block of every counter.
 * @author Mustafa Garip
 */

#include <array>

#include <gtest/gtest.h>

#include <SushiBLAS/random_kernels/sycl/constant_transform.hpp>
#include <SushiBLAS/random_kernels/sycl/philox_counter.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace Random = Kernels::SYCL::Random;
        } // namespace

        TEST(Small_ConstantTransform, ABlockHoldsTheOneValue)
        {
            const Random::ConstantTransform<float> transform{3.5F};

            EXPECT_EQ(transform(Random::PhiloxCounter(0, 0), 0), (std::array<float, 1>{3.5F}));
        }

        TEST(Small_ConstantTransform, TheValueDoesNotDependOnTheCounterOrTheBlock)
        {
            const Random::ConstantTransform<float> transform{3.5F};

            EXPECT_EQ(transform(Random::PhiloxCounter(9, 4), 77), (std::array<float, 1>{3.5F}));
        }
    } // namespace Test
} // namespace SushiBLAS
