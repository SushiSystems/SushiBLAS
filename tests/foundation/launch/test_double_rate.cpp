/**************************************************************************/
/* test_double_rate.cpp                                                   */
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
 * @file test_double_rate.cpp
 * @brief Tests that has_fast_doubles tells a compute card from a consumer one.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiBLAS/launch/double_rate.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief Tests that GA100, at one FLOAT64 for two FLOAT32 operations, is fast.
        TEST(Small_DoubleRate, AComputeAmpereIsFast)
        {
            EXPECT_TRUE(Device::has_fast_doubles(Device::Architecture::NvidiaSm80));
        }

        /// @brief Tests that GA10x, at one FLOAT64 for sixty-four FLOAT32 operations, is not.
        TEST(Small_DoubleRate, AConsumerAmpereIsNotFast)
        {
            EXPECT_FALSE(Device::has_fast_doubles(Device::Architecture::NvidiaSm86));
        }

        /// @brief Tests that an architecture nobody named is taken for a slow one.
        TEST(Small_DoubleRate, AnUnknownArchitectureIsNotFast)
        {
            EXPECT_FALSE(Device::has_fast_doubles(Device::Architecture::Unknown));
        }
    } // namespace Test
} // namespace SushiBLAS
