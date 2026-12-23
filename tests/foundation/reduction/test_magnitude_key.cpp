/**************************************************************************/
/* test_magnitude_key.cpp                                                 */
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
 * @file test_magnitude_key.cpp
 * @brief Tests that a magnitude key orders magnitudes and places a NaN as the reference iamax does.
 * @author Mustafa Garip
 */

#include <limits>

#include <gtest/gtest.h>

#include <SushiBLAS/reduction/magnitude_key.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_MagnitudeKey, ALargerMagnitudeHasALargerKey)
        {
            EXPECT_GT(Reduce::magnitude_key(2.5, 3), Reduce::magnitude_key(2.0, 3));
            EXPECT_GT(Reduce::magnitude_key(std::numeric_limits<double>::infinity(), 3),
                      Reduce::magnitude_key(std::numeric_limits<double>::max(), 3));
            EXPECT_GT(Reduce::magnitude_key(std::numeric_limits<float>::denorm_min(), 3),
                      Reduce::magnitude_key(0.0f, 3));
        }

        TEST(Small_MagnitudeKey, ANaNAtIndexZeroOutranksInfinity)
        {
            EXPECT_GT(Reduce::magnitude_key(std::numeric_limits<float>::quiet_NaN(), 0),
                      Reduce::magnitude_key(std::numeric_limits<float>::infinity(), 0));
        }

        TEST(Small_MagnitudeKey, ANaNPastIndexZeroRanksWithZero)
        {
            EXPECT_EQ(Reduce::magnitude_key(std::numeric_limits<double>::quiet_NaN(), 5),
                      Reduce::magnitude_key(0.0, 5));
        }
    } // namespace Test
} // namespace SushiBLAS
