/**************************************************************************/
/* test_slowest_part.cpp                                                  */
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
 * @file test_slowest_part.cpp
 * @brief Tests how SlowestPart compares the parts of a work with their best times.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <slowest_part.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_SlowestPart, TheFirstRunIsTheBestOfEachPart)
        {
            Ceilings::SlowestPart<2> parts;

            EXPECT_DOUBLE_EQ(parts.behind({4.0, 2.0}), 1.0);
        }

        TEST(Small_SlowestPart, ASlowPartIsNotHiddenByOneThatKeptItsTime)
        {
            Ceilings::SlowestPart<2> parts;
            static_cast<void>(parts.behind({2.0, 2.0}));

            EXPECT_DOUBLE_EQ(parts.behind({3.0, 2.0}), 1.5);
        }

        TEST(Small_SlowestPart, AFasterRunBecomesTheMeasure)
        {
            Ceilings::SlowestPart<2> parts;
            static_cast<void>(parts.behind({4.0, 2.0}));
            static_cast<void>(parts.behind({2.0, 2.0}));

            EXPECT_DOUBLE_EQ(parts.behind({4.0, 2.0}), 2.0);
        }

        TEST(Small_SlowestPart, TheBestTimesOfThePartsMayComeFromDifferentRuns)
        {
            Ceilings::SlowestPart<2> parts;
            static_cast<void>(parts.behind({1.0, 4.0}));
            static_cast<void>(parts.behind({2.0, 2.0}));

            EXPECT_DOUBLE_EQ(parts.behind({1.0, 3.0}), 1.5);
        }
    } // namespace Test
} // namespace SushiBLAS
