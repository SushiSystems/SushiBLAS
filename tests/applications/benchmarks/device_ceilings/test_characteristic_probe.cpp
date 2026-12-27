/**************************************************************************/
/* test_characteristic_probe.cpp                                          */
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
 * @file test_characteristic_probe.cpp
 * @brief Tests how a measurement becomes a row of a rate or of a time.
 * @author Mustafa Garip
 * @see tests/applications/benchmarks/device_ceilings/README.md
 */

#include <vector>

#include <gtest/gtest.h>

#include <characteristic_probe.hpp>
#include <rate_protocol.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns a measurement of four steps a second with samples around it. */
            Ceilings::Measurement four_a_second()
            {
                Ceilings::Measurement measured;
                measured.rate = 4.0;
                measured.runs = 3;
                measured.samples = {2.0, 4.0, 8.0};
                return measured;
            }
        } // namespace

        TEST(Small_CharacteristicProbe, ATimeRowHoldsTheSecondsOfOneStep)
        {
            const Bench::PropertyRow row = Ceilings::time_row("launch", four_a_second());

            EXPECT_EQ(row.unit, "s");
            EXPECT_DOUBLE_EQ(row.value, 0.25);
            EXPECT_EQ(row.samples, (std::vector<double>{0.5, 0.25, 0.125}));
        }

        TEST(Small_CharacteristicProbe, ARateRowHoldsTheRateAndItsSamples)
        {
            const Bench::PropertyRow row = Ceilings::rate_row("upload", "B/s", four_a_second());

            EXPECT_EQ(row.unit, "B/s");
            EXPECT_DOUBLE_EQ(row.value, 4.0);
            EXPECT_EQ(row.samples, (std::vector<double>{2.0, 4.0, 8.0}));
        }
    } // namespace Test
} // namespace SushiBLAS
