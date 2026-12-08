/**************************************************************************/
/* test_planned_partials.cpp                                              */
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
 * @file test_planned_partials.cpp
 * @brief Tests the partials a whole-tensor reduction plans per device Profile.
 * @author Mustafa Garip
 */

#include <cstddef>

#include <gtest/gtest.h>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/engine_fixture/host_engine_test.hpp>

#include <SushiBLAS/reductions/planned_partials.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Records reductions on a host engine, which runs ForceReference only. */
        class Small_PlannedPartialsOnHost : public HostEngineTest
        {
        };

        TEST_F(Small_PlannedPartialsOnHost, AnEmptyTensorPlansNoPartials)
        {
            EXPECT_EQ(Dispatch::planned_partials_for(engine->create_tensor({0}))
                          .on(Device::host_profile()),
                      std::size_t{0});
        }

        TEST(Small_PlannedPartials, ExtraPartialsAreAddedToThosePlannedOnTheProfile)
        {
            const Dispatch::PlannedPartials none{};

            EXPECT_EQ((none + 3).on(Device::host_profile()), std::size_t{3});
        }
    } // namespace Test
} // namespace SushiBLAS
