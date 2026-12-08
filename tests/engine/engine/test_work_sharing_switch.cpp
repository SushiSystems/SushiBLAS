/**************************************************************************/
/* test_work_sharing_switch.cpp                                           */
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
 * @file test_work_sharing_switch.cpp
 * @brief Tests that a sharing applied through the WorkSharingSwitch port reaches its adapter.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiBLAS/engine/work_sharing.hpp>
#include <SushiBLAS/engine/work_sharing_switch.hpp>
#include <SushiBLAS/engine/host_work_sharing_switch.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_WorkSharingSwitch, ASharingAppliedThroughThePortReachesTheAdapter)
        {
            HostWorkSharingSwitch adapter;
            WorkSharingSwitch& port = adapter;

            port.apply(WorkSharing::Energy);

            EXPECT_EQ(adapter.applied(), WorkSharing::Energy);
        }
    } // namespace Test
} // namespace SushiBLAS
