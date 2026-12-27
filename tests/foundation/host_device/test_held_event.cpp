/**************************************************************************/
/* test_held_event.cpp                                                    */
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
 * @file test_held_event.cpp
 * @brief Tests that HeldEvent stays incomplete until it is released.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/host_device/held_event.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Holds an event on the host CPU queue. */
        class Medium_HeldEvent : public HostDeviceTest
        {

        };

        TEST_F(Medium_HeldEvent, TheEventCompletesOnlyOnceReleased)
        {
            HeldEvent held(queue());
            const bool complete_before = is_complete(held.event());

            held.release();
            sycl::event(held.event()).wait();

            EXPECT_FALSE(complete_before);
            EXPECT_TRUE(is_complete(held.event()));
        }
    } // namespace Test
} // namespace SushiBLAS
