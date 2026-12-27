/**************************************************************************/
/* test_submit_nothing.cpp                                                */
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
 * @file test_submit_nothing.cpp
 * @brief Tests that the event of submit_nothing completes after its dependencies, and at once with none.
 * @author Mustafa Garip
 */

#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/host_device/held_event.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/launch/submit_nothing.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Medium_SubmitNothing, TheEventWaitsForItsDependencies)
        {
            sycl::queue& queue = TestEnvironment::queue();
            HeldEvent held(queue);

            sycl::event nothing = Launch::Detail::submit_nothing(queue, {held.event()});
            const bool complete_before = is_complete(nothing);
            held.release();
            nothing.wait();

            EXPECT_FALSE(complete_before);
            EXPECT_TRUE(is_complete(held.event()));
        }

        TEST(Medium_SubmitNothing, WithNoDependencyTheEventIsComplete)
        {
            const sycl::event nothing =
                Launch::Detail::submit_nothing(TestEnvironment::queue(), {});

            EXPECT_TRUE(is_complete(nothing));
        }
    } // namespace Test
} // namespace SushiBLAS
