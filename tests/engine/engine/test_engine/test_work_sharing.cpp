/**************************************************************************/
/* test_work_sharing.cpp                                                  */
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
 * @file test_work_sharing.cpp
 * @brief Tests that an Engine's work sharing starts Off and keeps what it is set to.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiBLAS/engine/work_sharing.hpp>
#include <SushiBLAS/engine_fixture/host_engine_test.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Sets the sharing of a host engine. */
        class Small_EngineWorkSharing : public HostEngineTest
        {

        };

        TEST_F(Small_EngineWorkSharing, ANewEngineSharesNoWork)
        {
            EXPECT_EQ(engine->work_sharing(), WorkSharing::Off);
        }

        TEST_F(Small_EngineWorkSharing, TheEngineKeepsTheSharingItIsSet)
        {
            engine->set_work_sharing(WorkSharing::Time);

            EXPECT_EQ(engine->work_sharing(), WorkSharing::Time);
        }
    } // namespace Test
} // namespace SushiBLAS
