/**************************************************************************/
/* test_reduction_lender.cpp                                              */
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
 * @file test_reduction_lender.cpp
 * @brief Tests which recorder gives a reduction a scratch lender.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiBLAS/engine_fixture/host_engine_test.hpp>
#include <SushiBLAS/engine_fixture/sushiblas_test.hpp>
#include <SushiBLAS/graph_probe/graph_probe.hpp>

#include <SushiBLAS/reductions/reduction_lender.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Records reductions on a host engine, which runs ForceReference only. */
        class Small_ReductionLenderOnHost : public HostEngineTest
        {
        };

        /** @brief Records reductions on the fixture's engine. */
        class Medium_ReductionLender : public SushiBLASTest
        {
        };

        TEST_F(Small_ReductionLenderOnHost, TheReferenceRecorderGivesNoLender)
        {
            EXPECT_FALSE(Dispatch::reduction_lender(recorder()).has_value());
        }

        TEST_F(Medium_ReductionLender, TheAutomaticRecorderGivesALender)
        {
            GraphProbe automatic;

            EXPECT_TRUE(Dispatch::reduction_lender(automatic.recorder()).has_value());
        }
    } // namespace Test
} // namespace SushiBLAS
