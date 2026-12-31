/**************************************************************************/
/* test_product_precision.cpp                                             */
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
 * @file test_product_precision.cpp
 * @brief Tests that an Engine keeps every bit of a factor until it is told that it may round.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiBLAS/core/product_precision.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine_fixture/host_engine_test.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Sets the product precision of a host engine. */
        class Small_EngineProductPrecision : public HostEngineTest
        {

        };

        TEST_F(Small_EngineProductPrecision, ANewEngineKeepsEveryBit)
        {
            EXPECT_EQ(engine->product_precision(), Core::ProductPrecision::Float32);
        }

        TEST_F(Small_EngineProductPrecision, TheEngineKeepsThePrecisionItIsSet)
        {
            engine->set_product_precision(Core::ProductPrecision::TensorFloat32);

            EXPECT_EQ(engine->product_precision(), Core::ProductPrecision::TensorFloat32);
        }
    } // namespace Test
} // namespace SushiBLAS
