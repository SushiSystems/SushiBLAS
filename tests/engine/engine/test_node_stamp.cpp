/**************************************************************************/
/* test_node_stamp.cpp                                                    */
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
 * @file test_node_stamp.cpp
 * @brief Tests that a default NodeStamp names no origin and no placement.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiBLAS/engine/node_stamp.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_NodeStamp, ADefaultStampCarriesNoOriginAndNoPlacement)
        {
            const NodeStamp stamp;

            EXPECT_TRUE(stamp.origin.empty());
            EXPECT_FALSE(stamp.placement.has_value());
        }
    } // namespace Test
} // namespace SushiBLAS
