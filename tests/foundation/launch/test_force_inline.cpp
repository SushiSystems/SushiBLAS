/**************************************************************************/
/* test_force_inline.cpp                                                */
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
 * @file test_force_inline.cpp
 * @brief Tests that the forced-inline macros expand to code that compiles and runs.
 * @author Mustafa Garip
 * @see tests/foundation/launch/README.md
 */

#include <cstddef>

#include <gtest/gtest.h>

#include <SushiBLAS/launch/force_inline.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Adds one to a value through a function the compiler must inline. */
        SUSHIBLAS_ALWAYS_INLINE inline std::size_t next_value(std::size_t v)
        {
            return v + 1;
        }

        /** @brief Tests that a function marked forced-inline still returns its value. */
        TEST(Small_ForceInline, AFunctionMarkedAlwaysInlineReturnsItsValue)
        {
            EXPECT_EQ(next_value(4), std::size_t{5});
        }

        /** @brief Tests that a call statement marked forced-inline still runs. */
        TEST(Small_ForceInline, ACallStatementMarkedForInliningRuns)
        {
            std::size_t held = 0;

            SUSHIBLAS_INLINE_CALL held = next_value(held);

            EXPECT_EQ(held, std::size_t{1});
        }
    }
}
