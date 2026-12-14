/**************************************************************************/
/* test_export.cpp                                                        */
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
 * @file test_export.cpp
 * @brief Tests the export macros: each one is defined and SB_API spells SUSHIBLAS_API.
 * @author Mustafa Garip
 */

#include <cstring>

#include <gtest/gtest.h>

#include <SushiBLAS/core/export.hpp>

#if !defined(SUSHIBLAS_API) || !defined(SB_API) || !defined(SB_TYPE_API)
#error "export.hpp must define SUSHIBLAS_API, SB_API and SB_TYPE_API"
#endif

/** @brief Turns the expansion of a macro into a string literal. */
#define SB_TEST_STRINGIFY_EXPANDED(text) SB_TEST_STRINGIFY(text)

/** @brief Turns its argument, unexpanded, into a string literal. */
#define SB_TEST_STRINGIFY(text) #text

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Tests that the short spelling expands to the same attribute as the long one. */
        TEST(Small_Export, ShortSpellingExpandsLikeTheLongOne)
        {
            EXPECT_STREQ(SB_TEST_STRINGIFY_EXPANDED(SB_API),
                         SB_TEST_STRINGIFY_EXPANDED(SUSHIBLAS_API));
        }

        /** @brief Tests that a unit outside the library imports rather than exports. */
        TEST(Small_Export, ATestUnitDoesNotExport)
        {
            EXPECT_EQ(std::strstr(SB_TEST_STRINGIFY_EXPANDED(SB_API), "dllexport"), nullptr);
        }
    } // namespace Test
} // namespace SushiBLAS
