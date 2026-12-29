/**************************************************************************/
/* test_row_families.cpp                                                  */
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
 * @file test_row_families.cpp
 * @brief Tests that a family of rows is found by its name and has its sizes at any time.
 * @author Mustafa Garip
 * @see tests/applications/benchmarks/cublas/README.md
 */

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <row_families.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns the names of the families that have no size of their own. */
            [[nodiscard]] std::vector<std::string> families_without_sizes()
            {
                std::vector<std::string> names;
                for (const CublasReference::RowFamily& family : CublasReference::K_ROW_FAMILIES)
                    if (family.default_sizes().empty())
                        names.push_back(family.name);
                return names;
            }

            /** @brief What the table held while the globals of the program were made. */
            const std::vector<std::string> K_WITHOUT_SIZES_BEFORE_MAIN = families_without_sizes();
        } // namespace

        /** @brief Tests that only the complex family leaves its sizes to its rows. */
        TEST(Small_RowFamilies, EveryFamilyButTheComplexOneHasSizes)
        {
            EXPECT_EQ(families_without_sizes(), std::vector<std::string>{"blas_complex"});
        }

        /** @brief Tests that the sizes do not wait for another file's globals. */
        TEST(Small_RowFamilies, TheSizesAreThereBeforeMain)
        {
            EXPECT_EQ(K_WITHOUT_SIZES_BEFORE_MAIN, std::vector<std::string>{"blas_complex"});
        }

        /** @brief Tests that a name gives its own family. */
        TEST(Small_RowFamilies, AFamilyIsFoundByItsName)
        {
            EXPECT_STREQ(CublasReference::family_named("triangular").name, "triangular");
        }

        /** @brief Tests that a name nobody has is refused. */
        TEST(Small_RowFamilies, AnUnknownNameIsRefused)
        {
            EXPECT_THROW(static_cast<void>(CublasReference::family_named("fft")),
                         std::invalid_argument);
        }
    } // namespace Test
} // namespace SushiBLAS
