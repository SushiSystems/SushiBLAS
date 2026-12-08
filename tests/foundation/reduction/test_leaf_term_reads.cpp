/**************************************************************************/
/* test_leaf_term_reads.cpp                                               */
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
 * @file test_leaf_term_reads.cpp
 * @brief Tests that a strided read steps by its increment and that a term states its terms per element.
 * @author Mustafa Garip
 */


#include <cstddef>

#include <gtest/gtest.h>

#include <SushiBLAS/reduction/leaf_term_reads.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief A term that names no terms per element. */
            struct PlainTerm
            {
            };

            /** @brief A term whose element gives two terms. */
            struct PairedTerm
            {
                /// @brief Two terms per element.
                static constexpr std::size_t K_TERMS_PER_ELEMENT = 2;
            };
        } // namespace

        TEST(Small_LeafTermReads, AStridedReadStepsByItsIncrement)
        {
            const int values[] = {1, 2, 3, 4, 5, 6, 7};
            const Reduce::StridedRead<int> read{values, 3};

            EXPECT_EQ(read(0), 1);
            EXPECT_EQ(read(2), 7);
        }

        TEST(Small_LeafTermReads, ATermGivesOneTermPerElementUnlessItNamesMore)
        {
            EXPECT_EQ(Reduce::leaf_terms_per_element<PlainTerm>::value, std::size_t{1});
            EXPECT_EQ(Reduce::leaf_terms_per_element<PairedTerm>::value, std::size_t{2});
        }
    } // namespace Test
} // namespace SushiBLAS
