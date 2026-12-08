/**************************************************************************/
/* test_part_binding.cpp                                                  */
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
 * @file test_part_binding.cpp
 * @brief Tests that an operand's slot and element offset read back from a split's parameters, and which do not fit.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <SushiRuntime/core/span.hpp>

#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/part_binding.hpp>
#include <SushiBLAS/engine/part_parameters.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Tests that a binding reads back after another field, at the widths it was packed in. */
        TEST(Small_PartBinding, ABindingReadsBackAsItWasPacked)
        {
            PartParameterWriter writer;
            writer.put(5, 3);
            put_element_binding<double>(writer, OperandBinding{7, 9 * sizeof(double)}, 8, 20);
            const std::vector<std::uint64_t> words = writer.words();

            PartParameterReader reader(SushiRuntime::span<const std::uint64_t>(words.data(), words.size()));
            EXPECT_EQ(reader.take(3), std::uint64_t{5});
            const OperandBinding read = take_element_binding<double>(reader, 8, 20);
            EXPECT_EQ(read.slot, std::size_t{7});
            EXPECT_EQ(read.byte_offset, std::size_t{9 * sizeof(double)});
        }

        /** @brief Tests that an operand that starts between two elements marks the pack unfit. */
        TEST(Small_PartBinding, AnOperandBetweenTwoElementsDoesNotFit)
        {
            PartParameterWriter writer;
            put_element_binding<double>(writer, OperandBinding{1, 4}, 8, 20);

            EXPECT_FALSE(writer.fits());
        }

        /** @brief Tests that a slot wider than its field marks the pack unfit. */
        TEST(Small_PartBinding, ASlotWiderThanItsFieldDoesNotFit)
        {
            PartParameterWriter writer;
            put_element_binding<float>(writer, OperandBinding{256, 0}, 8, 20);

            EXPECT_FALSE(writer.fits());
        }
    } // namespace Test
} // namespace SushiBLAS
