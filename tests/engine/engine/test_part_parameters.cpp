/**************************************************************************/
/* test_part_parameters.cpp                                               */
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
 * @file test_part_parameters.cpp
 * @brief Tests that PartParameterWriter and PartParameterReader round-trip fields and refuse what does not fit.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <SushiRuntime/core/span.hpp>

#include <SushiBLAS/engine/part_parameters.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Holds a scale and an offset, the state of a functor a part carries. */
            struct ScaleShift
            {
                double scale; /**< The factor. */
                float shift;  /**< The addend. */
            };

            /** @brief Returns the words as a part is given them. */
            [[nodiscard]] SushiRuntime::span<const std::uint64_t> as_span(const std::vector<std::uint64_t>& words)
            {
                return SushiRuntime::span<const std::uint64_t>(words.data(), words.size());
            }
        } // namespace

        /** @brief Tests that fields of several widths read back in the order they were written. */
        TEST(Small_PartParameters, FieldsReadBackInOrder)
        {
            PartParameterWriter writer;
            writer.put(5, 3).put(70000, 32).put(1, 1).put_bytes(ScaleShift{2.5, -1.0f});
            const std::vector<std::uint64_t> words = writer.words();
            PartParameterReader reader(as_span(words));

            EXPECT_EQ(reader.take(3), std::uint64_t{5});
            EXPECT_EQ(reader.take(32), std::uint64_t{70000});
            EXPECT_EQ(reader.take(1), std::uint64_t{1});
            const ScaleShift read = reader.take_bytes<ScaleShift>();
            EXPECT_EQ(read.scale, 2.5);
            EXPECT_EQ(read.shift, -1.0f);
        }

        /** @brief Tests that a value wider than its field marks the pack unfit. */
        TEST(Small_PartParameters, AValueWiderThanItsFieldDoesNotFit)
        {
            PartParameterWriter writer;
            writer.put(std::uint64_t{1} << 32, 32);

            EXPECT_FALSE(writer.fits());
        }

        /** @brief Tests that a negative count marks the pack unfit. */
        TEST(Small_PartParameters, ANegativeCountDoesNotFit)
        {
            PartParameterWriter writer;
            writer.put_count(-1, 32);

            EXPECT_FALSE(writer.fits());
        }

        /** @brief Tests that one bit past the words of a split does not fit. */
        TEST(Small_PartParameters, MoreBitsThanTheWordsOfASplitDoNotFit)
        {
            PartParameterWriter writer;
            for (std::size_t word = 0; word < K_PART_PARAMETER_WORDS; ++word)
                writer.put(0, 64);
            ASSERT_TRUE(writer.fits());
            writer.put(0, 1);

            EXPECT_FALSE(writer.fits());
            EXPECT_TRUE(writer.words().empty());
        }

        /** @brief Tests that a pack uses only the words its bits reach. */
        TEST(Small_PartParameters, APackUsesTheWordsItsBitsReach)
        {
            PartParameterWriter writer;
            writer.put(1, 64).put(1, 1);

            EXPECT_EQ(writer.words().size(), std::size_t{2});
        }
    } // namespace Test
} // namespace SushiBLAS
