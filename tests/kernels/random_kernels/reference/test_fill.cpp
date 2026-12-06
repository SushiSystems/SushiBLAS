/**************************************************************************/
/* test_fill.cpp                                                          */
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
 * @file test_fill.cpp
 * @brief Tests that the reference fill places every block of a position transform at its index and writes nothing past the count.
 * @author Mustafa Garip
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/random_kernels/reference/fill.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief The value the output holds before a fill, which a fill must leave past the count.
            constexpr int K_UNTOUCHED = -1;

            /** @brief Names a counter the position transforms never read. */
            struct ToyCounter
            {

            };

            /** @brief Yields the indices Count * block to Count * block + Count - 1. */
            template<std::size_t Count>
            struct PositionTransform
            {
                /** @brief Returns the element indices block b holds. */
                std::array<int, Count> operator()(const ToyCounter&, uint64_t b) const
                {
                    std::array<int, Count> values{};
                    for (std::size_t k = 0; k < Count; ++k)
                        values[k] = static_cast<int>(b * Count + k);
                    return values;
                }
            };

            /** @brief Returns the output of a fill of count elements into a buffer of capacity ints that held K_UNTOUCHED. */
            template<std::size_t Count>
            [[nodiscard]] std::vector<int> fill_position(std::size_t count, std::size_t capacity)
            {
                std::vector<int> out(capacity, K_UNTOUCHED);

                Kernels::Reference::Random::fill(count, out.data(), ToyCounter{},
                                                 PositionTransform<Count>{});

                return out;
            }
        } // namespace

        TEST(Small_ReferenceFill, EveryBlockLandsAtItsIndexWhenTheCountIsAMultipleOfTheBlockSize)
        {
            EXPECT_EQ(fill_position<4>(8, 8), (std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7}));
        }

        TEST(Small_ReferenceFill, TheLastBlockIsCutAtTheCountAndNothingPastItIsWritten)
        {
            // Three blocks of four cover 10 elements; indices 10 and 11 of the output stay untouched.
            EXPECT_EQ(fill_position<4>(10, 12),
                      (std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, K_UNTOUCHED, K_UNTOUCHED}));
        }

        TEST(Small_ReferenceFill, ATransformOfOneValueFillsOneElementPerBlock)
        {
            EXPECT_EQ(fill_position<1>(5, 5), (std::vector<int>{0, 1, 2, 3, 4}));
        }

        TEST(Small_ReferenceFill, ACountOfZeroWritesNothing)
        {
            EXPECT_EQ(fill_position<4>(0, 3), (std::vector<int>{K_UNTOUCHED, K_UNTOUCHED, K_UNTOUCHED}));
        }

        TEST(Small_ReferenceFill, TheValuesAreConvertedToTheTypeOfTheOutput)
        {
            std::vector<double> out(3, 0.0);

            Kernels::Reference::Random::fill(3, out.data(), ToyCounter{}, PositionTransform<1>{});

            EXPECT_EQ(out, (std::vector<double>{0.0, 1.0, 2.0}));
        }
    } // namespace Test
} // namespace SushiBLAS
