/**************************************************************************/
/* test_fill_shape.cpp                                                    */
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
 * @file test_fill_shape.cpp
 * @brief Tests the values per block a transform yields and the blocks that cover a count, against hand values.
 * @author Mustafa Garip
 */

#include <array>
#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/random_kernels/reference/fill_shape.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace Shape = Kernels::Reference::Random;

            /** @brief Names a counter the shape never reads. */
            struct ToyCounter
            {

            };

            /** @brief Yields Count values per block. */
            template<std::size_t Count>
            struct ToyTransform
            {
                /** @brief Returns Count zeros. */
                std::array<int, Count> operator()(const ToyCounter&, uint64_t) const
                {
                    return {};
                }
            };
        } // namespace

        TEST(Small_FillShape, ATransformOfFourValuesYieldsFourValuesPerBlock)
        {
            EXPECT_EQ((Shape::K_VALUES_PER_BLOCK<ToyCounter, ToyTransform<4>>), std::size_t{4});
        }

        TEST(Small_FillShape, ATransformOfOneValueYieldsOneValuePerBlock)
        {
            EXPECT_EQ((Shape::K_VALUES_PER_BLOCK<ToyCounter, ToyTransform<1>>), std::size_t{1});
        }

        TEST(Small_FillShape, ACountOfZeroNeedsNoBlock)
        {
            EXPECT_EQ(Shape::block_count(0, 4), std::size_t{0});
        }

        TEST(Small_FillShape, ACountOfOneNeedsOneBlock)
        {
            EXPECT_EQ(Shape::block_count(1, 4), std::size_t{1});
        }

        TEST(Small_FillShape, ACountThatIsAMultipleOfTheBlockSizeNeedsExactlyThatManyBlocks)
        {
            EXPECT_EQ(Shape::block_count(8, 4), std::size_t{2});
        }

        TEST(Small_FillShape, ACountOneOverAMultipleOfTheBlockSizeNeedsOneMoreBlock)
        {
            EXPECT_EQ(Shape::block_count(9, 4), std::size_t{3});
        }

        TEST(Small_FillShape, ABlockOfOneValueNeedsOneBlockPerElement)
        {
            EXPECT_EQ(Shape::block_count(10, 1), std::size_t{10});
        }
    } // namespace Test
} // namespace SushiBLAS
