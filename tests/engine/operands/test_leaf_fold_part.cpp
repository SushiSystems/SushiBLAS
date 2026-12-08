/**************************************************************************/
/* test_leaf_fold_part.cpp                                                */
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
 * @file test_leaf_fold_part.cpp
 * @brief Tests the parameters a shared fold carries and the split make_leaf_fold_split states.
 * @author Mustafa Garip
 */


#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/operands/leaf_fold_part.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Reads term i as the product of element i of two inputs. */
            struct ProductTerm
            {
                /** @brief Returns the reader of in. */
                template<typename W, typename T>
                [[nodiscard]] auto reader(const Reduce::LeafReads<T, 2>& in) const
                {
                    const Reduce::StridedRead<T> x = in.at[0];
                    const Reduce::StridedRead<T> y = in.at[1];
                    return [=](std::size_t i) { return static_cast<W>(x(i) * y(i)); };
                }
            };

            /** @brief Returns the folded value unchanged. */
            struct SameValue
            {
                /** @brief Returns value. */
                float operator()(float value, std::size_t) const noexcept { return value; }
            };

            /** @brief A finalize that holds a string, which no split carries. */
            struct NamedFinalize
            {
                /** @brief The name, which makes the type not trivially copyable. */
                std::string name;

                /** @brief Returns value. */
                float operator()(float value, std::size_t) const { return value; }
            };

            /** @brief Returns bindings of x at slot 0, y at slot 1 by 3, the slots at slot 3 and the result at slot 2. */
            Dispatch::LeafFoldBindings<2> bindings()
            {
                Dispatch::LeafFoldBindings<2> where;
                where.in = {{Dispatch::LeafFoldInput{OperandBinding{0, 64}, 1}, Dispatch::LeafFoldInput{OperandBinding{1, 0}, 3}}};
                where.slots = OperandBinding{3, 0};
                where.out = OperandBinding{2, 8};
                return where;
            }

            /** @brief Returns the split of a sum of products over where, or nothing. */
            template<typename Finalize>
            std::optional<StatedSplit> product_split(const Dispatch::LeafFoldBindings<2>& where, Finalize finalize)
            {
                return Dispatch::make_leaf_fold_split<Reduce::CompensatedSum, float, float, float>(
                    SushiRuntime::OperationID(91u), 5000, where, ProductTerm{}, finalize);
            }
        } // namespace

        TEST(Small_LeafFoldPart, TheParametersReadBackAsTheyWerePacked)
        {
            using Where = Dispatch::LeafFoldInputs<Dispatch::BandFoldInput<float>, Dispatch::WholeFoldInput<std::int32_t>>;
            using Part = Dispatch::Detail::LeafFoldPart<Where, ProductTerm, SameValue>;
            const Dispatch::LeafFoldBindings<2> where = bindings();
            const Where typed{{Dispatch::BandFoldInput<float>{where.in[0]}, Dispatch::WholeFoldInput<std::int32_t>{where.in[1], 7}},
                              where.slots, where.out};
            const std::optional<std::vector<std::uint64_t>> words =
                Dispatch::Detail::leaf_fold_parameters(Part{5000, typed, {}, {}});
            ASSERT_TRUE(words.has_value());

            const Part read = Dispatch::Detail::read_leaf_fold_part<Where, ProductTerm, SameValue>(
                SushiRuntime::span<const std::uint64_t>(words->data(), words->size()));

            EXPECT_EQ(read.n, std::uint64_t{5000});
            EXPECT_EQ(std::get<0>(read.where.in).read.at.byte_offset, std::size_t{64});
            EXPECT_EQ(std::get<1>(read.where.in).read.at.slot, std::size_t{1});
            EXPECT_EQ(std::get<1>(read.where.in).read.increment, std::int64_t{3});
            EXPECT_EQ(read.where.slots.slot, std::size_t{3});
            EXPECT_EQ(read.where.out.byte_offset, std::size_t{8});
        }

        TEST(Small_LeafFoldPart, ASplitNamesTwoKernelsUnderTwoOperationsAndReadsEachInput)
        {
            const std::optional<StatedSplit> split = product_split(bindings(), SameValue{});

            ASSERT_TRUE(split.has_value());
            EXPECT_NE(split->kernel, nullptr);
            EXPECT_NE(split->fold_kernel, nullptr);
            EXPECT_NE(split->split->operation, split->split->join.fold);
            EXPECT_EQ(split->split->extent, std::uint64_t{5});
            EXPECT_EQ(split->split->reads.size(), std::size_t{2});
        }

        TEST(Small_LeafFoldPart, AFinalizeThatCannotRideStatesNoSplit)
        {
            EXPECT_FALSE(product_split(bindings(), NamedFinalize{}).has_value());
        }

        TEST(Small_LeafFoldPart, AnUnboundOperandStatesNoSplit)
        {
            Dispatch::LeafFoldBindings<2> where = bindings();
            where.slots = OperandBinding();

            EXPECT_FALSE(product_split(where, SameValue{}).has_value());
        }

        TEST(Small_LeafFoldPart, AnIncrementNotAboveZeroStatesNoSplit)
        {
            Dispatch::LeafFoldBindings<2> where = bindings();
            where.in[1].increment = -1;

            EXPECT_FALSE(product_split(where, SameValue{}).has_value());
        }
    } // namespace Test
} // namespace SushiBLAS
