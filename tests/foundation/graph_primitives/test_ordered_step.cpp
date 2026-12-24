/**************************************************************************/
/* test_ordered_step.cpp                                                  */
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
 * @file test_ordered_step.cpp
 * @brief Tests that the step of a device fold returns the bits of its combiner.
 * @author Mustafa Garip
 * @see tests/foundation/graph_primitives/README.md
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ostream>
#include <string>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/graph_primitives/combiners.hpp>
#include <SushiBLAS/graph_primitives/ordered_step.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using GraphPrimitives::Sum;
            using GraphPrimitives::Detail::OrderedStep;

            static_assert(std::is_trivially_copyable_v<OrderedStep<Sum<float>>>,
                          "A device kernel captures the step by value.");

            /// @brief Holds N components of type C, which AddComponents adds one by one.
            template <typename C, std::size_t N>
            struct Components
            {
                /// @brief Holds the components.
                std::array<C, N> of;
            };

            /// @brief Adds two values of one struct component by component.
            struct AddComponents
            {
                /** @brief Returns the componentwise sum of a and b. */
                template <typename C, std::size_t N>
                Components<C, N> operator()(const Components<C, N>& a,
                                            const Components<C, N>& b) const
                {
                    Components<C, N> sum = a;
                    for (std::size_t i = 0; i < N; ++i)
                        sum.of[i] = static_cast<C>(a.of[i] + b.of[i]);
                    return sum;
                }
            };

            /** @brief Returns the bytes of a value. */
            template <typename T>
            std::vector<std::uint8_t> bytes_of(const T& value)
            {
                std::vector<std::uint8_t> bytes(sizeof(T));
                std::memcpy(bytes.data(), &value, sizeof(T));
                return bytes;
            }

            /// @brief Holds the bytes a combiner and its ordered step return for one pair.
            struct StepRow
            {
                /// @brief Names the row in the test report.
                const char* name;
                /// @brief Holds what the ordered step returned.
                std::vector<std::uint8_t> step;
                /// @brief Holds what the combiner returned.
                std::vector<std::uint8_t> combiner;
            };

            /** @brief Returns the row of one combiner on one pair of values. */
            template <typename T, class Combine>
            StepRow step_row(const char* name, const Combine& op, const T& a, const T& b)
            {
                return {name, bytes_of<T>(OrderedStep<Combine>(op)(a, b)), bytes_of<T>(op(a, b))};
            }

            /** @brief Returns one row for each word size and one for the negative zero. */
            std::vector<StepRow> step_rows()
            {
                using Bytes = Components<std::uint8_t, 3>;
                using Halves = Components<std::uint16_t, 3>;
                using Floats = Components<float, 3>;
                return {
                    step_row("Int32", Sum<std::int32_t>{}, 3, 4),
                    step_row("Float", Sum<float>{}, 1.0e8f, 5.0f),
                    step_row("Double", Sum<double>{}, 0.1, 0.2),
                    step_row("NegativeZero", Sum<float>{}, -0.0f, -0.0f),
                    step_row("ThreeBytes", AddComponents{}, Bytes{{1, 2, 3}}, Bytes{{4, 5, 6}}),
                    step_row("ThreeHalfWords", AddComponents{}, Halves{{1, 2, 3}},
                             Halves{{400, 500, 600}}),
                    step_row("ThreeFloats", AddComponents{}, Floats{{0.1f, 0.2f, 0.3f}},
                             Floats{{0.4f, 0.5f, 0.6f}}),
                };
            }

            /** @brief Names a test case after its row. */
            std::string step_row_name(const ::testing::TestParamInfo<StepRow>& info)
            {
                return info.param.name;
            }

            /** @brief Prints the name of a row in a failure. */
            void PrintTo(const StepRow& row, std::ostream* out)
            {
                *out << row.name;
            }
        } // namespace

        /// @brief Runs one ordered step beside its combiner.
        class Small_GraphPrimitivesOrderedStep : public ::testing::TestWithParam<StepRow>
        {
        };

        /** @brief Tests that an ordered step returns every bit of its combiner's result. */
        TEST_P(Small_GraphPrimitivesOrderedStep, ReturnsTheBitsOfItsCombiner)
        {
            EXPECT_EQ(GetParam().step, GetParam().combiner);
        }

        INSTANTIATE_TEST_SUITE_P(, Small_GraphPrimitivesOrderedStep,
                                 ::testing::ValuesIn(step_rows()), step_row_name);
    } // namespace Test
} // namespace SushiBLAS
