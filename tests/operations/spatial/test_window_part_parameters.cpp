/**************************************************************************/
/* test_window_part_parameters.cpp                                        */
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
 * @file test_window_part_parameters.cpp
 * @brief Tests that a window part fits a split's parameters and reads back the span it packed.
 * @author Mustafa Garip
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/operand_part.hpp>
#include <SushiBLAS/engine/part_parameters.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/spatial/window_part_parameters.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Is a shape of three fields, the widest a window kind states. */
            struct ThreeFieldShape
            {
                static constexpr std::size_t K_FIELDS = 3; /**< Three strides. */

                std::array<int64_t, K_FIELDS> values{4, 2, 1}; /**< The fields. */

                /** @brief Returns the fields. */
                [[nodiscard]] std::array<int64_t, K_FIELDS> fields() const noexcept
                {
                    return values;
                }
            };

            /** @brief Returns a dense 8 x 32 x 32 x 64 span read by a 3 x 3 window of stride 1, padding 1. */
            [[nodiscard]] Spatial::WindowSpan wide_span()
            {
                Spatial::WindowSpan span;
                span.batch = 8;
                span.in_h = 32;
                span.in_w = 32;
                span.channels = 64;
                span.out_h = 32;
                span.out_w = 32;
                span.in_channel_stride = 1;
                span.in_col_stride = 64;
                span.in_row_stride = 32 * 64;
                span.in_batch_stride = 32 * 32 * 64;
                span.out_channel_stride = 1;
                span.out_col_stride = 64;
                span.out_row_stride = 32 * 64;
                span.out_batch_stride = 32 * 32 * 64;
                span.geometry.kernel_h = 3;
                span.geometry.kernel_w = 3;
                span.geometry.pad_top = 1;
                span.geometry.pad_left = 1;
                return span;
            }

            /** @brief Returns the parameters of a part of three operands at the far slot and offset. */
            template<typename Shape>
            [[nodiscard]] std::optional<std::vector<std::uint64_t>> three_operand_parameters(const Shape& shape)
            {
                const auto args = Dispatch::window_args(wide_span(), shape);
                if (!args)
                    return std::nullopt;
                const OperandBinding far{255, (std::size_t{1} << 47)};
                return operand_part_parameters(OperandPart<Dispatch::WindowArgs<Shape::K_FIELDS>, 3>{
                    Core::DataType::Float32, {far, far, far}, *args});
            }
        } // namespace

        /** @brief Tests that the widest window parts fit the runtime's words. */
        TEST(Small_WindowPartParameters, TheWidestPartsFitTheWords)
        {
            const auto plain = three_operand_parameters(Dispatch::NoWindowShape{});
            const auto taps = three_operand_parameters(ThreeFieldShape{});

            ASSERT_TRUE(plain.has_value());
            ASSERT_TRUE(taps.has_value());
            EXPECT_LE(plain->size(), K_PART_PARAMETER_WORDS);
            EXPECT_LE(taps->size(), K_PART_PARAMETER_WORDS);
        }

        /** @brief Tests that a part reads back the span and the shape it packed. */
        TEST(Small_WindowPartParameters, APartReadsBackItsSpanAndShape)
        {
            const auto args = Dispatch::window_args(wide_span(), ThreeFieldShape{});
            ASSERT_TRUE(args.has_value());

            const Spatial::WindowSpan span = Dispatch::Detail::window_span_from(args->span);
            const std::array<int64_t, 3> shape = Dispatch::Detail::widen_fields(args->shape);

            EXPECT_EQ(Dispatch::Detail::window_span_fields(span), Dispatch::Detail::window_span_fields(wide_span()));
            EXPECT_EQ(shape, (std::array<int64_t, 3>{4, 2, 1}));
        }

        /** @brief Tests that a field of 2^32 or below zero states no part. */
        TEST(Small_WindowPartParameters, AFieldOutsideItsBitsStatesNoPart)
        {
            Spatial::WindowSpan wide = wide_span();
            wide.in_batch_stride = int64_t{1} << Dispatch::K_WINDOW_PART_FIELD_BITS;
            Spatial::WindowSpan negative = wide_span();
            negative.out_row_stride = -1;

            EXPECT_FALSE(Dispatch::window_args(wide, Dispatch::NoWindowShape{}).has_value());
            EXPECT_FALSE(Dispatch::window_args(negative, Dispatch::NoWindowShape{}).has_value());
        }
    } // namespace Test
} // namespace SushiBLAS
