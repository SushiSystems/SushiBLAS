/**************************************************************************/
/* test_operand_part.cpp                                                  */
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
 * @file test_operand_part.cpp
 * @brief Tests that an operand part's parameters read back and that a split joins them with its kernel.
 * @author Mustafa Garip
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>
#include <SushiRuntime/machine/node_split.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/operand_part.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Holds a scale and a count, the arguments of a test body. */
            struct ScaleCount
            {
                double scale;        /**< The factor. */
                std::int64_t count;  /**< A count. */
            };

            /** @brief Is a body over two operands that submits nothing. */
            struct IdleBody
            {
                using Args = ScaleCount;                     /**< The arguments it reads. */
                static constexpr std::size_t K_OPERANDS = 2; /**< Two operands. */

                /** @brief Returns an empty event. */
                static sycl::event run(sycl::queue&, const OperandPart<Args, K_OPERANDS>&, std::size_t, std::size_t,
                                       const SushiRuntime::BoundOperands&, const std::vector<sycl::event>&)
                {
                    return sycl::event();
                }
            };

            /// @brief A part over slots 3 and 0, the first 16 bytes in.
            const OperandPart<ScaleCount, 2> K_PART{Core::DataType::Float64,
                                                    {OperandBinding{3, 16}, OperandBinding{0, 0}},
                                                    ScaleCount{-0.5, 7}};
        } // namespace

        /** @brief Tests that the element type, each operand and the arguments read back. */
        TEST(Small_OperandPart, APartReadsBackWhatWasPacked)
        {
            const std::vector<std::uint64_t> words = *operand_part_parameters(K_PART);
            const OperandPart<ScaleCount, 2> read = read_operand_part<ScaleCount, 2>(
                SushiRuntime::span<const std::uint64_t>(words.data(), words.size()));

            EXPECT_EQ(read.dtype, Core::DataType::Float64);
            EXPECT_EQ(read.operands[0].slot, std::size_t{3});
            EXPECT_EQ(read.operands[0].byte_offset, std::size_t{16});
            EXPECT_EQ(read.operands[1].slot, std::size_t{0});
            EXPECT_EQ(read.args.scale, -0.5);
            EXPECT_EQ(read.args.count, std::int64_t{7});
        }

        /** @brief Tests that an operand past slot 255 does not fit a part. */
        TEST(Small_OperandPart, AnOperandPastSlot255DoesNotFit)
        {
            OperandPart<ScaleCount, 2> part = K_PART;
            part.operands[1].slot = 256;

            EXPECT_FALSE(operand_part_parameters(part).has_value());
        }

        /** @brief Tests that the split keeps the brick's extent and names the body's kernel. */
        TEST(Small_OperandPart, TheSplitKeepsTheBrickAndNamesTheKernel)
        {
            SushiRuntime::NodeSplit brick;
            brick.extent = 12;
            const std::optional<StatedSplit> stated =
                make_operand_split<IdleBody>(SushiRuntime::OperationID(77u), brick, K_PART);

            ASSERT_TRUE(stated.has_value());
            EXPECT_EQ(stated->split->extent, std::uint64_t{12});
            EXPECT_EQ(stated->kernel, &OperandPartKernel<IdleBody>::run);
            EXPECT_EQ(stated->split->operation, part_operation<OperandPartKernel<IdleBody>>(SushiRuntime::OperationID(77u)));
            EXPECT_FALSE(stated->split->parameters.empty());
        }
    } // namespace Test
} // namespace SushiBLAS
