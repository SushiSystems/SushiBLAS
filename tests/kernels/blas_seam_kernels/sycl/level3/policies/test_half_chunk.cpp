/**************************************************************************/
/* test_half_chunk.cpp                                                    */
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
 * @file test_half_chunk.cpp
 * @brief Tests the 16-byte HALF load at an operand's edge and the pairing of two loads.
 * @author Mustafa Garip
 */

#include <array>
#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/half_chunk.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::SYCL::Detail::HalfChunk;

            /// @brief Eight halves on a 16-byte boundary, as load_half_chunk reads them.
            alignas(16) const std::array<sycl::half, 8> K_HALVES = {
                sycl::half(1.0f), sycl::half(2.0f), sycl::half(3.0f), sycl::half(4.0f),
                sycl::half(5.0f), sycl::half(6.0f), sycl::half(7.0f), sycl::half(8.0f)};

            /** @brief Returns the halves of a chunk as floats, the first in the low bits. */
            [[nodiscard]] std::array<float, 8> halves_of(const HalfChunk& chunk)
            {
                std::array<float, 8> values{};
                for (int i = 0; i < 8; ++i)
                {
                    const std::uint32_t word = chunk[i / 2] >> (i % 2 * 16);
                    values[static_cast<std::size_t>(i)] = static_cast<float>(
                        sycl::bit_cast<sycl::half>(static_cast<std::uint16_t>(word)));
                }
                return values;
            }

            /** @brief Returns the chunk at K_HALVES whose first @p rest halves are inside. */
            [[nodiscard]] std::array<float, 8> loaded(int64_t rest)
            {
                return halves_of(Kernels::SYCL::Detail::load_half_chunk(K_HALVES.data(), rest));
            }
        } // namespace

        TEST(Small_HalfChunk, ALoadInsideTheOperandReadsEightHalves)
        {
            const std::array<float, 8> expected = {1, 2, 3, 4, 5, 6, 7, 8};

            EXPECT_EQ(loaded(8), expected);
            EXPECT_EQ(loaded(100), expected);
        }

        TEST(Small_HalfChunk, ALoadAcrossTheEdgeHasZerosPastIt)
        {
            const std::array<float, 8> odd = {1, 2, 3, 4, 5, 0, 0, 0};
            const std::array<float, 8> even = {1, 2, 0, 0, 0, 0, 0, 0};

            EXPECT_EQ(loaded(5), odd);
            EXPECT_EQ(loaded(2), even);
        }

        TEST(Small_HalfChunk, ALoadPastTheEdgeIsZero)
        {
            const std::array<float, 8> zeros{};

            EXPECT_EQ(loaded(0), zeros);
            EXPECT_EQ(loaded(-3), zeros);
        }

        TEST(Small_HalfChunk, PairHalvesPutsTheFirstChunksHalfInTheLowBits)
        {
            const HalfChunk low(0x00020001u, 0x00040003u, 0u, 0u);
            const HalfChunk high(0x00060005u, 0x00080007u, 0u, 0u);

            EXPECT_EQ(Kernels::SYCL::Detail::pair_halves(low, high, 0), 0x00050001u);
            EXPECT_EQ(Kernels::SYCL::Detail::pair_halves(low, high, 3), 0x00080004u);
        }
    } // namespace Test
} // namespace SushiBLAS
