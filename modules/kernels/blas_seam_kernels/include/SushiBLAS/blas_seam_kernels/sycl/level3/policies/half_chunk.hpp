/**************************************************************************/
/* half_chunk.hpp                                                         */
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
 * @file half_chunk.hpp
 * @brief Declares the 16-byte load of HALF elements that reads zeros past an edge.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /** @brief Names 8 HALF elements as four 32-bit words, two halves a word. */
                using HalfChunk = sycl::vec<std::uint32_t, 4>;

                /**
                 * @brief Returns the 16-byte chunk at @p src whose first @p rest halves lie before
                 *        the edge, a zero in place of each half past it: one 16-byte read, or
                 *        4-byte reads at the edge.
                 * @pre @p src is 16-byte aligned.
                 */
                [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE inline HalfChunk load_half_chunk(
                    const sycl::half* src, int64_t rest) noexcept
                {
                    if (rest >= 8)
                        return *reinterpret_cast<const HalfChunk*>(src);
                    HalfChunk pairs(0u);
                    const auto* words = reinterpret_cast<const std::uint32_t*>(src);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        if (2 * i + 1 < rest)
                            pairs[i] = words[i];
                        else if (2 * i < rest)
                            pairs[i] = sycl::bit_cast<std::uint16_t>(src[2 * i]);
                    }
                    return pairs;
                }

                /**
                 * @brief Returns halves @p lane of @p low and @p high as one word, @p low in its
                 *        lower 16 bits.
                 */
                [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE inline std::uint32_t pair_halves(
                    const HalfChunk& low, const HalfChunk& high, int lane) noexcept
                {
                    const std::uint32_t shift = static_cast<std::uint32_t>(lane & 1) * 16u;
                    const std::uint32_t first = (low[lane >> 1] >> shift) & 0xFFFFu;
                    const std::uint32_t second = (high[lane >> 1] >> shift) & 0xFFFFu;
                    return first | (second << 16);
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
