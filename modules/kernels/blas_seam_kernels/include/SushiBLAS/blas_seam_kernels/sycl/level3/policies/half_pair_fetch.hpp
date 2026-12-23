/**************************************************************************/
/* half_pair_fetch.hpp                                                    */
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
 * @file half_pair_fetch.hpp
 * @brief Declares the read of HALF operands as pairs of neighbouring K-steps.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/NVIDIA_AMD_KERNELS.md
 */

#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/half_chunk.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/tiled_operand.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Reads a run of a strided HALF operand for RegisterPrefetchStage. A unit is
                 *        the halves of K-steps k and k + 1, k in its lower 16 bits.
                 * @pre A depth-contiguous operand is 16-byte aligned at each multiple of 8 K-steps,
                 *      an edge-contiguous one 8-byte aligned at each multiple of 4 edge elements.
                 */
                struct HalfPairFetch
                {
                    using Element = sycl::half;       /**< An element of the operand. */
                    using Fragment = HalfChunk;       /**< Four units of the tile. */
                    static constexpr int K_STEPS = 2; /**< K-steps of one unit. */

                    /** @brief Names the part of the operand a block reads. */
                    using Block = TiledOperandBlock<sycl::half, OperandAccess>;

                    /** @brief Returns the units of edge elements e to e + 3 at K-steps k, k + 1. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static Fragment along_edge(
                        const Block& operand, int64_t e, int64_t k) noexcept
                    {
                        const HalfQuad low = quad_at(operand, e, k);
                        const HalfQuad high = quad_at(operand, e, k + 1);
                        Fragment units;
                        #pragma unroll
                        for (int lane = 0; lane < 4; ++lane)
                        {
                            const std::uint32_t shift = static_cast<std::uint32_t>(lane & 1) * 16u;
                            const std::uint32_t first = (low[lane >> 1] >> shift) & 0xFFFFu;
                            const std::uint32_t second = (high[lane >> 1] >> shift) & 0xFFFFu;
                            units[lane] = first | (second << 16);
                        }
                        return units;
                    }

                    /** @brief Returns the units of K-steps k to k + 7 at edge element @p e. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static Fragment along_depth(
                        const Block& operand, int64_t e, int64_t k) noexcept
                    {
                        const int64_t rest = e < operand.edge_end ? operand.depth_end - k : 0;
                        return load_half_chunk(
                            rest > 0 ? operand.data + operand.access.index(e, k) : operand.data,
                            rest);
                    }

                    private:
                        /** @brief Names 4 halves as two 32-bit words. */
                        using HalfQuad = sycl::vec<std::uint32_t, 2>;

                        /** @brief Returns edge elements e to e + 3 of K-step @p k. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static HalfQuad quad_at(
                            const Block& operand, int64_t e, int64_t k) noexcept
                        {
                            const int64_t rest = k < operand.depth_end ? operand.edge_end - e : 0;
                            const sycl::half* src =
                                rest > 0 ? operand.data + operand.access.index(e, k) : operand.data;
                            if (rest >= 4)
                                return *reinterpret_cast<const HalfQuad*>(src);
                            HalfQuad words(0u);
                            #pragma unroll
                            for (int lane = 0; lane < 4; ++lane)
                            {
                                if (lane < rest)
                                    words[lane >> 1] |=
                                        static_cast<std::uint32_t>(
                                            sycl::bit_cast<std::uint16_t>(src[lane]))
                                        << (static_cast<std::uint32_t>(lane & 1) * 16u);
                            }
                            return words;
                        }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
