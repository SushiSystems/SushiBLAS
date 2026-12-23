/**************************************************************************/
/* paired_tile.hpp                                                        */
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
 * @file paired_tile.hpp
 * @brief Declares how an operand is staged in local memory as pairs of neighbouring K-steps.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/matrix_tile_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/half_chunk.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_block_task.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Stages one operand of either order into a pair layout: 16-byte loads, then
                 *        16-byte stores where four pairs stay adjacent and 4-byte stores elsewhere.
                 * @tparam PairLayout DepthPairLayout<Edge> or PackedPairLayout<Edge>.
                 */
                template<int Edge, TileOrder Order, typename PairLayout>
                struct PairedTile
                {
                    using Layout = PairLayout; /**< Where a pair of K-steps lies. */

                    /** @brief Whether neighbouring K-steps are adjacent in global memory. */
                    static constexpr bool K_DEPTH = Order == TileOrder::DepthContiguous;

                    /** @brief 16-byte loads one work-item holds. */
                    static constexpr int K_CHUNKS = Edge / 32;

                    /** @brief Reads item @p tid's share of the tile at @p k0 into registers. */
                    SUSHIBLAS_ALWAYS_INLINE static void fetch(const MatrixOperand& operand,
                                                              int64_t k0, int64_t k_end, int tid,
                                                              HalfChunk (&held)[K_CHUNKS]) noexcept
                    {
                        #pragma unroll
                        for (int load = 0; load < K_CHUNKS; ++load)
                        {
                            const Origin at = origin_of(tid, load);
                            const int64_t e = operand.edge0 + at.e;
                            const int64_t k = k0 + at.k;
                            const int64_t rest =
                                Share::rest_of(e, k, operand.edge_end, k_end);
                            held[load] =
                                load_half_chunk(rest > 0 ? operand.at(e, k) : operand.data, rest);
                        }
                    }

                    /** @brief Writes item @p tid's share into the tile. */
                    SUSHIBLAS_ALWAYS_INLINE static void deposit(
                        sycl::half* tile, int tid, const HalfChunk (&held)[K_CHUNKS]) noexcept
                    {
                        if constexpr (K_DEPTH)
                        {
                            #pragma unroll
                            for (int load = 0; load < K_CHUNKS; ++load)
                            {
                                const Origin at = origin_of(tid, load);
                                store_pairs<0, 1>(tile, at.e, at.k / 2, held[load]);
                            }
                        }
                        else
                        {
                            #pragma unroll
                            for (int load = 0; load < K_CHUNKS; load += 2)
                            {
                                const Origin at = origin_of(tid, load);
                                store_pairs<1, 0>(tile, at.e, at.k / 2,
                                                  interleaved(held[load], held[load + 1], 0));
                                store_pairs<1, 0>(tile, at.e + 4, at.k / 2,
                                                  interleaved(held[load], held[load + 1], 4));
                            }
                        }
                    }

                    private:
                        /** @brief Names the edges an operand of this order runs its loads along. */
                        using Share = MatrixTileShare<Edge, Order>;

                        /** @brief Holds the first element of one load. */
                        struct Origin
                        {
                            int e; /**< Edge element. */
                            int k; /**< K-step. */
                        };

                        /**
                         * @brief Returns the first element of load @p load of item @p tid; in an
                         *        edge-contiguous operand loads 2t and 2t + 1 are the two K-steps
                         *        of one pair.
                         */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr Origin origin_of(
                            int tid, int load) noexcept
                        {
                            if constexpr (K_DEPTH)
                            {
                                const MatrixTileChunk at = Share::chunk_of(tid, load);
                                return Origin{at.e, at.k};
                            }
                            else
                            {
                                const MatrixTilePair at =
                                    MatrixPairShare<Edge>::pair_of(tid, load / 2);
                                return Origin{at.e, 2 * at.p + load % 2};
                            }
                        }

                        /** @brief Returns the pairs of edge elements @p first to first + 3. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static HalfChunk interleaved(
                            const HalfChunk& even, const HalfChunk& odd, int first) noexcept
                        {
                            return HalfChunk(pair_halves(even, odd, first),
                                             pair_halves(even, odd, first + 1),
                                             pair_halves(even, odd, first + 2),
                                             pair_halves(even, odd, first + 3));
                        }

                        /**
                         * @brief Writes four pairs, the i-th at (e + i * StepE, p + i * StepP), in
                         *        one store when the layout keeps that axis adjacent.
                         */
                        template<int StepE, int StepP>
                        SUSHIBLAS_ALWAYS_INLINE static void store_pairs(
                            sycl::half* tile, int e, int p, const HalfChunk& pairs) noexcept
                        {
                            if constexpr ((StepP == 1) == Layout::K_DEPTH)
                                *reinterpret_cast<HalfChunk*>(tile + Layout::offset_of(e, p)) =
                                    pairs;
                            else
                            {
                                #pragma unroll
                                for (int i = 0; i < 4; ++i)
                                    *reinterpret_cast<std::uint32_t*>(
                                        tile + Layout::offset_of(e + i * StepE, p + i * StepP)) =
                                        pairs[i];
                            }
                        }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
