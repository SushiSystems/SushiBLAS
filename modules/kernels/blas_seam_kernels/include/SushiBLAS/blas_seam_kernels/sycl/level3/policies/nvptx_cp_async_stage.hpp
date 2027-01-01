/**************************************************************************/
/* nvptx_cp_async_stage.hpp                                               */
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
 * @file nvptx_cp_async_stage.hpp
 * @brief Declares the three-stage pipeline of HALF K tiles that cp.async fills.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/NVIDIA_AMD_KERNELS.md
 */

#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_tile_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_block_task.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/nvptx_cp_async.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Stages the K tiles of a block in three rotating stages: the group
                 *        multiplies one, the next is resident and the one after is in flight.
                 * @tparam Block A GemmMatrixBlock; @tparam TileLayoutA The layout of op(A) in a
                 *         stage; @tparam TileLayoutB The layout of op(B).
                 * @tparam TaskT A MatrixBlockTaskOf.
                 */
                template<typename Block, typename TileLayoutA, typename TileLayoutB,
                         typename TaskT = MatrixBlockTask>
                class NvptxCpAsyncStage
                {
                    public:
                        using LayoutA = TileLayoutA; /**< Where op(A) lies in a stage. */
                        using LayoutB = TileLayoutB; /**< Where op(B) lies in a stage. */
                        using Task = TaskT;          /**< The operands of a block. */

                        /** @brief Stages of the pipeline. */
                        static constexpr int K_STAGES = 3;

                        /** @brief Holds one staged K tile of both operands. */
                        struct Tiles
                        {
                            sycl::half a[LayoutA::K_ELEMENTS]; /**< op(A). */
                            sycl::half b[LayoutB::K_ELEMENTS]; /**< op(B). */
                        };

                        /** @brief Holds nothing: a copy goes to local memory without registers. */
                        struct Share
                        {

                        };

                        /** @brief Binds the stages of @p item's work-group to a block. */
                        SUSHIBLAS_ALWAYS_INLINE NvptxCpAsyncStage(
                            const sycl::nd_item<3>& item, Tiles* stages,
                            const Task& task) noexcept
                            : item_(item), stages_(stages), task_(task),
                              tid_(static_cast<int>(item.get_local_id(2)))
                        {

                        }

                        /** @brief Stages the first K tile and starts the second. */
                        SUSHIBLAS_ALWAYS_INLINE void open(Share&) const
                        {
                            const int64_t begin = task_.depth.begin;
                            if (begin < task_.depth.end)
                            {
                                issue(0, begin);
                                cp_async_commit();
                                if (begin + Block::K_TILE_K < task_.depth.end)
                                    issue(1, begin + Block::K_TILE_K);
                                cp_async_commit();
                                cp_async_wait<1>();
                                sycl::group_barrier(item_.get_group());
                            }
                        }

                        /** @brief Starts the K tile two after the one at @p k0. */
                        SUSHIBLAS_ALWAYS_INLINE void fetch_ahead(int64_t k0, Share&) const
                        {
                            const int64_t ahead = k0 + 2 * Block::K_TILE_K;
                            if (ahead < task_.depth.end)
                            {
                                issue(write_, ahead);
                                cp_async_commit();
                            }
                            else if (k0 + Block::K_TILE_K < task_.depth.end)
                            {
                                // An empty group stays in flight, so wait<1> ends the next tile's.
                                cp_async_commit();
                            }
                        }

                        /** @brief Waits for the K tile after @p k0's and makes it current. */
                        SUSHIBLAS_ALWAYS_INLINE void advance(int64_t k0, const Share&)
                        {
                            if (k0 + Block::K_TILE_K < task_.depth.end)
                            {
                                cp_async_wait<1>();
                                sycl::group_barrier(item_.get_group());
                                current_ = current_ == 2 ? 0 : current_ + 1;
                                write_ = write_ == 2 ? 0 : write_ + 1;
                            }
                            else
                            {
                                cp_async_wait<0>();
                            }
                        }

                        /** @brief Returns the current tile of op(A). */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE const sycl::half* tile_a() const
                            noexcept
                        {
                            return stages_[current_].a;
                        }

                        /** @brief Returns the current tile of op(B). */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE const sycl::half* tile_b() const
                            noexcept
                        {
                            return stages_[current_].b;
                        }

                    private:
                        /** @brief Starts this item's copies of the K tile at @p k0 into a stage. */
                        SUSHIBLAS_ALWAYS_INLINE void issue(int stage, int64_t k0) const
                        {
                            issue_operand<LayoutA>(stages_[stage].a, task_.a, k0);
                            issue_operand<LayoutB>(stages_[stage].b, task_.b, k0);
                        }

                        /** @brief Starts this item's copies of one operand, zeros past an edge. */
                        template<typename Layout, typename Operand>
                        SUSHIBLAS_ALWAYS_INLINE void issue_operand(sycl::half* tile,
                                                                   const Operand& operand,
                                                                   int64_t k0) const
                        {
                            using Loads = typename Layout::Share;
                            #pragma unroll
                            for (int load = 0; load < Loads::K_LOADS; ++load)
                            {
                                const MatrixTileChunk at = Loads::chunk_of(tid_, load);
                                const int64_t e = operand.edge0 + at.e;
                                const int64_t k = k0 + at.k;
                                const std::uint32_t bytes = Indexing::half_chunk_bytes(
                                    Loads::rest_of(e, k, operand.edge_end, task_.depth.end));
                                const MatrixChunkSource source = operand.chunk(e, k, bytes);
                                cp_async_16_bytes(tile + Layout::offset_of(at.line, at.chunk),
                                                  source.data, source.bytes);
                            }
                        }

                        /// @brief The work-item whose group owns the stages.
                        const sycl::nd_item<3>& item_;

                        /// @brief The K_STAGES stages in local memory.
                        Tiles* stages_;

                        /// @brief The block and its operands.
                        const Task& task_;

                        /// @brief The work-item's id in its group.
                        int tid_;

                        /// @brief The stage the group multiplies from.
                        int current_ = 0;

                        /// @brief The stage the next copies fill.
                        int write_ = 2;
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
