/**************************************************************************/
/* prefetch_stage.hpp                                                     */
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
 * @file prefetch_stage.hpp
 * @brief Declares the two-stage pipeline that holds the next K tile in registers.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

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
                 * @brief Stages the K tiles of a block in two alternating stages: each item loads
                 *        its share of the next tile before the group multiplies the current one
                 *        and writes it after.
                 * @tparam Block A GemmMatrixBlock.
                 * @tparam TileA A NativeTile or PairedTile of op(A); @tparam TileB one of op(B).
                 */
                template<typename Block, typename TileA, typename TileB>
                class PrefetchStage
                {
                    public:
                        using LayoutA = typename TileA::Layout; /**< Where op(A) lies in a tile. */
                        using LayoutB = typename TileB::Layout; /**< Where op(B) lies in a tile. */
                        using Task = MatrixBlockTask;           /**< The operands of a block. */

                        /** @brief Stages of the pipeline. */
                        static constexpr int K_STAGES = 2;

                        /** @brief Holds one staged K tile of both operands. */
                        struct Tiles
                        {
                            sycl::half a[LayoutA::K_ELEMENTS]; /**< op(A). */
                            sycl::half b[LayoutB::K_ELEMENTS]; /**< op(B). */
                        };

                        /** @brief Holds one work-item's share of the next K tile. */
                        struct Share
                        {
                            HalfChunk a[TileA::K_CHUNKS]; /**< The loads of op(A). */
                            HalfChunk b[TileB::K_CHUNKS]; /**< The loads of op(B). */
                        };

                        /** @brief Binds the stages of @p item's work-group to a block. */
                        SUSHIBLAS_ALWAYS_INLINE PrefetchStage(const sycl::nd_item<3>& item,
                                                              Tiles* stages,
                                                              const Task& task) noexcept
                            : item_(item), stages_(stages), task_(task),
                              tid_(static_cast<int>(item.get_local_id(2)))
                        {

                        }

                        /** @brief Stages the first K tile of the block. */
                        SUSHIBLAS_ALWAYS_INLINE void open(Share& held) const
                        {
                            if (task_.depth.begin < task_.depth.end)
                            {
                                fetch(task_.depth.begin, held);
                                deposit(0, held);
                            }
                        }

                        /** @brief Loads the K tile after the one at @p k0 into registers. */
                        SUSHIBLAS_ALWAYS_INLINE void fetch_ahead(int64_t k0, Share& held) const
                        {
                            if (k0 + Block::K_TILE_K < task_.depth.end)
                                fetch(k0 + Block::K_TILE_K, held);
                        }

                        /** @brief Stages the K tile fetch_ahead loaded and makes it current. */
                        SUSHIBLAS_ALWAYS_INLINE void advance(int64_t k0, const Share& held)
                        {
                            if (k0 + Block::K_TILE_K < task_.depth.end)
                            {
                                current_ ^= 1;
                                deposit(current_, held);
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
                        /** @brief Loads this item's share of the K tile at @p k0. */
                        SUSHIBLAS_ALWAYS_INLINE void fetch(int64_t k0, Share& held) const
                        {
                            TileA::fetch(task_.a, k0, task_.depth.end, tid_, held.a);
                            TileB::fetch(task_.b, k0, task_.depth.end, tid_, held.b);
                        }

                        /** @brief Writes the held share into a stage and waits for the group's. */
                        SUSHIBLAS_ALWAYS_INLINE void deposit(int stage, const Share& held) const
                        {
                            TileA::deposit(stages_[stage].a, tid_, held.a);
                            TileB::deposit(stages_[stage].b, tid_, held.b);
                            sycl::group_barrier(item_.get_group());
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
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
