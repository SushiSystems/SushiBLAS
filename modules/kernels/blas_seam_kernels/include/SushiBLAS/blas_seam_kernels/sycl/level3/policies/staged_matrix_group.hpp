/**************************************************************************/
/* staged_matrix_group.hpp                                                */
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
 * @file staged_matrix_group.hpp
 * @brief Declares a work-group that sums a block from a stage and a matrix unit.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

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
                 * @brief Holds the local memory of one work-group: the stages, and in the same
                 *        bytes the windows a unit writes its sums through.
                 */
                template<typename Stage, typename Unit>
                union alignas(Unit::Block::K_ALIGNMENT) StagedMatrixLocal
                {
                    typename Stage::Tiles stages[Stage::K_STAGES];      /**< The K tiles. */
                    typename Unit::Window windows[Unit::K_SUB_GROUPS];  /**< One per sub-group. */
                };

                /**
                 * @brief Sums one block of C: a stage brings the K tiles, a unit multiplies them.
                 * @tparam Stage A NvptxCpAsyncStage or PrefetchStage.
                 * @tparam Unit Has `Block`, `Accumulators`, `Window`, `K_SUB_GROUPS`,
                 *         `K_WINDOWED`, `clear`, `multiply` and `finish`.
                 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
                 */
                template<typename Stage, typename Unit>
                class StagedMatrixGroup
                {
                    public:
                        using Block = typename Unit::Block;           /**< The block of C. */
                        using Local = StagedMatrixLocal<Stage, Unit>; /**< The local memory. */

                        /** @brief Holds what one work-item keeps in registers. */
                        struct Registers
                        {
                            typename Unit::Accumulators sums; /**< Its sums of the block. */
                            typename Stage::Share next;       /**< Its share of the next tile. */
                        };

                        /** @brief Binds @p item's work-group and its local memory to a block. */
                        SUSHIBLAS_ALWAYS_INLINE StagedMatrixGroup(
                            const sycl::nd_item<3>& item, Local& local,
                            const typename Stage::Task& task) noexcept
                            : item_(item), local_(local), depth_end_(task.depth.end),
                              stage_(item, local.stages, task), unit_(item)
                        {

                        }

                        /** @brief Clears the sums and stages the first K tile. */
                        SUSHIBLAS_ALWAYS_INLINE void open(Registers& held)
                        {
                            unit_.clear(held.sums);
                            stage_.open(held.next);
                        }

                        /** @brief Starts bringing the K tiles after the one at @p k0. */
                        SUSHIBLAS_ALWAYS_INLINE void fetch_ahead(int64_t k0, Registers& held)
                        {
                            stage_.fetch_ahead(k0, held.next);
                        }

                        /** @brief Adds the products of the K tile at @p k0, 16 K-steps a time. */
                        SUSHIBLAS_ALWAYS_INLINE void multiply(int64_t k0, Registers& held) const
                        {
                            unit_.multiply(stage_.tile_a(), stage_.tile_b(), 0, held.sums);
                            if (k0 + Block::K_FRAGMENT < depth_end_)
                                unit_.multiply(stage_.tile_a(), stage_.tile_b(), 1, held.sums);
                        }

                        /** @brief Makes the K tile after the one at @p k0 current. */
                        SUSHIBLAS_ALWAYS_INLINE void advance(int64_t k0, Registers& held)
                        {
                            stage_.advance(k0, held.next);
                        }

                        /**
                         * @brief Hands @p emit, a MatrixBlockEmitter, each element of the block
                         *        this item holds.
                         */
                        template<typename Emit>
                        SUSHIBLAS_ALWAYS_INLINE void finish(Registers& held, const Emit& emit) const
                        {
                            // The windows overlay stages other sub-groups may still read.
                            if constexpr (Unit::K_WINDOWED)
                                sycl::group_barrier(item_.get_group());
                            unit_.finish(local_.windows, held.sums, emit);
                        }

                    private:
                        /// @brief The work-item.
                        const sycl::nd_item<3>& item_;

                        /// @brief The group's local memory.
                        Local& local_;

                        /// @brief The K-step after the last one to sum.
                        int64_t depth_end_;

                        /// @brief Brings the K tiles.
                        Stage stage_;

                        /// @brief Multiplies them.
                        Unit unit_;
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
