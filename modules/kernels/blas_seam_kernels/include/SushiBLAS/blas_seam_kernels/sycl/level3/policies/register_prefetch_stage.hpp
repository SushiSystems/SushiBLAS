/**************************************************************************/
/* register_prefetch_stage.hpp                                            */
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
 * @file register_prefetch_stage.hpp
 * @brief Declares the stage that holds an item's share of the next operand tile in registers.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tiled_operand_layout.hpp>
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
                 * @brief Stages a strided operand by loads into registers, which go to local
                 *        memory after the item has read the current stage.
                 * @tparam Layout A TiledOperandLayout.
                 * @tparam Fetch FloatRunFetch or HalfPairFetch, which reads one run.
                 * @tparam Order The axis along which the operand is contiguous.
                 */
                template<typename Layout, typename Fetch, TileOrder Order>
                struct RegisterPrefetchStage
                {
                    using Element = typename Fetch::Element;   /**< An operand element. */
                    using Fragment = typename Fetch::Fragment; /**< Four units of the tile. */

                    /** @brief How the share reaches local memory. */
                    static constexpr StageTransfer K_TRANSFER = StageTransfer::Registers;

                    TiledOperandBlock<Element, OperandAccess> operand; /**< What is staged. */

                    /** @brief Loads item @p tid's share of the tile at @p k0 into @p held. */
                    template<typename Tile>
                    SUSHIBLAS_ALWAYS_INLINE void load(const Tile&, int, int64_t k0, int tid,
                                                      Fragment (&held)[Layout::K_LOADS]) const
                        noexcept
                    {
                        #pragma unroll
                        for (int i = 0; i < Layout::K_LOADS; ++i)
                        {
                            const TiledRun at = Layout::template run_of<Order>(tid, i);
                            const int64_t e = operand.edge0 + at.e;
                            const int64_t k = k0 + at.k * Fetch::K_STEPS;
                            if constexpr (Order == TileOrder::EdgeContiguous)
                                held[i] = Fetch::along_edge(operand, e, k);
                            else
                                held[i] = Fetch::along_depth(operand, e, k);
                        }
                    }

                    /** @brief Writes the share @p held into stage @p stage of the tile. */
                    template<typename Tile>
                    SUSHIBLAS_ALWAYS_INLINE void store(
                        const Tile& tile, int stage, int tid,
                        const Fragment (&held)[Layout::K_LOADS]) const noexcept
                    {
                        #pragma unroll
                        for (int i = 0; i < Layout::K_LOADS; ++i)
                        {
                            const TiledRun at = Layout::template run_of<Order>(tid, i);
                            if constexpr (Order == TileOrder::EdgeContiguous)
                                tile[static_cast<std::size_t>(
                                    stage * Layout::K_FRAGMENTS +
                                    Layout::fragment_of(at.e, at.k))] = held[i];
                            else
                            {
                                #pragma unroll
                                for (int l = 0; l < 4; ++l)
                                    tile[static_cast<std::size_t>(
                                        stage * Layout::K_FRAGMENTS +
                                        Layout::fragment_of(at.e, at.k + l))][at.e & 3] =
                                        held[i][l];
                            }
                        }
                    }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
