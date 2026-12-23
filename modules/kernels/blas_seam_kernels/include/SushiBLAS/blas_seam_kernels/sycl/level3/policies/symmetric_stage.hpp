/**************************************************************************/
/* symmetric_stage.hpp                                                    */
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
 * @file symmetric_stage.hpp
 * @brief Declares the stage that expands one triangle of a symmetric operand into a tile.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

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
                 * @brief Stages a FLOAT32 operand read through one stored triangle: by 16-byte
                 *        loads where the tile lies wholly on one side of the diagonal, else by
                 *        element.
                 * @tparam Layout A TiledOperandLayout.
                 * @tparam Access Has `stored`, `upper` and `at(p, row, col)`, as SymmetricAccess.
                 */
                template<typename Layout, typename Access>
                struct SymmetricStage
                {
                    using Fragment = sycl::vec<float, 4>; /**< Four units of the tile. */

                    /** @brief How the share reaches local memory. */
                    static constexpr StageTransfer K_TRANSFER = StageTransfer::Blocking;

                    TiledOperandBlock<float, Access> operand; /**< What is staged. */

                    /** @brief Writes item @p tid's share of the tile at @p k0 into a stage. */
                    template<typename Tile>
                    SUSHIBLAS_ALWAYS_INLINE void load(const Tile& tile, int stage, int64_t k0,
                                                      int tid,
                                                      Fragment (&)[Layout::K_LOADS]) const noexcept
                    {
                        const Access& access = operand.access;
                        const int64_t lead =
                            (access.stored.row == 1) ? access.stored.col : access.stored.row;
                        const bool aligned =
                            ((reinterpret_cast<std::uintptr_t>(operand.data) & 15u) == 0u) &&
                            ((lead & 3) == 0) && ((operand.edge_end & 3) == 0) &&
                            ((operand.depth_end & 3) == 0);
                        const bool before = operand.edge0 + Layout::K_EDGE <= k0;
                        const bool after = operand.edge0 >= k0 + Layout::K_DEPTH;
                        const bool stored = access.upper ? before : after;
                        const bool mirrored = access.upper ? after : before;
                        const int base = stage * Layout::K_FRAGMENTS;

                        if (aligned && (stored || mirrored))
                        {
                            const bool edge_contiguous =
                                stored ? (access.stored.row == 1) : (access.stored.col == 1);
                            if (edge_contiguous)
                                load_along_edge(tile, base, k0, tid, lead);
                            else
                                load_along_depth(tile, base, k0, tid, lead);
                            return;
                        }

#if defined(__clang__)
                        #pragma clang loop unroll(disable)
#endif
                        for (int i = 0; i < Layout::K_LOADS; ++i)
                        {
                            const TiledRun at =
                                Layout::template run_of<TileOrder::EdgeContiguous>(tid, i);
                            const int64_t k = k0 + at.k;
                            Fragment run(0.0f);
                            if (k < operand.depth_end)
                            {
                                const int64_t e = operand.edge0 + at.e;
                                const int64_t end = operand.edge_end;
                                if (e + 0 < end) run[0] = access.at(operand.data, e + 0, k);
                                if (e + 1 < end) run[1] = access.at(operand.data, e + 1, k);
                                if (e + 2 < end) run[2] = access.at(operand.data, e + 2, k);
                                if (e + 3 < end) run[3] = access.at(operand.data, e + 3, k);
                            }
                            tile[static_cast<std::size_t>(
                                base + Layout::fragment_of(at.e, at.k))] = run;
                        }
                    }

                    /** @brief Does nothing: load writes local memory itself. */
                    template<typename Tile>
                    SUSHIBLAS_ALWAYS_INLINE void store(
                        const Tile&, int, int, const Fragment (&)[Layout::K_LOADS]) const noexcept
                    {

                    }

                    private:
                        /** @brief Stages a tile whose stored lines run along the edge. */
                        template<typename Tile>
                        SUSHIBLAS_ALWAYS_INLINE void load_along_edge(const Tile& tile, int base,
                                                                     int64_t k0, int tid,
                                                                     int64_t lead) const noexcept
                        {
#if defined(__clang__)
                            #pragma clang loop unroll(disable)
#endif
                            for (int i = 0; i < Layout::K_LOADS; ++i)
                            {
                                const TiledRun at =
                                    Layout::template run_of<TileOrder::EdgeContiguous>(tid, i);
                                const int64_t e = operand.edge0 + at.e;
                                const int64_t k = k0 + at.k;
                                const int fragment = base + Layout::fragment_of(at.e, at.k);
                                tile[static_cast<std::size_t>(fragment)] =
                                    (e < operand.edge_end && k < operand.depth_end)
                                        ? *reinterpret_cast<const Fragment*>(operand.data + e +
                                                                             k * lead)
                                        : Fragment(0.0f);
                            }
                        }

                        /** @brief Stages a tile whose stored lines run along the depth. */
                        template<typename Tile>
                        SUSHIBLAS_ALWAYS_INLINE void load_along_depth(const Tile& tile, int base,
                                                                      int64_t k0, int tid,
                                                                      int64_t lead) const noexcept
                        {
#if defined(__clang__)
                            #pragma clang loop unroll(disable)
#endif
                            for (int i = 0; i < Layout::K_LOADS; ++i)
                            {
                                const TiledRun at =
                                    Layout::template run_of<TileOrder::DepthContiguous>(tid, i);
                                const int64_t e = operand.edge0 + at.e;
                                const int64_t k = k0 + at.k;
                                const Fragment run =
                                    (e < operand.edge_end && k < operand.depth_end)
                                        ? *reinterpret_cast<const Fragment*>(operand.data +
                                                                             e * lead + k)
                                        : Fragment(0.0f);
                                const int first = base + Layout::fragment_of(at.e, at.k);
                                const int lane = at.e & 3;
                                tile[static_cast<std::size_t>(first + 0 * Layout::K_STEP)][lane] =
                                    run[0];
                                tile[static_cast<std::size_t>(first + 1 * Layout::K_STEP)][lane] =
                                    run[1];
                                tile[static_cast<std::size_t>(first + 2 * Layout::K_STEP)][lane] =
                                    run[2];
                                tile[static_cast<std::size_t>(first + 3 * Layout::K_STEP)][lane] =
                                    run[3];
                            }
                        }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
