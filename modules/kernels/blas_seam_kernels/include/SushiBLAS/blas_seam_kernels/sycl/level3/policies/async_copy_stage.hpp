/**************************************************************************/
/* async_copy_stage.hpp                                                   */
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
 * @file async_copy_stage.hpp
 * @brief Declares the stage that fills an operand tile with cp.async.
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
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/nvptx_cp_async.hpp>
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
                 * @brief Copies the four floats from @p src to @p dst asynchronously in copies
                 *        of @p width floats, zero-filling a copy whose first float lies at or past
                 *        @p limit, or every copy when @p line_ok is false.
                 * @pre As load_float_run; @p base is a valid address the zero-filled copies name.
                 */
                SUSHIBLAS_ALWAYS_INLINE inline void cp_async_float_run(
                    sycl::vec<float, 4>* dst, const float* src, const float* base, int64_t first,
                    int64_t limit, bool line_ok, int width) noexcept
                {
                    if (width == 4)
                    {
                        const bool ok = line_ok && first < limit;
                        cp_async_16(dst, ok ? src : base, ok);
                        return;
                    }
                    float* lanes = reinterpret_cast<float*>(dst);
                    if (width == 2)
                    {
                        #pragma unroll
                        for (int j = 0; j < 2; ++j)
                        {
                            const bool ok = line_ok && first + 2 * j < limit;
                            cp_async_bytes<8>(lanes + 2 * j, ok ? src + 2 * j : base, ok);
                        }
                        return;
                    }
                    #pragma unroll
                    for (int l = 0; l < 4; ++l)
                    {
                        const bool ok = line_ok && first + l < limit;
                        cp_async_bytes<4>(lanes + l, ok ? src + l : base, ok);
                    }
                }

                /**
                 * @brief Stages an edge-contiguous FLOAT32 operand by asynchronous copies, which
                 *        the kernel commits and waits for.
                 * @tparam Layout A TiledOperandLayout.
                 * @tparam FullWidth Whether every copy moves 4 floats; else the width decides.
                 * @pre K_HAS_CP_ASYNC holds for the pass.
                 */
                template<typename Layout, bool FullWidth>
                struct AsyncCopyStage
                {
                    using Fragment = sycl::vec<float, 4>; /**< Four units of the tile. */

                    /** @brief How the share reaches local memory. */
                    static constexpr StageTransfer K_TRANSFER = StageTransfer::AsyncCopy;

                    TiledOperandBlock<float, OperandAccess> operand; /**< What is staged. */

                    /** @brief Starts item @p tid's copies of the tile at @p k0 into a stage. */
                    template<typename Tile>
                    SUSHIBLAS_ALWAYS_INLINE void load(const Tile& tile, int stage, int64_t k0,
                                                      int tid,
                                                      Fragment (&)[Layout::K_LOADS]) const noexcept
                    {
                        #pragma unroll
                        for (int i = 0; i < Layout::K_LOADS; ++i)
                        {
                            const TiledRun at =
                                Layout::template run_of<TileOrder::EdgeContiguous>(tid, i);
                            const int64_t e = operand.edge0 + at.e;
                            const int64_t k = k0 + at.k;
                            const bool line_ok = k < operand.depth_end;
                            const bool ok = line_ok && e < operand.edge_end;
                            const float* src =
                                ok ? (operand.data + e + k * operand.access.col) : operand.data;
                            Fragment* dst = &tile[static_cast<std::size_t>(
                                stage * Layout::K_FRAGMENTS + Layout::fragment_of(at.e, at.k))];
                            if constexpr (FullWidth)
                                cp_async_16(dst, src, ok);
                            else
                                cp_async_float_run(dst, src, operand.data, e, operand.edge_end,
                                                   line_ok, operand.width);
                        }
                    }

                    /** @brief Does nothing: a copy writes local memory itself. */
                    template<typename Tile>
                    SUSHIBLAS_ALWAYS_INLINE void store(
                        const Tile&, int, int, const Fragment (&)[Layout::K_LOADS]) const noexcept
                    {

                    }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
