/**************************************************************************/
/* nvptx_mma_warp.hpp                                                     */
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
 * @file nvptx_mma_warp.hpp
 * @brief Declares the warp that multiplies staged HALF tiles with ldmatrix and mma.sync.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/NVIDIA_AMD_KERNELS.md
 */

#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/matrix_fragment_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_tile_layout.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Loads four 8 x 8 HALF tiles from the 16-byte rows the lanes of a warp
                 *        point at, each transposed when Transposed holds.
                 * @pre The pass is NVPTX for sm_75 or newer; another one gets zeros.
                 */
                template<bool Transposed>
                SUSHIBLAS_ALWAYS_INLINE inline void ldmatrix_x4(std::uint32_t (&r)[4],
                                                                const void* row) noexcept
                {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__) && defined(__SYCL_CUDA_ARCH__) && \
    (__SYCL_CUDA_ARCH__ >= 750)
                    if constexpr (Transposed)
                        asm volatile(
                            "{\n\t"
                            ".reg .u64 smem_off;\n\t"
                            "cvta.to.shared.u64 smem_off, %4;\n\t"
                            "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                            "{%0, %1, %2, %3}, [smem_off];\n\t"
                            "}\n"
                            : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                            : "l"(row));
                    else
                        asm volatile(
                            "{\n\t"
                            ".reg .u64 smem_off;\n\t"
                            "cvta.to.shared.u64 smem_off, %4;\n\t"
                            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                            "{%0, %1, %2, %3}, [smem_off];\n\t"
                            "}\n"
                            : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                            : "l"(row));
#else
                    r[0] = r[1] = r[2] = r[3] = 0u;
                    static_cast<void>(row);
#endif
                }

                /**
                 * @brief Sums one warp's part of a block with 16 x 8 x 16 products.
                 * @tparam BlockT A GemmMatrixBlock.
                 * @tparam LayoutA The SwizzledTileLayout of op(A); @tparam LayoutB of op(B).
                 * @tparam Multiply Has `add(float (&)[4], a[4], b[2])`, which adds one product of
                 *         the ldmatrix registers of a 16 x 16 and an 8 x 16 fragment.
                 */
                template<typename BlockT, typename LayoutA, typename LayoutB, typename Multiply>
                class NvptxMmaWarp
                {
                    public:
                        using Block = BlockT;                      /**< The block of C. */
                        using Grid = MatrixSubGroupGrid<Block, 32>; /**< Where the warps lie. */

                        /** @brief Warps of the work-group. */
                        static constexpr int K_SUB_GROUPS = Grid::K_SUB_GROUPS;

                        /** @brief Whether finish writes the sums through a window. */
                        static constexpr bool K_WINDOWED = false;

                        /** @brief Products of one warp along M. */
                        static constexpr int K_ROWS = Grid::K_BLOCK_M / 16;

                        /** @brief Products of one warp along N. */
                        static constexpr int K_COLS = Grid::K_BLOCK_N / 8;

                        /** @brief Holds nothing: each lane knows where its sums lie. */
                        struct Window
                        {

                        };

                        /** @brief Holds one lane's sums: four of each 16 x 8 product. */
                        struct Accumulators
                        {
                            /** @brief The sums, in the order MmaAccumulatorLanes gives. */
                            float values[K_ROWS][K_COLS][MmaAccumulatorLanes::K_VALUES];
                        };

                        /** @brief Reads where @p item's warp lies in the block. */
                        SUSHIBLAS_ALWAYS_INLINE explicit NvptxMmaWarp(
                            const sycl::nd_item<3>& item) noexcept
                        {
                            const sycl::sub_group warp = item.get_sub_group();
                            const int id = static_cast<int>(warp.get_group_linear_id());
                            lane_ = static_cast<int>(warp.get_local_linear_id());
                            row_ = Grid::row_of(id);
                            col_ = Grid::col_of(id);
                        }

                        /** @brief Sets every sum to zero. */
                        SUSHIBLAS_ALWAYS_INLINE void clear(Accumulators& sums) const noexcept
                        {
                            #pragma unroll
                            for (int i = 0; i < K_ROWS; ++i)
                                #pragma unroll
                                for (int j = 0; j < K_COLS; ++j)
                                    #pragma unroll
                                    for (int v = 0; v < MmaAccumulatorLanes::K_VALUES; ++v)
                                        sums.values[i][j][v] = 0.0f;
                        }

                        /**
                         * @brief Adds the products of K-steps 16 * @p half to 16 * @p half + 15 of
                         *        the staged tiles; each load of op(A) overlaps the products of the
                         *        row before it.
                         */
                        SUSHIBLAS_ALWAYS_INLINE void multiply(const sycl::half* a,
                                                              const sycl::half* b, int half,
                                                              Accumulators& sums) const noexcept
                        {
                            std::uint32_t second[K_COLS / 2][4];
                            std::uint32_t first[2][4];

                            #pragma unroll
                            for (int j = 0; j < K_COLS / 2; ++j)
                                load<LdmatrixSecond, LayoutB>(second[j], b, col_ + j * 16, half);
                            load<LdmatrixFirst, LayoutA>(first[0], a, row_, half);

                            #pragma unroll
                            for (int i = 0; i < K_ROWS; ++i)
                            {
                                if (i + 1 < K_ROWS)
                                    load<LdmatrixFirst, LayoutA>(first[(i + 1) & 1], a,
                                                                 row_ + (i + 1) * 16, half);
                                #pragma unroll
                                for (int j = 0; j < K_COLS; ++j)
                                    Multiply::add(sums.values[i][j], first[i & 1],
                                                  &second[j / 2][(j % 2) * 2]);
                            }
                        }

                        /** @brief Hands @p emit each sum this lane holds. */
                        template<typename Emit>
                        SUSHIBLAS_ALWAYS_INLINE void finish(const Window*, const Accumulators& sums,
                                                            const Emit& emit) const
                        {
                            #pragma unroll
                            for (int i = 0; i < K_ROWS; ++i)
                                #pragma unroll
                                for (int j = 0; j < K_COLS; ++j)
                                    #pragma unroll
                                    for (int v = 0; v < MmaAccumulatorLanes::K_VALUES; ++v)
                                        emit(row_ + i * 16 + MmaAccumulatorLanes::row_of(lane_, v),
                                             col_ + j * 8 + MmaAccumulatorLanes::col_of(lane_, v),
                                             sums.values[i][j][v]);
                        }

                    private:
                        /** @brief Loads the 16 x 16 fragment at edge element @p edge0 of a tile. */
                        template<typename Lanes, typename Layout>
                        SUSHIBLAS_ALWAYS_INLINE void load(std::uint32_t (&r)[4],
                                                          const sycl::half* tile, int edge0,
                                                          int half) const noexcept
                        {
                            const MatrixTilePoint at =
                                Lanes::template point_of<Layout::Share::K_ORDER>(edge0, half,
                                                                                 lane_);
                            ldmatrix_x4<!Layout::Share::K_DEPTH>(
                                r, tile + Layout::offset_of(at.line, at.chunk));
                        }

                        /// @brief The lane.
                        int lane_;

                        /// @brief The first row of the warp inside the block.
                        int row_;

                        /// @brief The first column of the warp inside the block.
                        int col_;
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
