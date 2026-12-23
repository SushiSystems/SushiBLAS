/**************************************************************************/
/* matrix_fragment_layout.hpp                                             */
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
 * @file matrix_fragment_layout.hpp
 * @brief Declares which elements each lane of a matrix instruction loads and accumulates.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/matrix_tile_layout.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Lays the sub-groups of a 128-item work-group over a block of C.
         * @tparam Block A GemmMatrixBlock; @tparam Lanes Work-items of one sub-group.
         */
        template<typename Block, int Lanes>
        struct MatrixSubGroupGrid
        {
            static_assert(Lanes == 8 || Lanes == 16 || Lanes == 32 || Lanes == 64,
                          "a matrix unit runs at 8, 16, 32 or 64 lanes");

            /** @brief Sub-groups of the work-group. */
            static constexpr int K_SUB_GROUPS = Block::K_WG_ITEMS / Lanes;

            /** @brief Sub-groups side by side along N. */
            static constexpr int K_COLS = Lanes == 8 ? 4 : (Lanes == 64 ? 1 : 2);

            /** @brief Sub-groups one above the other along M. */
            static constexpr int K_ROWS = K_SUB_GROUPS / K_COLS;

            /** @brief Rows of C one sub-group owns. */
            static constexpr int K_BLOCK_M = Block::K_BLOCK_M / K_ROWS;

            /** @brief Columns of C one sub-group owns. */
            static constexpr int K_BLOCK_N = Block::K_BLOCK_N / K_COLS;

            /** @brief Returns the first row of sub-group @p id inside the block. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr int row_of(int id) noexcept
            {
                return (id / K_COLS) * K_BLOCK_M;
            }

            /** @brief Returns the first column of sub-group @p id inside the block. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr int col_of(int id) noexcept
            {
                return (id % K_COLS) * K_BLOCK_N;
            }
        };

        /** @brief Names a line of a staged tile and a chunk on it. */
        struct MatrixTilePoint
        {
            int line = 0;  /**< The line. */
            int chunk = 0; /**< The chunk on it. */
        };

        /**
         * @brief Maps a lane to the row `ldmatrix.x4` reads for it from a 16 x 16 fragment.
         *
         * Lanes 0, 8, 16 and 24 open the four 8 x 8 tiles that become registers 0 to 3.
         * @tparam EdgeBit The lane bit that selects the lower 8 edge elements: 3 puts both halves
         *         of the edge in registers 0 and 1, 4 both halves of the depth.
         */
        template<int EdgeBit>
        struct LdmatrixLanes
        {
            static_assert(EdgeBit == 3 || EdgeBit == 4, "lane bits 3 and 4 select a tile");

            /** @brief The lane bit that selects the later 8 K-steps. */
            static constexpr int K_DEPTH_BIT = EdgeBit == 3 ? 4 : 3;

            /**
             * @brief Returns the line and chunk lane @p lane points at, for the fragment whose
             *        first edge element is @p edge0 and whose K-steps start at 16 * @p half.
             * @pre @p edge0 is a multiple of 8.
             */
            template<TileOrder Order>
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr MatrixTilePoint point_of(
                int edge0, int half, int lane) noexcept
            {
                const int edge8 = (lane >> EdgeBit) & 1;
                const int depth8 = (lane >> K_DEPTH_BIT) & 1;
                const int row = lane & 7;
                if constexpr (Order == TileOrder::DepthContiguous)
                    return MatrixTilePoint{edge0 + edge8 * 8 + row, half * 2 + depth8};
                else
                    return MatrixTilePoint{half * 16 + depth8 * 8 + row, (edge0 >> 3) + edge8};
            }
        };

        /** @brief Names the lanes that load the first operand of `mma.sync`, 16 rows of op(A). */
        using LdmatrixFirst = LdmatrixLanes<3>;

        /** @brief Names the lanes that load the second operand, two runs of 8 columns of op(B). */
        using LdmatrixSecond = LdmatrixLanes<4>;

        /** @brief Maps the four FLOAT32 a lane holds of a 16 x 8 `mma.sync` result to it. */
        struct MmaAccumulatorLanes
        {
            /** @brief Accumulators of one lane. */
            static constexpr int K_VALUES = 4;

            /** @brief Returns the row of value @p value of lane @p lane. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr int row_of(int lane,
                                                                             int value) noexcept
            {
                return (lane >> 2) + (value >> 1) * 8;
            }

            /** @brief Returns the column of value @p value of lane @p lane. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr int col_of(int lane,
                                                                             int value) noexcept
            {
                return (lane & 3) * 2 + (value & 1);
            }
        };

        /**
         * @brief Maps the lanes of an AMD 16 x 16 x 16 matrix instruction to its operands.
         * @tparam Lanes Lanes of the wave.
         * @tparam Run K-steps one lane loads of its line.
         * @tparam Interleaved Whether the values of one lane lie two rows apart, as on gfx11;
         *         else they are consecutive rows.
         */
        template<int Lanes, int Run, bool Interleaved>
        struct AmdMatrixLanes
        {
            static_assert(Lanes == 32 || Lanes == 64, "a wave has 32 or 64 lanes");
            static_assert(Interleaved ? Run == 16 : Run * (Lanes / 16) == 16,
                          "the lanes of one line load its 16 K-steps");

            /** @brief Lanes of the wave. */
            static constexpr int K_LANES = Lanes;

            /** @brief K-steps one lane loads. */
            static constexpr int K_RUN = Run;

            /** @brief Accumulators of one lane. */
            static constexpr int K_VALUES = 256 / Lanes;

            /** @brief Returns the row of op(A), or column of op(B), lane @p lane loads. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr int line_of(int lane) noexcept
            {
                return lane & 15;
            }

            /** @brief Returns the first K-step lane @p lane loads. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr int depth_of(int lane) noexcept
            {
                return Interleaved ? 0 : (lane >> 4) * Run;
            }

            /** @brief Returns the row of value @p value of lane @p lane. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr int row_of(int lane,
                                                                             int value) noexcept
            {
                return Interleaved ? 2 * value + (lane >> 4) : (lane >> 4) * K_VALUES + value;
            }

            /** @brief Returns the column of every value of lane @p lane. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr int col_of(int lane) noexcept
            {
                return lane & 15;
            }
        };

        /** @brief Names the lanes of `v_wmma_f32_16x16x16_f16` on gfx11. */
        using AmdWmmaGfx11Lanes = AmdMatrixLanes<32, 16, true>;

        /** @brief Names the lanes of `v_wmma_f32_16x16x16_f16` on gfx12. */
        using AmdWmmaGfx12Lanes = AmdMatrixLanes<32, 8, false>;

        /** @brief Names the lanes of `v_mfma_f32_16x16x16_f16` on CDNA. */
        using AmdMfmaLanes = AmdMatrixLanes<64, 4, false>;
    } // namespace Kernels
} // namespace SushiBLAS
