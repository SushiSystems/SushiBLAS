/**************************************************************************/
/* amd_matrix_wave.hpp                                                    */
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
 * @file amd_matrix_wave.hpp
 * @brief Declares the wave that multiplies staged HALF tiles with an AMD matrix instruction.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/NVIDIA_AMD_KERNELS.md
 */

#pragma once

#include <cstddef>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/matrix_fragment_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_tile_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_policy.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/paired_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/prefetch_stage.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/staged_matrix_group.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__)
                /** @brief Names 4 halves as an AMDGCN builtin takes them. */
                using AmdHalves4 = __attribute__((__vector_size__(4 * sizeof(__fp16)))) __fp16;

                /** @brief Names 8 halves as an AMDGCN builtin takes them. */
                using AmdHalves8 = __attribute__((__vector_size__(8 * sizeof(__fp16)))) __fp16;

                /** @brief Names 16 halves as an AMDGCN builtin takes them. */
                using AmdHalves16 = __attribute__((__vector_size__(16 * sizeof(__fp16)))) __fp16;

                /** @brief Names 4 floats as an AMDGCN builtin takes them. */
                using AmdFloats4 = __attribute__((__vector_size__(4 * sizeof(float)))) float;

                /** @brief Names 8 floats as an AMDGCN builtin takes them. */
                using AmdFloats8 = __attribute__((__vector_size__(8 * sizeof(float)))) float;
#endif

                /**
                 * @brief Sums one wave's part of a block with 16 x 16 x 16 products.
                 * @tparam BlockT A GemmMatrixBlock.
                 * @tparam LayoutA The DepthPairLayout of op(A); @tparam LayoutB of op(B).
                 * @tparam Multiply Has `Lanes`, an AmdMatrixLanes, the vectors `Operand` and `Sums`
                 *         a lane holds of each, and `add(a, b, sums)`.
                 */
                template<typename BlockT, typename LayoutA, typename LayoutB, typename Multiply>
                class AmdMatrixWave
                {
                    public:
                        using Block = BlockT;                     /**< The block of C. */
                        using Lanes = typename Multiply::Lanes;   /**< What each lane holds. */
                        using Operand = typename Multiply::Operand; /**< A lane's halves. */

                        /** @brief Where the waves lie in the block. */
                        using Grid = MatrixSubGroupGrid<Block, Lanes::K_LANES>;

                        /** @brief Waves of the work-group. */
                        static constexpr int K_SUB_GROUPS = Grid::K_SUB_GROUPS;

                        /** @brief Whether finish writes the sums through a window. */
                        static constexpr bool K_WINDOWED = false;

                        /** @brief Products of one wave along M. */
                        static constexpr int K_ROWS = Grid::K_BLOCK_M / Block::K_FRAGMENT;

                        /** @brief Products of one wave along N. */
                        static constexpr int K_COLS = Grid::K_BLOCK_N / Block::K_FRAGMENT;

                        /** @brief Holds nothing: each lane knows where its sums lie. */
                        struct Window
                        {

                        };

                        /** @brief Holds one lane's sums. */
                        struct Accumulators
                        {
                            typename Multiply::Sums sums[K_ROWS][K_COLS]; /**< One a product. */
                        };

                        /** @brief Reads where @p item's wave lies in the block. */
                        SUSHIBLAS_ALWAYS_INLINE explicit AmdMatrixWave(
                            const sycl::nd_item<3>& item) noexcept
                        {
                            const sycl::sub_group wave = item.get_sub_group();
                            const int id = static_cast<int>(wave.get_group_linear_id());
                            lane_ = static_cast<int>(wave.get_local_linear_id());
                            row_ = Grid::row_of(id);
                            col_ = Grid::col_of(id);
                        }

                        /** @brief Sets every sum to zero. */
                        SUSHIBLAS_ALWAYS_INLINE void clear(Accumulators& held) const noexcept
                        {
                            #pragma unroll
                            for (int i = 0; i < K_ROWS; ++i)
                                #pragma unroll
                                for (int j = 0; j < K_COLS; ++j)
                                    held.sums[i][j] = typename Multiply::Sums{};
                        }

                        /**
                         * @brief Adds the products of K-steps 16 * @p half to 16 * @p half + 15 of
                         *        the staged tiles.
                         */
                        SUSHIBLAS_ALWAYS_INLINE void multiply(const sycl::half* a,
                                                              const sycl::half* b, int half,
                                                              Accumulators& held) const noexcept
                        {
                            const int pair =
                                (half * Block::K_FRAGMENT + Lanes::depth_of(lane_)) / 2;
                            const int line = Lanes::line_of(lane_);

                            Operand second[K_COLS];
                            #pragma unroll
                            for (int j = 0; j < K_COLS; ++j)
                                second[j] = load(
                                    b + LayoutB::offset_of(col_ + j * Block::K_FRAGMENT + line,
                                                           pair));
                            #pragma unroll
                            for (int i = 0; i < K_ROWS; ++i)
                            {
                                const Operand first = load(
                                    a + LayoutA::offset_of(row_ + i * Block::K_FRAGMENT + line,
                                                           pair));
                                #pragma unroll
                                for (int j = 0; j < K_COLS; ++j)
                                    held.sums[i][j] =
                                        Multiply::add(first, second[j], held.sums[i][j]);
                            }
                        }

                        /** @brief Hands @p emit each sum this lane holds. */
                        template<typename Emit>
                        SUSHIBLAS_ALWAYS_INLINE void finish(const Window*, const Accumulators& held,
                                                            const Emit& emit) const
                        {
                            #pragma unroll
                            for (int i = 0; i < K_ROWS; ++i)
                                #pragma unroll
                                for (int j = 0; j < K_COLS; ++j)
                                    #pragma unroll
                                    for (int v = 0; v < Lanes::K_VALUES; ++v)
                                        emit(row_ + i * Block::K_FRAGMENT + Lanes::row_of(lane_, v),
                                             col_ + j * Block::K_FRAGMENT + Lanes::col_of(lane_),
                                             held.sums[i][j][v]);
                        }

                    private:
                        /** @brief Loads the K-steps one lane holds of a line. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static Operand load(
                            const sycl::half* line) noexcept
                        {
                            // A line starts on 16 bytes and a lane at a multiple of its own load.
                            constexpr std::size_t K_ALIGNMENT =
                                sizeof(Operand) < 16 ? sizeof(Operand) : 16;
                            Operand loaded;
                            __builtin_memcpy(&loaded, __builtin_assume_aligned(line, K_ALIGNMENT),
                                             sizeof(Operand));
                            return loaded;
                        }

                        /// @brief The lane.
                        int lane_;

                        /// @brief The first row of the wave inside the block.
                        int row_;

                        /// @brief The first column of the wave inside the block.
                        int col_;
                };

                /**
                 * @brief Holds what the policies of the AMD matrix units share: both operands
                 *        staged as depth-contiguous pairs in two prefetched stages.
                 * @tparam Multiply The instruction, as AmdMatrixWave takes it.
                 */
                template<typename Block, TileOrder OrderA, TileOrder OrderB, typename Multiply>
                struct AmdMatrixPolicy : DefaultKernelProperties
                {
                    /** @brief Where op(A) lies in a stage. */
                    using LayoutA = DepthPairLayout<Block::K_BLOCK_M>;

                    /** @brief Where op(B) lies in a stage. */
                    using LayoutB = DepthPairLayout<Block::K_BLOCK_N>;

                    /** @brief The work-group. */
                    using Group = StagedMatrixGroup<
                        PrefetchStage<Block, PairedTile<Block::K_BLOCK_M, OrderA, LayoutA>,
                                      PairedTile<Block::K_BLOCK_N, OrderB, LayoutB>>,
                        AmdMatrixWave<Block, LayoutA, LayoutB, Multiply>>;

                    /** @brief Whether the pass compiles the body. */
                    static constexpr bool K_COMPILED = Multiply::K_COMPILED;
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
