/**************************************************************************/
/* gemm_tile_shape.hpp                                                    */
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
 * @file gemm_tile_shape.hpp
 * @brief Declares GemmTileShape, the compile-time geometry of one tiled GEMM kernel.
 * @author Mustafa Garip
 */

#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_fetch.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_pipeline.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Returns the largest power-of-two row edge of a register block of T, rows by
         *        rows * aspect, that fits a byte budget.
         * @param budget_bytes Bytes of private memory the block may occupy.
         * @param cap Upper bound on either edge, whatever the budget allows.
         * @param aspect Columns per row of the block; 1 gives a square block.
         * @return A row edge in [1, cap].
         */
        template<typename T>
        [[nodiscard]] inline constexpr int register_block_dim(std::size_t budget_bytes, int cap,
                                                              int aspect = 1) noexcept
        {
            int dim = 1;
            while (dim * 2 * aspect <= cap &&
                   static_cast<std::size_t>(dim * 2) *
                   static_cast<std::size_t>(dim * 2 * aspect) * sizeof(T) <= budget_bytes)
                dim *= 2;
            return dim;
        }

        /**
         * @brief Holds the largest register block edge a tiled GEMM work-item accumulates.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        inline constexpr int K_GEMM_TILE_ITEM_CAP = 8;

        /** @brief Holds the elements of T one 128-bit load reads; 1 marks a scalar-read type. */
        template<typename T>
        struct GemmVectorLanes
        {
            /** @brief Elements one load reads. */
            static constexpr int K_VALUE = 1;
        };

        /** @brief Holds the four float lanes of one 128-bit load. */
        template<>
        struct GemmVectorLanes<float>
        {
            /** @brief Elements one load reads. */
            static constexpr int K_VALUE = 4;
        };

        /** @brief Holds the two double lanes of one 128-bit load. */
        template<>
        struct GemmVectorLanes<double>
        {
            /** @brief Elements one load reads. */
            static constexpr int K_VALUE = 2;
        };

        /** @brief Holds the eight HALF lanes of one 128-bit load. */
        template<>
        struct GemmVectorLanes<sycl::half>
        {
            /** @brief Elements one load reads. */
            static constexpr int K_VALUE = 8;
        };

        /**
         * @brief Holds the elements of T one 128-bit staging load reads; GemmVectorLanes, which
         *        also sizes a local fragment, for every type but a complex float.
         */
        template<typename T>
        struct GemmStagedLanes
        {
            /** @brief Elements one load reads. */
            static constexpr int K_VALUE = GemmVectorLanes<T>::K_VALUE;
        };

        /** @brief Holds the two complex floats of one 128-bit staging load. */
        template<>
        struct GemmStagedLanes<std::complex<float>>
        {
            /** @brief Elements one load reads. */
            static constexpr int K_VALUE = 2;
        };

        /**
         * @brief Returns the elements of a register block edge one local load reads together.
         * @param item_dim The register block edge, a power of two.
         * @return The vector lanes of T, capped at item_dim.
         */
        template<typename T>
        [[nodiscard]] inline constexpr int gemm_fragment_dim(int item_dim) noexcept
        {
            return GemmVectorLanes<T>::K_VALUE < item_dim ? GemmVectorLanes<T>::K_VALUE : item_dim;
        }

        /**
         * @brief Holds the geometry of one tiled GEMM kernel for element type T.
         * @tparam AccumulatorBytes Private bytes one work-item's register block may occupy.
         * @tparam TilePipeline A type of gemm_tile_pipeline.hpp; TileFetch one of gemm_tile_fetch.hpp.
         * @tparam ItemAspect Register block columns per row, at least 1.
         * @tparam ItemRowAspect Register block rows per column, at least 1; one of the two is 1.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        template<typename T, int WgRows, int WgCols, std::size_t AccumulatorBytes, int TileK,
                 typename TilePipeline = GemmStagedPipeline, typename TileFetch = GemmCalledFetch,
                 int ItemAspect = 1, int ItemRowAspect = 1>
        struct GemmTileShape
        {
            static_assert(ItemAspect >= 1 && ItemRowAspect >= 1 &&
                              (ItemAspect == 1 || ItemRowAspect == 1),
                          "a register block is square, wide or tall");

            /** @brief The same tile with factors of all 24 bits: this one. */
            using Exact = GemmTileShape;

            /** @brief Whether the factors are rounded for the FLOAT32 matrix units. */
            static constexpr bool K_TENSOR_FLOAT = false;

            /** @brief The pipeline the kernel loads its K tiles by. */
            using Pipeline = TilePipeline;

            /** @brief The fetch the kernel reads its K tiles by. */
            using Fetch = TileFetch;

            /** @brief Register block columns per row. */
            static constexpr int K_ITEM_ASPECT = ItemAspect;

            /** @brief Register block rows per column. */
            static constexpr int K_ITEM_ROW_ASPECT = ItemRowAspect;

            /** @brief Work-items down the row axis of a work-group. */
            static constexpr int K_WG_ROWS = WgRows;

            /** @brief Work-items across the column axis of a work-group. */
            static constexpr int K_WG_COLS = WgCols;

            /** @brief Work-items per work-group. */
            static constexpr int K_WG_ITEMS = K_WG_ROWS * K_WG_COLS;

            /** @brief Rows of C accumulated privately by one work-item. */
            static constexpr int K_ITEM_ROWS =
                register_block_dim<Accumulator<T>>(AccumulatorBytes, K_GEMM_TILE_ITEM_CAP,
                                                   ItemAspect * ItemRowAspect) *
                ItemRowAspect;

            /** @brief Columns of C accumulated privately by one work-item. */
            static constexpr int K_ITEM_COLS = K_ITEM_ROWS / ItemRowAspect * ItemAspect;

            /** @brief Bytes of the register block one work-item accumulates. */
            static constexpr std::size_t K_ACCUMULATOR_BYTES =
                static_cast<std::size_t>(K_ITEM_ROWS) * static_cast<std::size_t>(K_ITEM_COLS) *
                sizeof(Accumulator<T>);

            /** @brief Rows of C covered by one work-group. */
            static constexpr int K_BLOCK_M = K_WG_ROWS * K_ITEM_ROWS;

            /** @brief Columns of C covered by one work-group. */
            static constexpr int K_BLOCK_N = K_WG_COLS * K_ITEM_COLS;

            /** @brief K-extent staged into local memory per iteration. */
            static constexpr int K_TILE_K = TileK;

            /**
             * @brief Neighbouring rows or columns of a register block that one local load reads.
             * @see modules/kernels/blas_seam_kernels/README.md
             */
            static constexpr int K_FRAGMENT =
                gemm_fragment_dim<T>(K_ITEM_ROWS < K_ITEM_COLS ? K_ITEM_ROWS : K_ITEM_COLS);

            /**
             * @brief Leading dimension of the A tile, one row per K-step, padded by a fragment.
             * @see modules/kernels/blas_seam_kernels/README.md
             */
            static constexpr int K_TILE_A_LD = K_BLOCK_M + K_FRAGMENT;

            /**
             * @brief Leading dimension of the B tile, padded off a bank multiple by a fragment.
             * @see modules/kernels/blas_seam_kernels/README.md
             */
            static constexpr int K_TILE_B_LD = K_BLOCK_N + (K_FRAGMENT > 2 ? K_FRAGMENT : 2);

            /**
             * @brief Whether the fast FLOAT32 kernel runs the shape: float, 16 x 16 items, the
             *        prefetched pipeline and tiles of whole 4-float fragments.
             */
            static constexpr bool K_FAST_FLOAT =
                std::is_same<T, float>::value &&
                std::is_same<TilePipeline, GemmPrefetchedPipeline>::value && WgRows == 16 &&
                WgCols == 16 && K_FRAGMENT == 4 && K_TILE_A_LD % 4 == 0 && K_TILE_B_LD % 4 == 0;

            static_assert(K_ITEM_ROWS % K_FRAGMENT == 0 && K_ITEM_COLS % K_FRAGMENT == 0,
                          "a register block splits into whole fragments");

            /** @brief Elements of the A tile one work-item loads per K tile. */
            static constexpr int K_SHARE_A = K_BLOCK_M * K_TILE_K / K_WG_ITEMS;

            /** @brief Elements of the B tile one work-item loads per K tile. */
            static constexpr int K_SHARE_B = K_TILE_K * K_BLOCK_N / K_WG_ITEMS;

            static_assert(K_BLOCK_M * K_TILE_K % K_WG_ITEMS == 0 &&
                              K_TILE_K * K_BLOCK_N % K_WG_ITEMS == 0,
                          "every work-item loads the same share of each tile");

            static_assert(K_SHARE_A % GemmVectorLanes<T>::K_VALUE == 0 &&
                              K_SHARE_B % GemmVectorLanes<T>::K_VALUE == 0,
                          "a share splits into whole 128-bit loads");

            /** @brief Returns the local memory one work-group needs, in bytes. */
            [[nodiscard]] static constexpr std::size_t local_mem_bytes() noexcept
            {
                return (static_cast<std::size_t>(K_TILE_K) * K_TILE_A_LD +
                        static_cast<std::size_t>(K_TILE_K) * K_TILE_B_LD) * sizeof(T);
            }
        };

    } // namespace Kernels
} // namespace SushiBLAS
