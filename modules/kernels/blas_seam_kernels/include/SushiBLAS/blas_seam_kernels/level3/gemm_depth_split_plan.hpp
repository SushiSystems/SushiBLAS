/**************************************************************************/
/* gemm_depth_split_plan.hpp                                              */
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
 * @file gemm_depth_split_plan.hpp
 * @brief Declares the geometry and the host plan of the GEMM kernel whose work-items share the K extent of one block of C.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>

#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_shape.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Holds the accumulator byte budget per work-item of the DEPTH_SPLIT variant.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        inline constexpr std::size_t K_DEPTH_SPLIT_ACC_BYTES = 64;

        /**
         * @brief Holds the compile-time geometry of the DEPTH_SPLIT variant for element type T.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        template<typename T>
        struct GemmDepthSplitTile
        {
            /** @brief Rows of C accumulated privately by one work-item. */
            static constexpr int K_ITEM_ROWS = register_block_dim<Accumulator<T>>(K_DEPTH_SPLIT_ACC_BYTES, 4);

            /** @brief Columns of C accumulated privately by one work-item. */
            static constexpr int K_ITEM_COLS = K_ITEM_ROWS;

            /** @brief Elements of C one work-group produces. */
            static constexpr int K_BLOCK_ITEMS = K_ITEM_ROWS * K_ITEM_COLS;

            /** @brief Most work-items of a group that sit side by side along a row of op(B). */
            static constexpr std::size_t K_MAX_COLUMN_LANES = 16;

            /** @brief K-steps every work-item of a group must have before the variant is chosen. */
            static constexpr int K_MIN_ITEM_DEPTH = 16;

            /**
             * @brief Products a tiled launch computes in the time of one here: 8 for float, and 1,
             *        the same rate, for a type nothing was timed on.
             * @see modules/kernels/blas_seam_kernels/README.md
             */
            static constexpr int64_t K_TILED_PRODUCTS = std::is_same<T, float>::value ? 8 : 1;

            /**
             * @brief Returns the local memory one work-group of width work-items needs, in bytes.
             * @see modules/kernels/blas_seam_kernels/README.md
             */
            [[nodiscard]] static constexpr std::size_t local_mem_bytes(std::size_t width) noexcept
            {
                return width * static_cast<std::size_t>(K_BLOCK_ITEMS) * sizeof(Accumulator<T>);
            }
        };

        /**
         * @brief Holds the work-group geometry DEPTH_SPLIT launches one product with.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        struct DepthSplitPlan
        {
            /** @brief Work-items in a work-group; 0 when the product keeps another variant. */
            std::size_t width = 0;

            /** @brief Work-items of a group that sit side by side along a row of op(B). */
            std::size_t column_lanes = 1;

            /** @brief Returns the work-items of a group that share the K extent. */
            [[nodiscard]] constexpr std::size_t depth_lanes() const noexcept
            {
                return width / column_lanes;
            }
        };

        /**
         * @brief Returns the geometry DEPTH_SPLIT runs an m x n C with, whether or not it is the
         *        faster variant; the width is 0 where the device cannot host its work-group.
         * @param b_rows_contiguous Whether neighbouring columns of op(B) are neighbouring elements.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        template<typename T>
        [[nodiscard]] inline DepthSplitPlan shape_depth_split(const Device::Profile& profile,
                                                              int64_t m, int64_t n,
                                                              int64_t batch_size,
                                                              bool b_rows_contiguous) noexcept
        {
            using Split = GemmDepthSplitTile<T>;

            if (!profile.has_dedicated_local_memory)
                return DepthSplitPlan{};

            const std::size_t width = Reduce::group_width(profile);
            if (!Device::hosts_local_tile(profile, {Split::local_mem_bytes(width), width}))
                return DepthSplitPlan{};

            DepthSplitPlan plan{width, 1};
            if (!b_rows_contiguous)
                return plan;

            // Column lanes double while every compute unit still has a group; see modules/kernels/blas_seam_kernels/README.md.
            const int64_t units = static_cast<int64_t>(profile.compute_units);
            const int64_t row_blocks = batch_size * Indexing::group_count(m, Split::K_ITEM_ROWS);
            while (plan.column_lanes * 2 <= Split::K_MAX_COLUMN_LANES &&
                   plan.column_lanes * 2 <= width &&
                   row_blocks * Indexing::group_count(
                       n, static_cast<int64_t>(plan.column_lanes * 2) *
                              Split::K_ITEM_COLS) >= units)
                plan.column_lanes *= 2;

            return plan;
        }

        /**
         * @brief Plans DEPTH_SPLIT for one product; the width is 0 when the product keeps
         *        one of the other variants.
         * @param b_rows_contiguous Whether neighbouring columns of op(B) are neighbouring elements.
         * @param tiled The sizes of the tiled shape the product would otherwise launch with.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        template<typename T>
        [[nodiscard]] inline DepthSplitPlan plan_depth_split(const Device::Profile& profile,
                                                             int64_t m, int64_t n, int64_t k,
                                                             int64_t batch_size,
                                                             bool b_rows_contiguous,
                                                             const GemmTileTraits& tiled) noexcept
        {
            using Split = GemmDepthSplitTile<T>;

            const DepthSplitPlan plan =
                shape_depth_split<T>(profile, m, n, batch_size, b_rows_contiguous);
            if (plan.width == 0)
                return DepthSplitPlan{};

            // A tiled launch with fewer groups than compute units leaves units idle.
            const int64_t units = static_cast<int64_t>(profile.compute_units);
            const int64_t tiled_groups = batch_size *
                                         Indexing::group_count(m, tiled.block_m) *
                                         Indexing::group_count(n, tiled.block_n);
            if (tiled_groups >= units)
                return DepthSplitPlan{};

            if (k < static_cast<int64_t>(plan.width) * Split::K_MIN_ITEM_DEPTH)
                return DepthSplitPlan{};

            // The busiest compute unit sets the time of either launch; K divides out of both.
            const int64_t lanes = static_cast<int64_t>(plan.column_lanes);
            const int64_t split_groups = batch_size *
                                         Indexing::group_count(m, Split::K_ITEM_ROWS) *
                                         Indexing::group_count(n, lanes * Split::K_ITEM_COLS);
            const int64_t split_products =
                Indexing::group_count(split_groups, units) * lanes * Split::K_BLOCK_ITEMS;
            const int64_t tiled_products = tiled.block_m * tiled.block_n;
            return split_products * Split::K_TILED_PRODUCTS < tiled_products ? plan
                                                                            : DepthSplitPlan{};
        }
    } // namespace Kernels
} // namespace SushiBLAS
