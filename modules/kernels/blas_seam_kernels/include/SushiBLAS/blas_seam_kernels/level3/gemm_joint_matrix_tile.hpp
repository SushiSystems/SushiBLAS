/**************************************************************************/
/* gemm_joint_matrix_tile.hpp                                             */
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
 * @file gemm_joint_matrix_tile.hpp
 * @brief Declares the blocks of C the matrix-unit HALF GEMM kernels give a work-group.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_seam_kernels/extent_index.hpp>
#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Holds the geometry one work-group of a matrix-unit kernel has on every device.
         * @tparam BlockM A multiple of 64; @tparam BlockN A multiple of 64.
         * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
         */
        template<int BlockM, int BlockN>
        struct GemmMatrixBlock
        {
            static_assert(BlockM > 0 && BlockN > 0 && BlockM % 64 == 0 && BlockN % 64 == 0,
                          "every work-item stages the same whole 16-byte loads of a block");

            /** @brief Rows and columns of C the work-items of one sub-group step by. */
            static constexpr int K_FRAGMENT = 16;

            /** @brief Rows of C one work-group owns. */
            static constexpr int K_BLOCK_M = BlockM;

            /** @brief Columns of C one work-group owns. */
            static constexpr int K_BLOCK_N = BlockN;

            /** @brief K-steps of one staged tile, two products of a 16-deep matrix unit. */
            static constexpr int K_TILE_K = 32;

            /** @brief Work-items of one work-group. */
            static constexpr int K_WG_ITEMS = 128;

            /** @brief HALF elements a leading dimension of A or B is a multiple of. */
            static constexpr int64_t K_LEAD_MULTIPLE = 8;

            /** @brief Bytes the local memory of a work-group is aligned to. */
            static constexpr std::uintptr_t K_ALIGNMENT = 32;
        };

        /** @brief Names the block that fills the matrix units: 64 accumulators a work-item. */
        using GemmJointMatrixTile = GemmMatrixBlock<128, 64>;

        /** @brief Names the block for a C of few large blocks: 32 accumulators a work-item. */
        using GemmJointMatrixSmallTile = GemmMatrixBlock<64, 64>;

        /**
         * @brief Returns whether the large blocks of a batch of m x n products number fewer than
         *        two for each compute unit, so that small blocks fill the device better.
         * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
         */
        [[nodiscard]] constexpr bool uses_small_matrix_block(int64_t compute_units, int64_t m,
                                                             int64_t n, int64_t batch) noexcept
        {
            return Indexing::ceil_div(m, GemmJointMatrixTile::K_BLOCK_M) *
                       Indexing::ceil_div(n, GemmJointMatrixTile::K_BLOCK_N) * batch <
                   2 * compute_units;
        }

        /**
         * @brief Returns whether small blocks cover m rows of C with fewer cells than large ones
         *        and stage no more lines of A and B, as a C of 64 rows or of 192 is covered.
         * @see docs/design/PUBLIC_SEAM/GEMM_DECOMPOSITION.md
         */
        [[nodiscard]] constexpr bool small_matrix_block_covers_tighter(int64_t m) noexcept
        {
            using Large = GemmJointMatrixTile;
            using Small = GemmJointMatrixSmallTile;
            const int64_t large = Indexing::ceil_div(m, Large::K_BLOCK_M);
            const int64_t small = Indexing::ceil_div(m, Small::K_BLOCK_M);
            return small * Small::K_BLOCK_M * Small::K_BLOCK_N <
                       large * Large::K_BLOCK_M * Large::K_BLOCK_N &&
                   small * (Small::K_BLOCK_M + Small::K_BLOCK_N) <=
                       large * (Large::K_BLOCK_M + Large::K_BLOCK_N);
        }

        /**
         * @brief Returns whether the strides of a HALF operand let the matrix units load it in
         *        16-byte chunks: a lead above zero, lead and batch stride multiples of
         *        K_LEAD_MULTIPLE.
         */
        [[nodiscard]] constexpr bool matrix_fragment_strides_fit(int64_t lead,
                                                                 int64_t stride_batch) noexcept
        {
            constexpr int64_t K_LEAD = GemmJointMatrixTile::K_LEAD_MULTIPLE;
            return Indexing::strides_are_aligned(lead, K_LEAD, stride_batch, K_LEAD);
        }

        /**
         * @brief Returns whether a device has HALF matrix units and every extent of an m x n x k
         *        product is positive; the edge tiles fill zeros past each extent.
         * @see docs/design/PUBLIC_SEAM/GEMM_DECOMPOSITION.md
         */
        [[nodiscard]] inline bool joint_matrix_extents_fit(const Device::Profile& profile,
                                                           int64_t m, int64_t n,
                                                           int64_t k) noexcept
        {
            return profile.matrix_unit != Device::MatrixUnit::None && m > 0 && n > 0 && k > 0;
        }
    } // namespace Kernels
} // namespace SushiBLAS
