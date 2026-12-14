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
 * @brief Declares the geometry of the joint_matrix HALF GEMM and the host test of its extents.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/launch/device_policy.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Holds the compile-time geometry of the joint_matrix HALF GEMM.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        struct GemmJointMatrixTile
        {
            /** @brief Rows, columns and depth of one matrix-unit product. */
            static constexpr int K_FRAGMENT = 16;

            /** @brief Work-items of one sub-group, a CUDA warp. */
            static constexpr int K_SUB_GROUP = 32;

            /** @brief Fragments one sub-group owns along M (4 x 16 = 64 rows). */
            static constexpr int K_FRAGMENTS_M = 4;

            /** @brief Fragments one sub-group owns along N (2 x 16 = 32 columns). */
            static constexpr int K_FRAGMENTS_N = 2;

            /** @brief Sub-groups of a work-group along M. */
            static constexpr int K_SUB_GROUPS_M = 2;

            /** @brief Sub-groups of a work-group along N. */
            static constexpr int K_SUB_GROUPS_N = 2;

            /** @brief Total sub-groups in one work-group (2 x 2 = 4). */
            static constexpr int K_TOTAL_SUB_GROUPS = K_SUB_GROUPS_M * K_SUB_GROUPS_N;

            /** @brief Rows of C one sub-group owns (64). */
            static constexpr int K_SUB_BLOCK_M = K_FRAGMENT * K_FRAGMENTS_M;

            /** @brief Columns of C one sub-group owns (32). */
            static constexpr int K_SUB_BLOCK_N = K_FRAGMENT * K_FRAGMENTS_N;

            /** @brief Rows of C one work-group owns (128). */
            static constexpr int K_BLOCK_M = K_SUB_BLOCK_M * K_SUB_GROUPS_M;

            /** @brief Columns of C one work-group owns (64). */
            static constexpr int K_BLOCK_N = K_SUB_BLOCK_N * K_SUB_GROUPS_N;

            /** @brief Primary block edge alias (128). */
            static constexpr int K_BLOCK = K_BLOCK_M;

            /** @brief K-depth staged per shared-memory tile (two 16-deep mad steps). */
            static constexpr int K_TILE_K = 32;

            /** @brief Double-buffered local-memory stage count. */
            static constexpr int K_STAGES = 2;

            /** @brief Local-memory row/column padding in halfs (+16 B) to reduce bank conflicts. */
            static constexpr int K_STAGE_PAD = 8;

            /** @brief Padded stride of row-major staged A (`32 + 8 = 40` halfs). */
            static constexpr int K_STAGE_A_RM_LD = K_TILE_K + K_STAGE_PAD;

            /** @brief Padded stride of column-major staged A (`128 + 8 = 136` halfs). */
            static constexpr int K_STAGE_A_CM_LD = K_BLOCK_M + K_STAGE_PAD;

            /** @brief Padded stride of row-major staged B (`64 + 8 = 72` halfs). */
            static constexpr int K_STAGE_B_RM_LD = K_BLOCK_N + K_STAGE_PAD;

            /** @brief Padded stride of column-major staged B (`32 + 8 = 40` halfs). */
            static constexpr int K_STAGE_B_CM_LD = K_TILE_K + K_STAGE_PAD;

            /** @brief Half elements reserved per stage for A across either layout. */
            static constexpr int K_STAGE_A_ELEMS =
                (K_BLOCK_M * K_STAGE_A_RM_LD > K_TILE_K * K_STAGE_A_CM_LD)
                    ? (K_BLOCK_M * K_STAGE_A_RM_LD)
                    : (K_TILE_K * K_STAGE_A_CM_LD);

            /** @brief Half elements reserved per stage for B across either layout. */
            static constexpr int K_STAGE_B_ELEMS =
                (K_TILE_K * K_STAGE_B_RM_LD > K_BLOCK_N * K_STAGE_B_CM_LD)
                    ? (K_TILE_K * K_STAGE_B_RM_LD)
                    : (K_BLOCK_N * K_STAGE_B_CM_LD);

            /** @brief Work-items of one work-group (4 x 32 = 128). */
            static constexpr int K_WG_ITEMS = K_SUB_GROUP * K_TOTAL_SUB_GROUPS;

            /** @brief M-group strip width for CTA L2 rasterization swizzling. */
            static constexpr int K_SWIZZLE = 8;

            /** @brief HALF elements a leading dimension of A or B is a multiple of. */
            static constexpr int64_t K_LEAD_MULTIPLE = 8;

            /** @brief Bytes every fragment origin is aligned to. */
            static constexpr std::uintptr_t K_ALIGNMENT = 32;
        };

        /**
         * @brief Returns whether a device has the HALF matrix units and every extent of an
         *        m x n x k product is a positive multiple of the fragment.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        [[nodiscard]] inline bool joint_matrix_extents_fit(const Device::Profile& profile,
                                                           int64_t m, int64_t n,
                                                           int64_t k) noexcept
        {
            const int64_t fragment = GemmJointMatrixTile::K_FRAGMENT;
            return profile.supports_half_matrix && m > 0 && n > 0 && k > 0 &&
                   m % fragment == 0 && n % fragment == 0 && k % fragment == 0;
        }
    } // namespace Kernels
} // namespace SushiBLAS
