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

            /** @brief Fragments one sub-group owns along each side of its block of C. */
            static constexpr int K_FRAGMENTS = 2;

            /** @brief Sub-groups of a work-group along each side of its block of C. */
            static constexpr int K_SUB_GROUPS = 2;

            /** @brief Rows and columns of C one sub-group owns. */
            static constexpr int K_SUB_BLOCK = K_FRAGMENT * K_FRAGMENTS;

            /** @brief Rows and columns of C one work-group owns. */
            static constexpr int K_BLOCK = K_SUB_BLOCK * K_SUB_GROUPS;

            /** @brief Work-items of one work-group. */
            static constexpr int K_WG_ITEMS = K_SUB_GROUP * K_SUB_GROUPS * K_SUB_GROUPS;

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
