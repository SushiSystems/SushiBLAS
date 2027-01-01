/**************************************************************************/
/* matrix_policy_choice.hpp                                               */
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
 * @file matrix_policy_choice.hpp
 * @brief Declares which matrix-unit policy of the catalog a HALF product runs.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include <SushiBLAS/launch/device_architecture.hpp>
#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_joint_matrix_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_list.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /** @brief Holds what the choice reads of one HALF product. */
        struct MatrixProduct
        {
            int64_t m = 0;                 /**< Rows of C. */
            int64_t n = 0;                 /**< Columns of C. */
            int64_t k = 0;                 /**< The summed extent. */
            int64_t batch = 1;             /**< Products in the batch. */
            bool a_rows_contiguous = true; /**< Neighbouring columns of op(A) are adjacent. */
            bool b_rows_contiguous = true; /**< Neighbouring columns of op(B) are adjacent. */
            int64_t a_lead = 0;            /**< Halves between two lines of A. */
            int64_t b_lead = 0;            /**< Halves between two lines of B. */
            bool sliced = false;           /**< Whether K is cut into depth slices. */
            bool gathered = false;         /**< Whether an access computes where its runs lie. */
        };

        /** @brief Holds the policy a product runs and the block its work-groups own. */
        struct MatrixPolicyChoice
        {
            MatrixPolicyId policy = MatrixPolicyId::None; /**< The policy. */
            bool small_block = false;                     /**< 64x64 in place of 128x64. */
            std::size_t local_bytes = 0;                  /**< Local memory of one work-group. */

            /** @brief Returns whether a policy was found. */
            [[nodiscard]] constexpr bool runs() const noexcept
            {
                return policy != MatrixPolicyId::None;
            }
        };

        /**
         * @brief Returns whether the checked 2-D block load reads both operands of a product: one
         *        storage order, an even K and row length, and extents within its fields.
         * @see docs/design/PUBLIC_SEAM/INTEL_XE_KERNELS.md
         */
        [[nodiscard]] constexpr bool block_2d_product_fits(const MatrixProduct& p) noexcept
        {
            // A pitch and a height are 24-bit fields, the pitch in bytes.
            constexpr int64_t K_MOST_HALVES = int64_t{1} << 23;
            // Column-major operands run as the transposed product, whose rows are as long as M.
            const int64_t row = p.b_rows_contiguous ? p.n : p.m;
            return p.a_rows_contiguous == p.b_rows_contiguous && p.k % 2 == 0 && row % 2 == 0 &&
                   p.a_lead > 0 && p.a_lead <= K_MOST_HALVES && p.b_lead > 0 &&
                   p.b_lead <= K_MOST_HALVES && p.m <= K_MOST_HALVES && p.n <= K_MOST_HALVES &&
                   p.k <= K_MOST_HALVES;
        }

        /**
         * @brief Returns the first row of @p rows that serves a unit, whose body the loaded image
         *        holds and whose block is verified; the small block falls back to the large one.
         * @param image_arch The NVPTX image that runs, or 0 on another vendor.
         * @param small_wanted Whether the product is better cut in small blocks.
         * @param reads_2d Whether block_2d_product_fits holds for the product.
         * @param gathered Whether an operand's access computes where its runs lie.
         */
        template<std::size_t Count>
        [[nodiscard]] constexpr MatrixPolicyChoice choose_matrix_row(
            const std::array<MatrixPolicyRow, Count>& rows, Device::MatrixUnit unit,
            int image_arch, bool small_wanted, bool reads_2d, bool gathered = false) noexcept
        {
            for (const MatrixPolicyRow& row : rows)
            {
                if (row.served.unit != unit || image_arch < row.facts.first_image_arch ||
                    (row.facts.block_2d_loads && !reads_2d) || (gathered && !row.facts.gathers))
                    continue;
                if (small_wanted && row.served.small_verified)
                    return MatrixPolicyChoice{row.policy, true, row.facts.small_bytes};
                if (row.served.large_verified)
                    return MatrixPolicyChoice{row.policy, false, row.facts.large_bytes};
            }
            return MatrixPolicyChoice{};
        }

        /**
         * @brief Returns the policy a HALF product runs on a device, or none when no verified row
         *        serves its unit and image or its work-group does not fit the device.
         * @pre Both operands are read in 16-byte loads, as joint_matrix_operand states.
         * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
         */
        [[nodiscard]] inline MatrixPolicyChoice choose_matrix_policy(
            const Device::Profile& profile, const MatrixProduct& product) noexcept
        {
            if (!joint_matrix_extents_fit(profile, product.m, product.n, product.k))
                return MatrixPolicyChoice{};
            // Slices fill the units whatever the block, so only the cells a block wastes decide.
            const bool small_wanted =
                product.sliced
                    ? small_matrix_block_covers_tighter(product.m)
                    : uses_small_matrix_block(static_cast<int64_t>(profile.compute_units),
                                              product.m, product.n, product.batch);
            const MatrixPolicyChoice choice =
                choose_matrix_row(K_MATRIX_POLICIES, profile.matrix_unit, profile.nvptx_image_arch,
                                  small_wanted, block_2d_product_fits(product), product.gathered);
            const Device::LocalTileDemand demand{
                choice.local_bytes, static_cast<std::size_t>(GemmJointMatrixTile::K_WG_ITEMS)};
            return Device::hosts_local_tile(profile, demand) ? choice : MatrixPolicyChoice{};
        }

        /**
         * @brief Returns whether some device can make choose_matrix_policy name a policy with a
         *        block in this build; the library compiles no other.
         */
        [[nodiscard]] constexpr bool matrix_policy_is_launched(MatrixPolicyId policy,
                                                               bool small_block) noexcept
        {
            for (int i = 0; i <= static_cast<int>(Device::K_LAST_ARCHITECTURE); ++i)
            {
                const auto card = static_cast<Device::Architecture>(i);
                const MatrixPolicyChoice choice = choose_matrix_row(
                    K_MATRIX_POLICIES, Device::matrix_unit_of(card, true, true),
                    Device::nvptx_image_arch_of(Device::cuda_arch_of(card),
                                                Device::K_NVPTX_IMAGE_ARCHS),
                    small_block, true);
                if (choice.policy == policy && choice.small_block == small_block)
                    return true;
            }
            return false;
        }
    } // namespace Kernels
} // namespace SushiBLAS
