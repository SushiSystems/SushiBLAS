/**************************************************************************/
/* matrix_policy_contract.hpp                                             */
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
 * @file matrix_policy_contract.hpp
 * @brief Declares the compile-time questions every matrix-unit policy answers alike on the host.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/blas_seam_kernels/level3/gemm_joint_matrix_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tile_order.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_policy.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Holds what is asked of one policy on one block, in every storage order. */
        template<typename PolicyT, typename Block>
        struct MatrixPolicyBlockContract
        {
            /** @brief Names the policy for the orders of both operands. */
            template<Kernels::TileOrder OrderA, Kernels::TileOrder OrderB>
            using Policy = Kernels::SYCL::Detail::MatrixPolicy<PolicyT, Block, OrderA, OrderB>;

            /** @brief Returns whether the host pass has no body for any order. */
            [[nodiscard]] static constexpr bool is_empty_on_the_host() noexcept
            {
                return !Policy<K_DEPTH, K_DEPTH>::K_COMPILED &&
                       !Policy<K_DEPTH, K_EDGE>::K_COMPILED &&
                       !Policy<K_EDGE, K_DEPTH>::K_COMPILED &&
                       !Policy<K_EDGE, K_EDGE>::K_COMPILED;
            }

            /** @brief Returns whether the group's local memory fits the bytes the host plans. */
            [[nodiscard]] static constexpr bool fits_its_plan() noexcept
            {
                return fits<K_DEPTH, K_DEPTH>() && fits<K_DEPTH, K_EDGE>() &&
                       fits<K_EDGE, K_DEPTH>() && fits<K_EDGE, K_EDGE>();
            }

            private:
                /// @brief Neighbouring K-steps are adjacent.
                static constexpr Kernels::TileOrder K_DEPTH = Kernels::TileOrder::DepthContiguous;

                /// @brief Neighbouring edge elements are adjacent.
                static constexpr Kernels::TileOrder K_EDGE = Kernels::TileOrder::EdgeContiguous;

                /** @brief Returns whether one order's local memory fits the plan. */
                template<Kernels::TileOrder OrderA, Kernels::TileOrder OrderB>
                [[nodiscard]] static constexpr bool fits() noexcept
                {
                    using Local = typename Policy<OrderA, OrderB>::Group::Local;
                    return sizeof(Local) <=
                           Kernels::SYCL::Detail::planned_local_bytes<PolicyT, Block>();
                }
        };

        /** @brief Returns whether a policy has no body on the host for either block. */
        template<typename PolicyT>
        [[nodiscard]] constexpr bool policy_is_empty_on_the_host() noexcept
        {
            using Large = MatrixPolicyBlockContract<PolicyT, Kernels::GemmJointMatrixTile>;
            using Small = MatrixPolicyBlockContract<PolicyT, Kernels::GemmJointMatrixSmallTile>;
            return Large::is_empty_on_the_host() && Small::is_empty_on_the_host();
        }

        /** @brief Returns whether a policy's local memory fits its plan for both blocks. */
        template<typename PolicyT>
        [[nodiscard]] constexpr bool policy_fits_its_plan() noexcept
        {
            using Large = MatrixPolicyBlockContract<PolicyT, Kernels::GemmJointMatrixTile>;
            using Small = MatrixPolicyBlockContract<PolicyT, Kernels::GemmJointMatrixSmallTile>;
            return Large::fits_its_plan() && Small::fits_its_plan();
        }
    } // namespace Test
} // namespace SushiBLAS
