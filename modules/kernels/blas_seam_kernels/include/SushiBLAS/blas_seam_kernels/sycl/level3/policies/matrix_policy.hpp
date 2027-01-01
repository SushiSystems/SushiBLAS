/**************************************************************************/
/* matrix_policy.hpp                                                      */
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
 * @file matrix_policy.hpp
 * @brief Declares the template every matrix-unit policy header specialises.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <cstddef>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_joint_matrix_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_facts.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_tile_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/kernel_properties.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_block_task.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Holds how one work-group sums a block of C on one matrix unit: a
                 *        specialisation has `K_COMPILED`, `kernel_properties()` and `Group`, and
                 *        `GroupOf<Task>` where its facts say it gathers.
                 * @tparam PolicyT A policy of MatrixPolicyCatalog; @tparam BlockT a GemmMatrixBlock.
                 * @tparam OrderA The order of op(A); @tparam OrderB of op(B), both as (e, k).
                 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
                 */
                template<typename PolicyT, typename BlockT, TileOrder OrderA, TileOrder OrderB>
                struct MatrixPolicy;

                /** @brief Names the group of a policy that sums the block of a task. */
                template<typename Policy, typename Task>
                struct MatrixPolicyGroup
                {
                    using Type = typename Policy::template GroupOf<Task>; /**< The group. */
                };

                /** @brief Names the group of a policy for two strided operands. */
                template<typename Policy>
                struct MatrixPolicyGroup<Policy, MatrixBlockTask>
                {
                    using Type = typename Policy::Group; /**< The group. */
                };

                /** @brief Returns the local memory the host plans for a policy's work-group. */
                template<typename PolicyT, typename Block>
                [[nodiscard]] constexpr std::size_t planned_local_bytes() noexcept
                {
                    return Block::K_BLOCK_M == GemmJointMatrixTile::K_BLOCK_M
                               ? PolicyT::K_FACTS.large_bytes
                               : PolicyT::K_FACTS.small_bytes;
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
