/**************************************************************************/
/* matrix_policy_facts.hpp                                                */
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
 * @file matrix_policy_facts.hpp
 * @brief Declares what a matrix-unit policy states to the host that plans it.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <SushiBLAS/launch/device_architecture.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_joint_matrix_tile.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /** @brief Holds what a policy asks of the image and the device that run it. */
        struct MatrixPolicyFacts
        {
            int first_image_arch;    /**< Oldest NVPTX image that holds the body; 0 elsewhere. */
            bool block_2d_loads;     /**< Whether block_2d_product_fits must hold. */
            std::size_t large_bytes; /**< Local memory of a 128x64 work-group, at most. */
            std::size_t small_bytes; /**< Local memory of a 64x64 work-group, at most. */
            bool gathers = false;    /**< Whether it reads an operand whose runs are computed. */
        };

        /**
         * @brief Holds one unit a policy serves and which of its blocks have a recorded run.
         *
         * A verified flag is true only after a recorded test run on a card of the unit; a block
         * without it is not launched and not compiled into the library.
         */
        struct MatrixPolicyUnit
        {
            Device::MatrixUnit unit; /**< The unit. */
            bool large_verified;     /**< Whether the 128x64 block has a recorded run. */
            bool small_verified;     /**< Whether the 64x64 block has a recorded run. */
        };

        /**
         * @brief Returns the facts of a policy that stages whole tiles in local memory.
         * @param stages Stages of A and B held at once.
         * @param line Halves of one staged line, its padding included.
         * @param gathers Whether the policy reads an operand whose runs are computed.
         */
        [[nodiscard]] constexpr MatrixPolicyFacts staged_policy_facts(int first_image_arch,
                                                                      int stages,
                                                                      int line,
                                                                      bool gathers = false) noexcept
        {
            using Large = GemmJointMatrixTile;
            using Small = GemmJointMatrixSmallTile;
            const std::size_t line_bytes = static_cast<std::size_t>(stages) *
                                           static_cast<std::size_t>(line) * sizeof(std::uint16_t);
            return MatrixPolicyFacts{
                first_image_arch,
                false,
                line_bytes * static_cast<std::size_t>(Large::K_BLOCK_M + Large::K_BLOCK_N),
                line_bytes * static_cast<std::size_t>(Small::K_BLOCK_M + Small::K_BLOCK_N),
                gathers};
        }
    } // namespace Kernels
} // namespace SushiBLAS
