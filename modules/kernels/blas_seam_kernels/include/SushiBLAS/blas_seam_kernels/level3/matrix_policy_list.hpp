/**************************************************************************/
/* matrix_policy_list.hpp                                                 */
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
 * @file matrix_policy_list.hpp
 * @brief Declares MatrixPolicyList, which turns a list of policy types into the host's table.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <array>
#include <cstddef>
#include <type_traits>

#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_facts.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /** @brief Numbers a policy by its place in the list that holds it. */
        enum class MatrixPolicyId : int
        {
            None = -1 /**< No policy; the product runs on the tiled kernel. */
        };

        /** @brief Holds what the host knows of one policy on one matrix unit. */
        struct MatrixPolicyRow
        {
            MatrixPolicyId policy;   /**< The policy the row runs. */
            MatrixPolicyFacts facts; /**< What the policy asks of the image and the device. */
            MatrixPolicyUnit served; /**< The unit the row serves and its recorded runs. */
        };

        /**
         * @brief Lists policy types in the order a unit tries them.
         * @tparam Policies Each has `K_FACTS`, a MatrixPolicyFacts, and `K_UNITS`, a std::array
         *         of MatrixPolicyUnit.
         */
        template<typename... Policies>
        struct MatrixPolicyList
        {
            /** @brief Holds the rows of the table: one a policy and unit. */
            static constexpr std::size_t K_ROWS = (std::size_t{0} + ... + Policies::K_UNITS.size());

            /** @brief Returns the number of a listed policy. */
            template<typename Policy>
            [[nodiscard]] static constexpr MatrixPolicyId id_of() noexcept
            {
                static_assert((std::is_same<Policy, Policies>::value || ...),
                              "the policy is not in the list");
                int place = 0;
                static_cast<void>(
                    ((std::is_same<Policy, Policies>::value || (++place, false)) || ...));
                return static_cast<MatrixPolicyId>(place);
            }

            /** @brief Returns the host's table, policy by policy and unit by unit. */
            [[nodiscard]] static constexpr std::array<MatrixPolicyRow, K_ROWS> rows() noexcept
            {
                std::array<MatrixPolicyRow, K_ROWS> table{};
                std::size_t next = 0;
                (append<Policies>(table, next), ...);
                return table;
            }

            private:
                /** @brief Writes the rows of one policy from @p next on. */
                template<typename Policy>
                static constexpr void append(std::array<MatrixPolicyRow, K_ROWS>& table,
                                             std::size_t& next) noexcept
                {
                    for (const MatrixPolicyUnit& served : Policy::K_UNITS)
                        table[next++] = MatrixPolicyRow{id_of<Policy>(), Policy::K_FACTS, served};
                }
        };
    } // namespace Kernels
} // namespace SushiBLAS
