/**************************************************************************/
/* compile_matrix_policies.cpp                                            */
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
 * @file compile_matrix_policies.cpp
 * @brief Checks at compile time that every policy of the catalog has a body and that the host
 *        pass compiles none of them; the build compiles it and no test runner lists it.
 * @author Mustafa Garip
 */

#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_list.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_policies.hpp>

#include "support/matrix_policy_contract.hpp"

namespace SushiBLAS
{
    /** @brief Returns whether each policy of a list is empty on the host. */
    template<typename... Policies>
    [[nodiscard]] constexpr bool every_policy_is_empty(
        Kernels::MatrixPolicyList<Policies...>) noexcept
    {
        return (Test::policy_is_empty_on_the_host<Policies>() && ...);
    }

    static_assert(every_policy_is_empty(Kernels::MatrixPolicyCatalog{}),
                  "a policy of the catalog without a specialisation does not compile here");
} // namespace SushiBLAS
