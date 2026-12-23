/**************************************************************************/
/* compile_intel_xmx_block2d_policy.cpp                                   */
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
 * @file compile_intel_xmx_block2d_policy.cpp
 * @brief Checks at compile time that the block-load Intel policy has no body on the host and fits
 *        the local memory the host plans; the build compiles it and no test runner lists it.
 * @author Mustafa Garip
 */

#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/intel_xmx_block2d_policy.hpp>

#include "support/matrix_policy_contract.hpp"

namespace SushiBLAS
{
    static_assert(Test::policy_is_empty_on_the_host<Kernels::MatrixPolicies::IntelXmxBlock2d>(),
                  "the body holds instructions of one device pass");
    static_assert(Test::policy_fits_its_plan<Kernels::MatrixPolicies::IntelXmxBlock2d>(),
                  "the host sizes the launch by the plan");
} // namespace SushiBLAS
