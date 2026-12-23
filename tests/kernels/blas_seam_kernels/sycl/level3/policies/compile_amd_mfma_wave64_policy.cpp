/**************************************************************************/
/* compile_amd_mfma_wave64_policy.cpp                                     */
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
 * @file compile_amd_mfma_wave64_policy.cpp
 * @brief Checks at compile time that the CDNA policy has no body on the host and that its lanes
 *        hold every sum of a product; the build compiles it and no test runner lists it.
 * @author Mustafa Garip
 */

#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/amd_mfma_wave64_policy.hpp>

#include "support/matrix_policy_contract.hpp"

namespace SushiBLAS
{
    static_assert(Test::policy_is_empty_on_the_host<Kernels::MatrixPolicies::AmdMfmaWave64>(),
                  "the body holds instructions of one device pass");
    static_assert(Kernels::SYCL::Detail::MfmaWave64::Lanes::K_LANES *
                          Kernels::SYCL::Detail::MfmaWave64::Lanes::K_VALUES ==
                      256,
                  "the lanes of a wave hold the 16 x 16 sums of a product");
} // namespace SushiBLAS
