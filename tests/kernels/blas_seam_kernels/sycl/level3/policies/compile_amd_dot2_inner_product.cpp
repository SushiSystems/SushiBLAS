/**************************************************************************/
/* compile_amd_dot2_inner_product.cpp                                     */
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
 * @file compile_amd_dot2_inner_product.cpp
 * @brief Checks at compile time that the packed dot product reads two halves a unit and is absent
 *        from the host pass; the build compiles it and no test runner lists it.
 * @author Mustafa Garip
 */

#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/amd_dot2_inner_product.hpp>

namespace SushiBLAS
{
    namespace Policies = Kernels::SYCL::Detail;

    static_assert(!Policies::Dot2InnerProduct::K_COMPILED,
                  "v_dot2 is an instruction of an AMDGCN pass");
    static_assert(sizeof(Policies::Dot2InnerProduct::Unit) == 4 &&
                      Policies::Dot2InnerProduct::K_STEPS == 2,
                  "a unit is the halves of two K-steps");
} // namespace SushiBLAS
