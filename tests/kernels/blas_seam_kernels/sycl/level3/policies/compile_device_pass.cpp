/**************************************************************************/
/* compile_device_pass.cpp                                                */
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
 * @file compile_device_pass.cpp
 * @brief Checks at compile time that the host pass counts as no device pass; the build compiles
 *        it and no test runner lists it.
 * @author Mustafa Garip
 */

#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/device_pass.hpp>

namespace SushiBLAS
{
    namespace Policies = Kernels::SYCL::Detail;

    static_assert(Policies::K_PASS_CUDA_ARCH == 0, "the host pass generates no NVPTX code");
    static_assert(!Policies::K_PASS_IS_SPIRV, "the host pass generates no SPIR-V");
    static_assert(Policies::K_PASS_MOST_UNROLL >= 16, "the host pass bounds no unroll");
    static_assert(Policies::K_PASS_TILE_LANES == 32, "the host pass lays tiles out for 32 lanes");
} // namespace SushiBLAS
