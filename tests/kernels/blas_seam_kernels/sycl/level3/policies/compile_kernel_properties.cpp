/**************************************************************************/
/* compile_kernel_properties.cpp                                          */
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
 * @file compile_kernel_properties.cpp
 * @brief Checks at compile time that the host pass asks for no sub-group width; the build
 *        compiles it and no test runner lists it.
 * @author Mustafa Garip
 */

#include <type_traits>

#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/kernel_properties.hpp>

namespace SushiBLAS
{
    namespace Policies = Kernels::SYCL::Detail;

    static_assert(std::is_same_v<decltype(Policies::FixedLaneProperties<16>::kernel_properties()),
                                 decltype(Policies::DefaultKernelProperties::kernel_properties())>,
                  "a pass that generates no SPIR-V fixes no sub-group width");
} // namespace SushiBLAS
