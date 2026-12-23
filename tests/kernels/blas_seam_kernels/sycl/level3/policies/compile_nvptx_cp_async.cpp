/**************************************************************************/
/* compile_nvptx_cp_async.cpp                                             */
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
 * @file compile_nvptx_cp_async.cpp
 * @brief Checks at compile time that the host pass has no cp.async and that a copy never throws;
 *        the build compiles it and no test runner lists it.
 * @author Mustafa Garip
 */

#include <cstdint>

#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/nvptx_cp_async.hpp>

namespace SushiBLAS
{
    namespace Policies = Kernels::SYCL::Detail;

    static_assert(!Policies::K_HAS_CP_ASYNC, "cp.async is an instruction of an NVPTX pass");
    static_assert(noexcept(Policies::cp_async_16_bytes(nullptr, nullptr, std::uint32_t{0})),
                  "a kernel calls the copy, so it cannot throw");
} // namespace SushiBLAS
