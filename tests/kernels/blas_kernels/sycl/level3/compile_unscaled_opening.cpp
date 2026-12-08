/**************************************************************************/
/* compile_unscaled_opening.cpp                                           */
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
 * @file compile_unscaled_opening.cpp
 * @brief Checks at compile time that UnscaledOpening opens inside the first pass and can be copied to a device; no test runner lists it.
 * @author Mustafa Garip
 */

#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/unscaled_opening.hpp>

namespace SushiBLAS
{
    namespace SK = Kernels::SYCL;

    static_assert(!SK::UnscaledOpening<sycl::half>::K_LAUNCHES, "the first pass reads b");
    static_assert(std::is_trivially_copyable_v<SK::UnscaledOpening<double>>,
                  "a kernel functor is copied to the device byte by byte");
} // namespace SushiBLAS
