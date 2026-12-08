/**************************************************************************/
/* compile_fuses_update.cpp                                               */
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
 * @file compile_fuses_update.cpp
 * @brief Checks at compile time that FusesUpdate tells a fusing update policy from one that does not fuse; no test runner lists it.
 * @author Mustafa Garip
 */

#include <type_traits>

#include <SushiBLAS/blas_kernels/sycl/level3/fused_vector_update.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/fuses_update.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/indexed_update.hpp>

namespace SushiBLAS
{
    namespace SK = Kernels::SYCL;

    static_assert(!SK::Detail::FusesUpdate<SK::IndexedUpdate>::value,
                  "an unfused update policy does not fuse");
    static_assert(SK::Detail::FusesUpdate<SK::FusedVectorUpdate<SK::IndexedUpdate>>::value,
                  "FusedVectorUpdate fuses");
} // namespace SushiBLAS
