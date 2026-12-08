/**************************************************************************/
/* compile_fused_vector_update.cpp                                        */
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
 * @file compile_fused_vector_update.cpp
 * @brief Checks at compile time that FusedVectorUpdate holds no state and gates through PlannedFusion by default; no test runner lists it.
 * @author Mustafa Garip
 */

#include <type_traits>

#include <SushiBLAS/blas_kernels/sycl/level3/fused_vector_update.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/indexed_update.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/planned_fusion.hpp>

namespace SushiBLAS
{
    namespace SK = Kernels::SYCL;

    static_assert(std::is_empty_v<SK::FusedVectorUpdate<SK::IndexedUpdate>>,
                  "an update launch policy holds no state");
    static_assert(std::is_same_v<SK::FusedVectorUpdate<SK::IndexedUpdate>,
                                 SK::FusedVectorUpdate<SK::IndexedUpdate, SK::PlannedFusion>>,
                  "the device plan gates fusion unless a gate is named");
} // namespace SushiBLAS
