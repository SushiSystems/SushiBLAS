/**************************************************************************/
/* compile_substitution_fused_solve.cpp                                   */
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
 * @file compile_substitution_fused_solve.cpp
 * @brief Checks at compile time that SubstitutionFusedSolve<Block> can be copied into a launch; no test runner lists it.
 * @author Mustafa Garip
 */

#include <type_traits>

#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/running_subtraction.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/scaled_opening.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitution_block.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitution_fused_solve.hpp>

namespace SushiBLAS
{
    namespace SK = Kernels::SYCL;

    namespace
    {
        /** @brief Names the dense double block the checks instantiate. */
        using Block = SK::Detail::SubstitutionBlock<double, Kernels::DenseBrick,
                                                    SK::ScaledOpening<double>,
                                                    SK::RunningSubtraction>;
    } // namespace

    static_assert(std::is_copy_constructible_v<SK::Detail::SubstitutionFusedSolve<Block>>,
                  "a kernel functor is copied into its launch");
} // namespace SushiBLAS
