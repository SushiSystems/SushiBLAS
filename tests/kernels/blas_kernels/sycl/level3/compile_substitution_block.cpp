/**************************************************************************/
/* compile_substitution_block.cpp                                         */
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
 * @file compile_substitution_block.cpp
 * @brief Checks at compile time that SubstitutionBlock carries the accumulator of its element and can be copied to a device; no test runner lists it.
 * @author Mustafa Garip
 */

#include <type_traits>

#include <SushiBLAS/arithmetic/accumulator.hpp>

#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/running_subtraction.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/scaled_opening.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitution_block.hpp>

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

    static_assert(std::is_same_v<Block::Wide, Kernels::Accumulator<double>>,
                  "a running value is carried in the accumulator of the element");
    static_assert(std::is_trivially_copyable_v<Block>,
                  "a kernel functor is copied to the device byte by byte");
} // namespace SushiBLAS
