/**************************************************************************/
/* running_subtraction.hpp                                                */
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
 * @file running_subtraction.hpp
 * @brief Defines RunningSubtraction, the update that subtracts each term from a running value.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/arithmetic/multiply_add.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Updates a running value by subtracting each term from it, one at a time,
             *        by a fused multiply-add, whose order in a loop the OpenCL CPU compiler keeps.
             * @see modules/kernels/blas_kernels/README.md
             */
            struct RunningSubtraction
            {
                /** @brief Subtracts coefficient * solved from sum, a real term rounded once. */
                template<typename W>
                SUSHIBLAS_ALWAYS_INLINE void subtract(W& sum, W coefficient,
                                                      W solved) const noexcept
                {
                    sum = Kernels::Detail::multiply_add(W(-coefficient), solved, sum);
                }
            };
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
