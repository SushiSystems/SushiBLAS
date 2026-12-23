/**************************************************************************/
/* compile_off_diagonal_brick.cpp                                         */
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
 * @file compile_off_diagonal_brick.cpp
 * @brief Checks at compile time that OffDiagonalBrick unwraps a UnitDiagonal brick and keeps any other; no test runner lists it.
 * @author Mustafa Garip
 */

#include <type_traits>

#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/off_diagonal_brick.hpp>
#include <SushiBLAS/blas_kernels/unit_diagonal.hpp>

namespace SushiBLAS
{
    namespace SK = Kernels::SYCL;

    static_assert(std::is_same_v<SK::Detail::OffDiagonalBrick<Kernels::DenseBrick>::Type,
                                 Kernels::DenseBrick>,
                  "a brick with a stored diagonal is kept");
    static_assert(
        std::is_same_v<
            SK::Detail::OffDiagonalBrick<Kernels::UnitDiagonal<Kernels::DenseBrick>>::Type,
            Kernels::DenseBrick>,
        "a unit diagonal is unwrapped");
} // namespace SushiBLAS
