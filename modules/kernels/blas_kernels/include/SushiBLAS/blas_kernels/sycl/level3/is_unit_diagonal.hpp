/**************************************************************************/
/* is_unit_diagonal.hpp                                                   */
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
 * @file is_unit_diagonal.hpp
 * @brief Defines IsUnitDiagonal, the trait that names a brick read with a unit diagonal.
 * @author Mustafa Garip
 */

#pragma once

#include <type_traits>

#include <SushiBLAS/blas_kernels/unit_diagonal.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /** @brief Is true when Brick reads its diagonal as one without a load. */
                template<typename Brick>
                struct IsUnitDiagonal : std::false_type
                {

                };

                /** @brief Is true when Brick reads its diagonal as one without a load. */
                template<typename Inner>
                struct IsUnitDiagonal<UnitDiagonal<Inner>> : std::true_type
                {

                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
