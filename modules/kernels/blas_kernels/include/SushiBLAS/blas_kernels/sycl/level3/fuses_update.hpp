/**************************************************************************/
/* fuses_update.hpp                                                       */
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
 * @file fuses_update.hpp
 * @brief Defines FusesUpdate, the trait that names an update launch policy able to fuse.
 * @author Mustafa Garip
 */

#pragma once

#include <type_traits>

#include <SushiBLAS/blas_kernels/sycl/level3/fused_vector_update.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /** @brief Is true when an update launch policy can fuse into the next block's solve. */
                template<typename UpdateLauncher>
                struct FusesUpdate : std::false_type
                {

                };

                /** @brief Is true: FusedVectorUpdate fuses where its gate allows. */
                template<typename Unfused, typename Gate>
                struct FusesUpdate<FusedVectorUpdate<Unfused, Gate>> : std::true_type
                {

                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
