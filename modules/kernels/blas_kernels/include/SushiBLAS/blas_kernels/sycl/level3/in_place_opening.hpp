/**************************************************************************/
/* in_place_opening.hpp                                                   */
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
 * @file in_place_opening.hpp
 * @brief Defines InPlaceOpening, the opening that copies b into the workspace before the first pass.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/substitution/running_solution.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Opens the solve before the first pass: a launch copies b into the workspace
             *        when the solution is carried wider than T.
             * @see kernels/README.md
             */
            template<typename T>
            struct InPlaceOpening
            {
                /** @brief Holds whether the opening is a launch of its own. */
                static constexpr bool K_LAUNCHES = RunningSolution<T>::K_NEEDS_WORKSPACE;

                /** @brief Returns the running value of an unknown, which the opening stored. */
                [[nodiscard]] Accumulator<T> running(const T*, const RunningSolution<T>& x,
                                                     int64_t index, bool) const noexcept
                {
                    return x.get(index);
                }
            };
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
