/**************************************************************************/
/* finalize_width.hpp                                                     */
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
 * @file finalize_width.hpp
 * @brief Declares the compile-time check that a reduction finalize keeps the width of its host fold.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <type_traits>

#include <sycl/sycl.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        namespace Detail
        {
            /** @brief Reports whether R is the C++ type of HALF, FLOAT32 or FLOAT64. */
            template<typename R>
            inline constexpr bool is_real_scalar_v =
                std::is_floating_point_v<R> || std::is_same_v<R, sycl::half>;

            /**
             * @brief Reports whether Finalize, handed a fold in Wide, returns a value no narrower than Wide.
             * @tparam Wide The type a host fold hands finalize: double for a sum, whatever the element type.
             * @see modules/operations/MATH_README.md
             */
            template<typename Finalize, typename Wide>
            struct finalize_keeps_width
            {
                /** @brief The type finalize returns for a fold in Wide. */
                using Result = std::decay_t<std::invoke_result_t<const Finalize&, Wide, std::size_t>>;

                /** @brief Holds false only when both types are real scalars and Result is the narrower. */
                static constexpr bool value = !is_real_scalar_v<Result> || !is_real_scalar_v<Wide> ||
                                              sizeof(Result) >= sizeof(Wide);
            };

            /**
             * @brief Refuses at compile time a Finalize that narrows the host fold it is handed.
             * @tparam Wide The type a host fold hands finalize: double for a sum, whatever the element type.
             * @see modules/operations/MATH_README.md
             */
            template<typename Finalize, typename Wide>
            constexpr void require_finalize_keeps_width() noexcept
            {
                // The static_assert states the finalize contract in a sentence; see modules/operations/MATH_README.md.
                static_assert(finalize_keeps_width<Finalize, Wide>::value,
                              "A reduction's finalize must return its value in the type it is "
                              "handed, which is double on the host path of a sum whatever the "
                              "element type. Write it as '[](auto value, std::size_t n) { ... }' "
                              "and let the seam narrow the result; this one returns a narrower "
                              "type.");
            }
        } // namespace Detail
    } // namespace Dispatch
} // namespace SushiBLAS
