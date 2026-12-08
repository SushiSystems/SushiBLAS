/**************************************************************************/
/* leaf_term_reads.hpp                                                    */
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
 * @file leaf_term_reads.hpp
 * @brief Declares the strided reads a term of a shared fold reads its inputs through.
 * @author Mustafa Garip
 */


#pragma once

#include <cstddef>
#include <cstdint>
#include <tuple>
#include <type_traits>

namespace SushiBLAS
{
    namespace Reduce
    {
        /**
         * @struct StridedRead
         * @brief Reads element i of one input of a shared fold at its increment.
         */
        template<typename T>
        struct StridedRead
        {
            const T* base;          /**< The input's first element read. */
            std::int64_t increment; /**< Elements from one read to the next. */

            /** @brief Returns element i. */
            [[nodiscard]] T operator()(std::size_t i) const noexcept
            {
                return base[static_cast<std::int64_t>(i) * increment];
            }
        };

        /**
         * @struct LeafReads
         * @brief Holds the reads of the N inputs of a shared fold, in the order of its bindings.
         */
        template<typename T, std::size_t N>
        struct LeafReads
        {
            StridedRead<T> at[N]; /**< The read of each input. */
        };

        /**
         * @struct LeafInputReads
         * @brief Holds the reads of the inputs of a shared fold whose inputs each have their own
         *        element type, in the order of its bindings; `std::get<k>(at)` reads input k.
         */
        template<typename... Ts>
        struct LeafInputReads
        {
            std::tuple<StridedRead<Ts>...> at; /**< The read of each input. */
        };

        /**
         * @brief Returns how many terms one element of an input gives: Term::K_TERMS_PER_ELEMENT, or 1.
         * @see modules/foundation/reduction/README.md
         */
        template<typename Term, typename = void>
        struct leaf_terms_per_element : std::integral_constant<std::size_t, 1>
        {

        };

        /** @brief Holds Term::K_TERMS_PER_ELEMENT. */
        template<typename Term>
        struct leaf_terms_per_element<Term, std::void_t<decltype(Term::K_TERMS_PER_ELEMENT)>>
            : std::integral_constant<std::size_t, Term::K_TERMS_PER_ELEMENT>
        {

        };
    } // namespace Reduce
} // namespace SushiBLAS
