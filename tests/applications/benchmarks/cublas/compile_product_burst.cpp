/**************************************************************************/
/* compile_product_burst.cpp                                              */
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
 * @file compile_product_burst.cpp
 * @brief Checks at compile time that a ProductBurst shares no handle and gives seconds.
 * @author Mustafa Garip
 * @see tests/applications/benchmarks/cublas/README.md
 */

#include <product_burst.hpp>

#include <type_traits>
#include <utility>

namespace SushiBLAS::CublasReference
{
    static_assert(!std::is_constructible_v<ProductBurst, const CublasHandle&>,
                  "a burst on a row's handle would read alpha by the pointer mode of the row");
    static_assert(std::is_same_v<decltype(std::declval<const ProductBurst&>().run()), double>,
                  "the device warmer takes the seconds of a burst");
} // namespace SushiBLAS::CublasReference
