/**************************************************************************/
/* compile_owner_queue.cpp                                                */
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
 * @file compile_owner_queue.cpp
 * @brief Checks at compile time that an OwnerQueue is empty by default and takes a queue by reference; the build compiles it and no test runner lists it.
 * @author Mustafa Garip
 */

#include <SushiBLAS/tensor/owner_queue.hpp>

#include <functional>
#include <type_traits>

#include <sycl/sycl.hpp>

namespace SushiBLAS
{
    static_assert(std::is_nothrow_default_constructible_v<OwnerQueue>, "no owner needs no queue");
    static_assert(std::is_convertible_v<std::reference_wrapper<sycl::queue>, OwnerQueue>,
                  "an owner names its queue by reference");
    static_assert(!std::is_constructible_v<OwnerQueue, sycl::queue*>,
                  "a pointer, which may be null, names no owner");
    static_assert(!std::is_constructible_v<OwnerQueue, sycl::queue>,
                  "a temporary queue names no owner");
} // namespace SushiBLAS
