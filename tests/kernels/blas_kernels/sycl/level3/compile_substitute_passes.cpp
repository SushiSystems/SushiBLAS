/**************************************************************************/
/* compile_substitute_passes.cpp                                          */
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
 * @file compile_substitute_passes.cpp
 * @brief Checks at compile time that substitute_passes appends its events to the caller's; no test runner lists it.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/submitted_events.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/block_walk.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitute_passes.hpp>

namespace SushiBLAS
{
    namespace SK = Kernels::SYCL;

    namespace
    {
        /** @brief Stands for a launch callable; never called. */
        struct NoCall
        {
            /** @brief Accepts any arguments. */
            template<typename... Args>
            void operator()(Args&&...) const
            {

            }
        };
    } // namespace

    static_assert(std::is_void_v<decltype(SK::Detail::substitute_passes(
                      std::declval<sycl::queue&>(), SK::Detail::BlockWalk{}, int64_t{}, int64_t{},
                      std::declval<std::vector<sycl::event>&>(),
                      std::declval<Device::SubmittedEvents&>(), NoCall{}, NoCall{}))>,
                  "the recursive walk records into the caller's events");
} // namespace SushiBLAS
