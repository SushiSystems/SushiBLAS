/**************************************************************************/
/* random_fill.hpp                                                        */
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
 * @file random_fill.hpp
 * @brief Declares fill_blocks, which runs one counter and transform through the host loop or the device kernel.
 * @author Mustafa Garip
 * @see modules/operations/random/README.md
 */

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/random_kernels/reference/fill.hpp>
#include <SushiBLAS/random_kernels/sycl/fill.hpp>

#include <SushiBLAS/random/dispatch.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        /**
         * @brief Fills n elements of out from @p transform under @p counter, on the host or on the device.
         * @return The submitted event, or an empty one under ForceReference.
         * @see modules/operations/random/README.md
         */
        template<typename T, typename Counter, typename Transform>
        [[nodiscard]] sycl::event fill_blocks(const RandomFill& fill, int64_t n, T* out,
                                              Counter counter, Transform transform)
        {
            const std::size_t count = static_cast<std::size_t>(n);

            return fill(
                [count, out, counter, transform]
                {
                    Kernels::Reference::Random::fill(count, out, counter, transform);
                },
                [count, out, counter, transform](sycl::queue& q,
                                                 const std::vector<sycl::event>& deps) -> sycl::event
                {
                    return Kernels::SYCL::Random::submit_fill(q, deps, count, out, counter,
                                                              transform);
                });
        }
    } // namespace Dispatch
} // namespace SushiBLAS
