/**************************************************************************/
/* fill.hpp                                                               */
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
 * @file fill.hpp
 * @brief Defines fill, the host loop behind every random fill, over the counter and transform of the device kernel.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <SushiBLAS/random_kernels/reference/fill_shape.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace Reference
        {
            namespace Random
            {
                /**
                 * @brief Writes `out[b*K + k] = transform(counter, b)[k]` for every index below @p count, block by block in index order.
                 * @tparam Counter A counter with `block(index)`, `seed()` and `stream()`.
                 * @tparam Transform A callable `(const Counter&, uint64_t block) -> std::array<T, K>`.
                 * @see modules/kernels/random_kernels/README.md
                 */
                template<typename T, typename Counter, typename Transform>
                inline void fill(std::size_t count, T* out, const Counter& counter,
                                 const Transform& transform)
                {
                    constexpr std::size_t K_PER_BLOCK = K_VALUES_PER_BLOCK<Counter, Transform>;
                    const std::size_t blocks = block_count(count, K_PER_BLOCK);

                    for (std::size_t b = 0; b < blocks; ++b)
                    {
                        const auto values = transform(counter, static_cast<uint64_t>(b));
                        for (std::size_t k = 0; k < K_PER_BLOCK; ++k)
                        {
                            const std::size_t i = b * K_PER_BLOCK + k;
                            if (i < count)
                                out[i] = static_cast<T>(values[k]);
                        }
                    }
                }
            } // namespace Random
        } // namespace Reference
    } // namespace Kernels
} // namespace SushiBLAS
