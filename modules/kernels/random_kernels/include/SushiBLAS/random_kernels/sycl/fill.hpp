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
 * @brief Declares submit_fill_from and submit_fill, the one device kernel behind every random fill and every part of one.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/launch_1d.hpp>

#include <SushiBLAS/random_kernels/reference/fill_shape.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Random
            {
                /**
                 * @brief Submits `out[i] = transform(counter, first_block + i / K)[i % K]` for every i below @p count, one work-item per block.
                 * @tparam Counter A counter with `block(index)`, `seed()` and `stream()`, such as PhiloxCounter.
                 * @tparam Transform A callable `(const Counter&, uint64_t block) -> std::array<T, K>`, device-copyable.
                 * @return The event of the submitted kernel.
                 * @see modules/kernels/random_kernels/README.md
                 */
                template<typename T, typename Counter, typename Transform>
                [[nodiscard]] inline sycl::event submit_fill_from(sycl::queue& q, const std::vector<sycl::event>& deps,
                                                                  uint64_t first_block, std::size_t count, T* out,
                                                                  Counter counter, Transform transform)
                {
                    constexpr std::size_t K_PER_BLOCK =
                        Kernels::Reference::Random::K_VALUES_PER_BLOCK<Counter, Transform>;
                    const std::size_t blocks = Kernels::Reference::Random::block_count(count, K_PER_BLOCK);
                    const bool wide_aligned = Launch::is_vector_aligned(out);

                    return q.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        Launch::indexed(h, q, blocks, [=](std::size_t b)
                        {
                            const auto values = transform(counter, first_block + static_cast<uint64_t>(b));
                            const std::size_t base = b * K_PER_BLOCK;
                            if (wide_aligned && base + K_PER_BLOCK <= count)
                            {
                                if constexpr (K_PER_BLOCK == 4 && sizeof(T) == 4 &&
                                              !Core::is_complex_v<T>)
                                {
                                    const sycl::vec<T, 4> packed(
                                        static_cast<T>(values[0]), static_cast<T>(values[1]),
                                        static_cast<T>(values[2]), static_cast<T>(values[3]));
                                    *reinterpret_cast<sycl::vec<T, 4>*>(out + base) = packed;
                                    return;
                                }
                                else if constexpr (K_PER_BLOCK == 4 && sizeof(T) == 8 &&
                                                   !Core::is_complex_v<T>)
                                {
                                    const sycl::vec<T, 2> lo(static_cast<T>(values[0]),
                                                             static_cast<T>(values[1]));
                                    const sycl::vec<T, 2> hi(static_cast<T>(values[2]),
                                                             static_cast<T>(values[3]));
                                    *reinterpret_cast<sycl::vec<T, 2>*>(out + base) = lo;
                                    *reinterpret_cast<sycl::vec<T, 2>*>(out + base + 2) = hi;
                                    return;
                                }
                                else if constexpr (K_PER_BLOCK == 2 && sizeof(T) == 8 &&
                                                   !Core::is_complex_v<T>)
                                {
                                    const sycl::vec<T, 2> packed(static_cast<T>(values[0]),
                                                                 static_cast<T>(values[1]));
                                    *reinterpret_cast<sycl::vec<T, 2>*>(out + base) = packed;
                                    return;
                                }
                            }
                            for (std::size_t k = 0; k < K_PER_BLOCK; ++k)
                            {
                                const std::size_t i = base + k;
                                if (i < count)
                                    out[i] = static_cast<T>(values[k]);
                            }
                        });
                    });
                }

                /**
                 * @brief Submits `out[b*K + k] = transform(counter, b)[k]` for every index below @p count, one work-item per block b.
                 * @tparam Counter A counter with `block(index)`, `seed()` and `stream()`, such as PhiloxCounter.
                 * @tparam Transform A callable `(const Counter&, uint64_t block) -> std::array<T, K>`, device-copyable.
                 * @return The event of the submitted kernel.
                 * @see modules/kernels/random_kernels/README.md
                 */
                template<typename T, typename Counter, typename Transform>
                [[nodiscard]] inline sycl::event submit_fill(sycl::queue& q, const std::vector<sycl::event>& deps,
                                                             std::size_t count, T* out, Counter counter,
                                                             Transform transform)
                {
                    return submit_fill_from(q, deps, 0, count, out, counter, transform);
                }
            } // namespace Random
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
