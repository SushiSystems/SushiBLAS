/**************************************************************************/
/* multiply_add_chains.hpp                                                */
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
 * @file multiply_add_chains.hpp
 * @brief Declares the kernel of the compute ceiling and the values its chains hold
 * @author Mustafa Garip
 * @see applications/benchmarks/device_ceilings/README.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

namespace SushiBLAS
{
    namespace Ceilings
    {
        /** @brief Holds the chains of one work-item, enough to fill the latency of a step. */
        inline constexpr int K_CHAINS = 8;

        /** @brief Holds the steps one round of the loop makes, so its counter costs little. */
        inline constexpr int K_STEPS_PER_ROUND = 16;

        /**
         * @brief Describes a chain that computes one element a step.
         * @tparam T sycl::half, float or double.
         */
        template<typename T>
        struct ScalarChain
        {
            using Value = T; /**< What a chain holds. */

            /** @brief Holds the elements of a value. */
            static constexpr int K_ELEMENTS = 1;

            /** @brief Returns a value that holds @p x. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static Value filled(float x) noexcept
            {
                return static_cast<T>(x);
            }

            /** @brief Returns a * factor + term, rounded once. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static Value step(Value a, Value factor,
                                                                    Value term) noexcept
            {
                return sycl::fma(a, factor, term);
            }

            /** @brief Returns the sum of the elements of @p a. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static float total(const Value& a) noexcept
            {
                return static_cast<float>(a);
            }
        };

        /**
         * @brief Describes a chain that computes two halves a step, which a device with packed
         *        half arithmetic does in one instruction.
         */
        struct HalfPairChain
        {
#if defined(__SYCL_DEVICE_ONLY__)
            using Value = _Float16 __attribute__((ext_vector_type(2))); /**< What a chain holds. */
#else
            using Value = sycl::vec<sycl::half, 2>; /**< What a chain holds. */
#endif

            /** @brief Holds the elements of a value. */
            static constexpr int K_ELEMENTS = 2;

            /** @brief Returns a value that holds @p x twice. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static Value filled(float x) noexcept
            {
#if defined(__SYCL_DEVICE_ONLY__)
                const Value both = static_cast<_Float16>(x);
                return both;
#else
                return Value(static_cast<sycl::half>(x));
#endif
            }

            /** @brief Returns a * factor + term for both elements, each rounded once. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static Value step(Value a, Value factor,
                                                                    Value term) noexcept
            {
#if defined(__SYCL_DEVICE_ONLY__)
                return __builtin_elementwise_fma(a, factor, term);
#else
                return sycl::fma(a, factor, term);
#endif
            }

            /** @brief Returns the sum of the elements of @p a. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static float total(const Value& a) noexcept
            {
                return static_cast<float>(a[0]) + static_cast<float>(a[1]);
            }
        };

        /** @brief Returns the operations one work-item does in one round. */
        template<typename Chain>
        [[nodiscard]] constexpr double operations_per_round() noexcept
        {
            return 2.0 * Chain::K_ELEMENTS * K_CHAINS * K_STEPS_PER_ROUND;
        }

        /**
         * @brief Runs K_CHAINS independent chains of multiply-adds on each of @p items work-items.
         * @tparam Chain A ScalarChain or HalfPairChain.
         * @param sink One value a work-item, which keeps the chains alive.
         */
        template<typename Chain>
        [[nodiscard]] sycl::event multiply_add_chains(sycl::queue& queue, float* sink,
                                                      std::size_t items, std::uint32_t rounds,
                                                      const std::vector<sycl::event>& deps)
        {
            return queue.submit([&](sycl::handler& h)
            {
                h.depends_on(deps);
                h.parallel_for(sycl::range<1>(items), [=](sycl::id<1> id)
                {
                    using Value = typename Chain::Value;
                    const Value factor = Chain::filled(0.5F);
                    const Value term = Chain::filled(0.25F);
                    const float seed = static_cast<float>(id[0] % 5U);

                    Value chains[K_CHAINS];
                    #pragma unroll
                    for (int c = 0; c < K_CHAINS; ++c)
                        chains[c] = Chain::filled(seed + static_cast<float>(c));
                    for (std::uint32_t round = 0; round < rounds; ++round)
                        #pragma unroll
                        for (int step = 0; step < K_STEPS_PER_ROUND; ++step)
                            #pragma unroll
                            for (int c = 0; c < K_CHAINS; ++c)
                                chains[c] = Chain::step(chains[c], factor, term);

                    float sum = 0.0F;
                    #pragma unroll
                    for (int c = 0; c < K_CHAINS; ++c)
                        sum += Chain::total(chains[c]);
                    sink[id[0]] = sum;
                });
            });
        }
    } // namespace Ceilings
} // namespace SushiBLAS
