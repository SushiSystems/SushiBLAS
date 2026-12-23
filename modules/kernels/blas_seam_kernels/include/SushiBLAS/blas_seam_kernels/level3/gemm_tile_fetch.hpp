/**************************************************************************/
/* gemm_tile_fetch.hpp                                                    */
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
 * @file gemm_tile_fetch.hpp
 * @brief Declares the fetches of a tiled GEMM, which say how a K tile is read from global memory.
 * @author Mustafa Garip
 * @see modules/kernels/blas_seam_kernels/README.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/traits.hpp>
#include <SushiBLAS/launch/force_inline.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Calls the fetch of a K tile where the compiler places it and reads 16 bytes as a
         *        global-space sycl::vec.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        struct GemmCalledFetch
        {
            /** @brief The name a benchmark prints the fetch by. */
            static constexpr std::string_view K_NAME = "Called";

            /** @brief Calls fetch with the first K-step of the tile; the compiler decides whether to inline it. */
            template<typename Fetch>
            SUSHIBLAS_ALWAYS_INLINE static void call(const Fetch& fetch, std::int64_t k0) noexcept
            {
                fetch(k0);
            }

            /**
             * @brief Copies the Lanes elements that start at p into out, through one sycl::vec.
             * @pre p is 16-byte aligned and points into global memory.
             */
            template<int Lanes, typename T>
            SUSHIBLAS_ALWAYS_INLINE static void load_lanes(const T* p, T* out) noexcept
            {
                using sycl::access::address_space;
                if constexpr (Core::is_complex_v<T>)
                {
                    using R = typename T::value_type;
                    sycl::vec<R, 2 * Lanes> parts;
                    parts.load(0, sycl::address_space_cast<address_space::global_space,
                                                           sycl::access::decorated::no>(
                                      reinterpret_cast<const R*>(p)));
                    #pragma unroll
                    for (int l = 0; l < Lanes; ++l)
                        out[l] = T(parts[2 * l], parts[2 * l + 1]);
                }
                else
                {
                    sycl::vec<T, Lanes> lanes;
                    lanes.load(0, sycl::address_space_cast<address_space::global_space,
                                                           sycl::access::decorated::no>(p));
                    #pragma unroll
                    for (int l = 0; l < Lanes; ++l)
                        out[l] = lanes[l];
                }
            }
        };

        /**
         * @brief Inlines the fetch of a K tile into the kernel loop and reads 16 bytes as one
         *        aligned copy, so the share stays in registers.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        struct GemmInlinedFetch
        {
            /** @brief The name a benchmark prints the fetch by. */
            static constexpr std::string_view K_NAME = "Inlined";

            /** @brief Bytes one lane load reads, and the alignment its address keeps. */
            static constexpr std::size_t K_LOAD_BYTES = 16;

            /** @brief Calls fetch with the first K-step of the tile, inlined at the call. */
            template<typename Fetch>
            SUSHIBLAS_ALWAYS_INLINE static void call(const Fetch& fetch, std::int64_t k0) noexcept
            {
                SUSHIBLAS_INLINE_CALL fetch(k0);
            }

            /**
             * @brief Copies the Lanes elements that start at p into out, in one 16-byte read.
             * @pre p is 16-byte aligned and Lanes elements of T are 16 bytes.
             */
            template<int Lanes, typename T>
            SUSHIBLAS_ALWAYS_INLINE static void load_lanes(const T* p, T* out) noexcept
            {
                static_assert(Lanes * sizeof(T) == K_LOAD_BYTES, "a lane load reads 16 bytes");
                std::memcpy(out, __builtin_assume_aligned(p, K_LOAD_BYTES), K_LOAD_BYTES);
            }
        };

    } // namespace Kernels
} // namespace SushiBLAS
