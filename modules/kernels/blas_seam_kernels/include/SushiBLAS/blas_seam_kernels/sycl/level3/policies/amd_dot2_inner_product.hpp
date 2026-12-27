/**************************************************************************/
/* amd_dot2_inner_product.hpp                                             */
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
 * @file amd_dot2_inner_product.hpp
 * @brief Declares the inner product of the HALF tile kernel on AMD v_dot2 instructions.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/NVIDIA_AMD_KERNELS.md
 */

#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Holds whether the pass serves a card with v_dot2_f32_f16 or v_dot2c_f32_f16.
                 *
                 * The code of the family gfx10-1 runs on gfx1012, which has the instruction, and on
                 * gfx1010, which lacks it, so that pass writes the same sum with plain arithmetic.
                 */
#if defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__) && \
    (defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || \
     defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) || \
     defined(__gfx1011__) || defined(__gfx1012__) || defined(__gfx1030__) || \
     defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || \
     defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx10_3_generic__) || defined(__GFX11__) || defined(__GFX12__))
#define SUSHIBLAS_PASS_HAS_AMD_DOT2 1
                inline constexpr bool K_PASS_HAS_AMD_DOT2 = true;
#elif defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__) && defined(__gfx10_1_generic__)
#define SUSHIBLAS_PASS_WRITES_AMD_DOT2 1
                inline constexpr bool K_PASS_HAS_AMD_DOT2 = true;
#else
                inline constexpr bool K_PASS_HAS_AMD_DOT2 = false;
#endif

                /**
                 * @brief Adds two K-steps of a HALF block, one v_dot2 per element: the pair is
                 *        summed in FLOAT32 before it meets the accumulator.
                 */
                struct Dot2InnerProduct
                {
                    using Unit = std::uint32_t;       /**< Two halves of neighbouring K-steps. */
                    static constexpr int K_STEPS = 2; /**< K-steps of one unit. */

                    /** @brief Whether this pass serves a card with the instruction. */
                    static constexpr bool K_COMPILED = K_PASS_HAS_AMD_DOT2;

                    /** @brief Adds the dot products of the pairs of @p reg_a and @p reg_b. */
                    template<int Rows, int Cols>
                    SUSHIBLAS_ALWAYS_INLINE static void add(float (&acc)[Rows][Cols],
                                                            const Unit (&reg_a)[Rows],
                                                            const Unit (&reg_b)[Cols]) noexcept
                    {
                        #pragma unroll
                        for (int ii = 0; ii < Rows; ++ii)
                            #pragma unroll
                            for (int jj = 0; jj < Cols; ++jj)
                                acc[ii][jj] = dot2(reg_a[ii], reg_b[jj], acc[ii][jj]);
                    }

                    private:
                        /** @brief Returns the dot product of two pairs of halves, plus @p sum. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static float dot2(
                            Unit a, Unit b, float sum) noexcept
                        {
#if defined(SUSHIBLAS_PASS_HAS_AMD_DOT2)
                            using Halves = __attribute__((__vector_size__(4))) __fp16;
                            return __builtin_amdgcn_fdot2(sycl::bit_cast<Halves>(a),
                                                          sycl::bit_cast<Halves>(b), sum, false);
#elif defined(SUSHIBLAS_PASS_WRITES_AMD_DOT2)
                            using Halves = __attribute__((__vector_size__(4))) __fp16;
                            const Halves x = sycl::bit_cast<Halves>(a);
                            const Halves y = sycl::bit_cast<Halves>(b);
                            return sum + (static_cast<float>(x[0]) * static_cast<float>(y[0]) +
                                          static_cast<float>(x[1]) * static_cast<float>(y[1]));
#else
                            static_cast<void>(a);
                            static_cast<void>(b);
                            return sum;
#endif
                        }
                };

#undef SUSHIBLAS_PASS_HAS_AMD_DOT2
#undef SUSHIBLAS_PASS_WRITES_AMD_DOT2
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
