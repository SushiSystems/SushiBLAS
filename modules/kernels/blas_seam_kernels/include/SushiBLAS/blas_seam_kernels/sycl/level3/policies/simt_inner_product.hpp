/**************************************************************************/
/* simt_inner_product.hpp                                                 */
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
 * @file simt_inner_product.hpp
 * @brief Declares the inner product of the FLOAT32 tile kernel.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_block_bricks.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /** @brief Adds one K-step of a FLOAT32 block, a fused multiply-add per element. */
                struct FmaInnerProduct
                {
                    using Unit = float;                      /**< What a tile holds. */
                    static constexpr int K_STEPS = 1;        /**< K-steps of one unit. */
                    static constexpr bool K_COMPILED = true; /**< Every pass has the operation. */

                    /** @brief Adds the outer product of @p reg_a and @p reg_b to @p acc. */
                    template<int Rows, int Cols>
                    SUSHIBLAS_ALWAYS_INLINE static void add(float (&acc)[Rows][Cols],
                                                            const float (&reg_a)[Rows],
                                                            const float (&reg_b)[Cols]) noexcept
                    {
                        SUSHIBLAS_INLINE_CALL outer_product_add<true>(acc, reg_a, reg_b);
                    }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
