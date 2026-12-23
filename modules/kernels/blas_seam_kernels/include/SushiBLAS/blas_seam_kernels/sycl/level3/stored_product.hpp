/**************************************************************************/
/* stored_product.hpp                                                     */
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
 * @file stored_product.hpp
 * @brief Declares stored_product, which runs the tiled or the no-local GEMM kernel into a caller's store.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/gemm_tile_pin.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_strategy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/plan_product.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/describe_operand.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/run_unscratched_product.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Runs op(A) * op(B) into a caller's store that may skip blocks: on the tiled
             *        kernel in the role plan_product picks, else on the no-local kernel.
             * @tparam Store As run_product takes it.
             * @see modules/kernels/blas_seam_kernels/README.md
             */
            template<typename T, typename AccessA, typename AccessB, typename Store>
            [[nodiscard]] sycl::event stored_product(
                sycl::queue& queue, const Device::Profile& profile,
                int64_t m, int64_t n, int64_t k,
                const T* a, AccessA a_access, int64_t str_a,
                const T* b, AccessB b_access, int64_t str_b,
                T* c, int64_t str_c,
                int64_t batch_size, const std::vector<sycl::event>& deps, Store store)
            {
                const ProductPlan plan = plan_product<T>(
                    profile, ProductProblem{m, n, k, batch_size, PackedOverride{}},
                    describe_operand(a, a_access, str_a), describe_operand(b, b_access, str_b),
                    StoreTraits{false}, false, Device::gemm_tile_pin(), GemmStrategy::automatic());

                return run_unscratched_product<T>(queue, plan, m, n, k, a, a_access, str_a, b,
                                                  b_access, str_b, c, str_c, batch_size, deps,
                                                  store);
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
