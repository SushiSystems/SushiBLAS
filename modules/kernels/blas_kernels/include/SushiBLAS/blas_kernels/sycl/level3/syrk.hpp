/**************************************************************************/
/* syrk.hpp                                                               */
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
/*                                                                        */
/* Tiling ported from portBLAS, Copyright (C) Codeplay Software Limited   */
/* Apache-2.0, see NOTICE.md                                              */
/**************************************************************************/

/**
 * @file syrk.hpp
 * @brief Defines the SYCL kernels of SYRK and HERK, which run the product plan_product picks into a TriangleStore.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/gemm_tile_pin.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_strategy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/packed_product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/plan_product.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_kernels.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/settle_product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/describe_operand.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/run_product.hpp>

#include <SushiBLAS/blas_kernels/rank_k_factor.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangle_store.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Computes C = alpha*op(A)*Conj(op(A))^T + beta*C on one triangle of C.
             * @tparam Conj Unconjugated for SYRK, Conjugated for HERK.
             * @tparam Scalar The type of alpha and beta: T, or its real component for HERK.
             * @param scratch Device memory for the packed panels; may be null.
             * @param packing A blocking to pack under in place of the profile's; empty by default.
             */
            template<typename T, typename Conj = Unconjugated, typename Scalar = T>
            [[nodiscard]] sycl::event syrk(sycl::queue& queue, Core::Layout layout,
                             Core::Uplo uplo, Core::Transpose trans,
                             int64_t n, int64_t k,
                             Scalar alpha, const T* a, int64_t lda, int64_t str_a,
                             Scalar beta, T* c, int64_t ldc, int64_t str_c,
                             int64_t batch_size, void* scratch, std::size_t scratch_bytes,
                             const std::vector<sycl::event>& deps,
                             const PackedOverride& packing = PackedOverride{})
            {
                const OperandAccess a_access = operand_access(layout, trans, lda);
                const OperandAccess c_access =
                    operand_access(layout, Core::Transpose::NoTrans, ldc);
                const Detail::TriangleStore<T, Conj, Scalar, Scalar> store(
                    uplo == Core::Uplo::Upper, alpha, beta, c_access);

                const OperandAccess second = second_factor<Conj>(a_access);

                const Device::Profile& profile = Device::profile_for(queue);
                const ProductProblem problem{n, n, k, batch_size, packing};
                const OperandTraits first_traits = describe_operand(a, a_access, str_a);
                const OperandTraits second_traits = describe_operand(a, second, str_a);
                const std::string_view pin = Device::gemm_tile_pin();
                const StoreTraits triangle =
                    ProductKernels<T, OperandAccess, OperandAccess, decltype(store)>::store_traits();

                // The triangle store skips blocks, so the plan keeps to packed, tiled or no-local.
                const ProductPlan planned = plan_product<T>(
                    profile, problem, first_traits, second_traits, triangle, true, pin,
                    GemmStrategy::automatic());
                const ProductPlan plan = settle_product_plan<T>(
                    planned, scratch, scratch_bytes, profile, problem, first_traits,
                    second_traits, triangle, pin);

                return run_product<T>(queue, plan, n, n, k, a, a_access, str_a, a, second, str_a,
                                      c, str_c, batch_size, scratch, deps, store);
            }

        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
