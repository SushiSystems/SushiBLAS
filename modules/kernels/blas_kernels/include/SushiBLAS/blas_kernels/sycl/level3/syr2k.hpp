/**************************************************************************/
/* syr2k.hpp                                                              */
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
 * @file syr2k.hpp
 * @brief Defines the SYCL kernel of SYR2K and HER2K as two planned products into a TriangleStore.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstdint>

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
#include <SushiBLAS/blas_seam_kernels/sycl/level3/describe_operand.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/run_unscratched_product.hpp>

#include <SushiBLAS/blas_kernels/rank_k_factor.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangle_store.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Computes C = alpha * op(A) * Conj(op(B))^T
             *        + Conj(alpha) * op(B) * Conj(op(A))^T + beta * C on one triangle of C.
             * @tparam Conj Unconjugated for SYR2K, Conjugated for HER2K.
             * @tparam Scalar The type of beta: T for SYR2K, the real component type for HER2K.
             * @see modules/kernels/blas_kernels/README.md
             */
            template<typename T, typename Conj = Unconjugated, typename Scalar = T>
            [[nodiscard]] sycl::event syr2k(sycl::queue& queue, Core::Layout layout,
                                            Core::Uplo uplo, Core::Transpose trans,
                                            int64_t n, int64_t k,
                                            T alpha, const T* a, int64_t lda, int64_t str_a,
                                            const T* b, int64_t ldb, int64_t str_b,
                                            Scalar beta, T* c, int64_t ldc, int64_t str_c,
                                            int64_t batch_size,
                                            const std::vector<sycl::event>& deps)
            {
                const bool upper = (uplo == Core::Uplo::Upper);
                const OperandAccess a_rows = operand_access(layout, trans, lda);
                const OperandAccess b_rows = operand_access(layout, trans, ldb);
                const OperandAccess c_access =
                    operand_access(layout, Core::Transpose::NoTrans, ldc);
                const Device::Profile& profile = Device::profile_for(queue);
                const ProductProblem problem{n, n, k, batch_size, PackedOverride{}};
                const OperandAccess b_second = second_factor<Conj>(b_rows);
                const OperandAccess a_second = second_factor<Conj>(a_rows);

                // The triangle store skips blocks and there is no scratch: tiled or no-local.
                const ProductPlan first_plan = plan_product<T>(
                    profile, problem, describe_operand(a, a_rows, str_a),
                    describe_operand(b, b_second, str_b), ProductKernels<T, OperandAccess, OperandAccess, Detail::TriangleStore<T, Unconjugated, T, Scalar>>::store_traits(), false,
                    Device::gemm_tile_pin(), GemmStrategy::automatic());
                const ProductPlan second_plan = plan_product<T>(
                    profile, problem, describe_operand(b, b_rows, str_b),
                    describe_operand(a, a_second, str_a), ProductKernels<T, OperandAccess, OperandAccess, Detail::TriangleStore<T, Unconjugated, T, Scalar>>::store_traits(), false,
                    Device::gemm_tile_pin(), GemmStrategy::automatic());

                // The diagonal is forced real only at the second store, once both halves are in.
                const sycl::event first = run_unscratched_product<T>(
                    queue, first_plan, n, n, k, a, a_rows, str_a, b, b_second, str_b, c, str_c,
                    batch_size, deps,
                    Detail::TriangleStore<T, Unconjugated, T, Scalar>(upper, alpha, beta,
                                                                      c_access));

                return run_unscratched_product<T>(
                    queue, second_plan, n, n, k, b, b_rows, str_b, a, a_second, str_a, c, str_c,
                    batch_size, {first},
                    Detail::TriangleStore<T, Conj, T, Scalar>(upper, Conj::apply(alpha),
                                                              Scalar(1), c_access));
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
