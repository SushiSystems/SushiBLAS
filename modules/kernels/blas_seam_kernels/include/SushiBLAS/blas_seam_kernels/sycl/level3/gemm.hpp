/**************************************************************************/
/* gemm.hpp                                                               */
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
 * @file gemm.hpp
 * @brief Declares gemm and gemm_accessed, which select the SYCL GEMM kernel a product runs.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/gemm_tile_pin.hpp>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_strategy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_depth_split.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_joint_matrix.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_local_tiled.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_no_local.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_staging.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/run_product.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/stored_product.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Computes `C = Epilogue(alpha * X * Y + beta * C)` over access bricks, with the kernel selected.
             * @tparam AccessA Brick with `T at(const T*, int64_t, int64_t) const`; AccessB too.
             * @param beta Exactly zero skips reading C.
             * @param c Must not overlap a or b.
             * @param strategy The kernel to run; the default leaves the choice to the profile.
             * @see modules/kernels/blas_seam_kernels/README.md
             */
            template<typename T, typename AccessA, typename AccessB,
                     typename Epilogue = GemmIdentityEpilogue>
            [[nodiscard]] sycl::event gemm_accessed(sycl::queue& queue,
                            int64_t m, int64_t n, int64_t k,
                            T alpha, const T* a, AccessA a_access, int64_t str_a,
                            const T* b, AccessB b_access, int64_t str_b,
                            T beta, T* c, OperandAccess c_access, int64_t str_c,
                            int64_t batch_size, const std::vector<sycl::event>& deps,
                            Epilogue epilogue = Epilogue{},
                            GemmStrategy strategy = GemmStrategy::automatic())
            {
                const ProductPlan plan = plan_product<T>(
                    Device::profile_for(queue), ProductProblem{m, n, k, batch_size, PackedOverride{}},
                    describe_operand(a, a_access, str_a), describe_operand(b, b_access, str_b),
                    ProductKernels<T, AccessA, AccessB, Detail::GemmStore<T, Epilogue>>::store_traits(), false, Device::gemm_tile_pin(), strategy);

                return run_product<T>(queue, plan, m, n, k, a, a_access, str_a, b, b_access,
                                      str_b, c, str_c, batch_size, nullptr, deps,
                                      Detail::GemmStore<T, Epilogue>(alpha, beta, c_access,
                                                                     epilogue));
            }

            /**
             * @brief Computes `C = Epilogue(alpha * op(A) * op(B) + beta * C)` with the kernel the profile selects.
             * @tparam Epilogue Functor `T operator()(T value, int64_t row, int64_t col) const`, applied before a store.
             * @param beta Exactly zero skips reading C.
             * @param c Must not overlap A or B.
             * @param strategy The kernel to run; the default leaves the choice to the profile.
             * @see modules/kernels/blas_seam_kernels/README.md
             */
            template<typename T, typename Epilogue = GemmIdentityEpilogue>
            [[nodiscard]] sycl::event gemm(sycl::queue& queue, Core::Layout layout,
                            Core::Transpose transA, Core::Transpose transB,
                            int64_t m, int64_t n, int64_t k,
                            T alpha, const T* a, int64_t lda, int64_t str_a,
                            const T* b, int64_t ldb, int64_t str_b,
                            T beta, T* c, int64_t ldc, int64_t str_c,
                            int64_t batch_size, const std::vector<sycl::event>& deps,
                            Epilogue epilogue = Epilogue{},
                            GemmStrategy strategy = GemmStrategy::automatic())
            {
                // C is never transposed in BLAS, so it only ever sees the layout.
                return gemm_accessed<T>(queue, m, n, k,
                                        alpha, a, operand_access(layout, transA, lda), str_a,
                                        b, operand_access(layout, transB, ldb), str_b,
                                        beta, c,
                                        operand_access(layout, Core::Transpose::NoTrans, ldc),
                                        str_c, batch_size, deps, epilogue, strategy);
            }

        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
