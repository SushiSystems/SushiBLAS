/**************************************************************************/
/* run_unscratched_product.hpp                                            */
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
 * @file run_unscratched_product.hpp
 * @brief Declares run_unscratched_product, the executor of a ProductPlan drawn without scratch.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/core/product_precision.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/kernel_variant.hpp>
#include <SushiBLAS/launch/submit_nothing.hpp>

#include <SushiBLAS/blas_seam_kernels/blas_seam_kernels_log_category.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_kernels.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tensor_float_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_depth_split.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_joint_matrix.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_local_tiled.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_log.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_no_local.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Notes the tiled kernel variant for one shape and runs it into store.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename Shape, typename AccessA, typename AccessB,
                         typename Store>
                [[nodiscard]] sycl::event launch_local_tiled(
                    sycl::queue& queue,
                    int64_t m, int64_t n, int64_t k,
                    const T* a, AccessA a_access, int64_t str_a,
                    const T* b, AccessB b_access, int64_t str_b,
                    T* c, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps, Store store)
                {
                    Device::note_kernel_variant(Device::KernelVariant::GemmLocalTiled);

                    return gemm_local_tiled_stored<T, Shape>(
                        queue, m, n, k, a, a_access, str_a, b, b_access, str_b, c, str_c,
                        batch_size, deps, store);
                }

                /**
                 * @brief Launches the tiled kernel with the shape one role compiles to for T, its
                 *        factors rounded as @p precision says.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename AccessA, typename AccessB, typename Store>
                [[nodiscard]] sycl::event gemm_local_tiled_as(
                    GemmTileRole role, Core::ProductPrecision precision, sycl::queue& queue,
                    int64_t m, int64_t n, int64_t k,
                    const T* a, AccessA a_access, int64_t str_a,
                    const T* b, AccessB b_access, int64_t str_b,
                    T* c, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps, Store store)
                {
                    return visit_product_tile<T>(role, precision, [&](auto tile)
                    {
                        return launch_local_tiled<T, typename decltype(tile)::Shape>(
                            queue, m, n, k, a, a_access, str_a, b, b_access, str_b, c, str_c,
                            batch_size, deps, store);
                    });
                }

                /**
                 * @brief Notes the no-local kernel variant and runs it into store.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename AccessA, typename AccessB, typename Store>
                [[nodiscard]] sycl::event launch_no_local(
                    sycl::queue& queue, const Device::Profile& profile,
                    int64_t m, int64_t n, int64_t k,
                    const T* a, AccessA a_access, int64_t str_a,
                    const T* b, AccessB b_access, int64_t str_b,
                    T* c, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps, Store store)
                {
                    Device::note_kernel_variant(Device::KernelVariant::GemmNoLocal);

                    return gemm_no_local_stored<T>(queue, profile, m, n, k, a, a_access, str_a, b,
                                                   b_access, str_b, c, str_c, batch_size, deps,
                                                   store);
                }
            } // namespace Detail

            /**
             * @brief Runs op(A) * op(B) into a store on the kernel plan names, for a caller that
             *        holds no scratch: the matrix units, the depth split, the tiled or the no-local
             *        kernel. No kernel that takes scratch is instantiated.
             * @tparam Store As run_product takes it.
             * @pre plan was drawn without scratch for this product, device and store.
             * @see modules/kernels/blas_seam_kernels/README.md
             */
            template<typename T, typename AccessA, typename AccessB, typename Store>
            [[nodiscard]] sycl::event run_unscratched_product(
                sycl::queue& queue, const ProductPlan& plan,
                int64_t m, int64_t n, int64_t k,
                const T* a, AccessA a_access, int64_t str_a,
                const T* b, AccessB b_access, int64_t str_b,
                T* c, int64_t str_c, int64_t batch_size,
                const std::vector<sycl::event>& deps, Store store)
            {
                if (m <= 0 || n <= 0 || batch_size <= 0)
                    return Launch::Detail::submit_nothing(queue, deps);

                using Kind = ProductPlan::Kind;
                using Allowed = ProductKernels<T, AccessA, AccessB, Store>;
                Detail::GemmFallbackLog& log = Detail::process_gemm_fallback_log();

                // Only the arms Allowed names are instantiated into the device image.
                switch (plan.kind)
                {
                    case Kind::JointMatrix:
                        if constexpr (Allowed::K_JOINT_MATRIX)
                        {
                            Device::note_kernel_variant(Device::KernelVariant::GemmJointMatrix);
                            return gemm_joint_matrix_stored(queue, m, n, k, a, a_access, str_a, b,
                                                            b_access, str_b, c, str_c, batch_size,
                                                            deps, store);
                        }
                        break;
                    case Kind::DepthSplit:
                        if constexpr (Allowed::K_DEPTH_SPLIT)
                        {
                            Device::note_kernel_variant(Device::KernelVariant::GemmDepthSplit);
                            return Detail::gemm_depth_split_stored<T>(
                                queue, plan.split, m, n, k, a, a_access, str_a, b, b_access,
                                str_b, c, str_c, batch_size, deps, store);
                        }
                        break;
                    case Kind::Tiled:
                        log.warn_rejected_gemm_tile_pin(plan.tile.pin);
                        log.state_applied_gemm_tile_pin(plan.tile, m, n, k);
                        return Detail::gemm_local_tiled_as<T>(
                            plan.role, plan.precision, queue, m, n, k, a, a_access, str_a, b,
                            b_access, str_b, c, str_c, batch_size, deps, store);
                    case Kind::Packed:
                    case Kind::StreamK:
                    case Kind::DepthSliced:
                    case Kind::NoLocal:
                        break;
                }

                SB_ASSERT(K_BLAS_SEAM_KERNELS_LOG_CATEGORY, plan.kind == Kind::NoLocal,
                          "a product plan names a kernel its store, operands or scratch rule out");
                const Device::Profile& profile = Device::profile_for(queue);
                if (plan.falls_back)
                {
                    using Balanced = GemmTile<T, GemmTileRole::Balanced>;
                    log.warn_rejected_gemm_tile_pin(plan.tile.pin);
                    log.warn_no_local_fallback(profile, Balanced::local_mem_bytes(),
                                               Balanced::K_WG_ITEMS);
                }
                return Detail::launch_no_local<T>(queue, profile, m, n, k, a, a_access, str_a, b,
                                                  b_access, str_b, c, str_c, batch_size, deps,
                                                  store);
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
