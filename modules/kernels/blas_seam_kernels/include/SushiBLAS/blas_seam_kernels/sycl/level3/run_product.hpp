/**************************************************************************/
/* run_product.hpp                                                        */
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
 * @file run_product.hpp
 * @brief Declares run_product, the one executor that launches the kernel a ProductPlan names.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <type_traits>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/kernel_variant.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>

#include <SushiBLAS/blas_seam_kernels/blas_seam_kernels_log_category.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_operand_traits.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_depth_sliced.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_depth_split.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_joint_matrix.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_local_tiled.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_log.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_no_local.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/packed_product.hpp>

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
                 * @brief Launches the tiled kernel with the shape one role compiles to for T.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename AccessA, typename AccessB, typename Store>
                [[nodiscard]] sycl::event gemm_local_tiled_as(
                    GemmTileRole role, sycl::queue& queue,
                    int64_t m, int64_t n, int64_t k,
                    const T* a, AccessA a_access, int64_t str_a,
                    const T* b, AccessB b_access, int64_t str_b,
                    T* c, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps, Store store)
                {
                    return visit_gemm_tile<T>(role, [&](auto tile)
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
             * @brief Returns what the chooser reads of one operand of T.
             * @param stride_batch Elements between the operands of two batch entries.
             * @see modules/kernels/blas_seam_kernels/README.md
             */
            template<typename T, typename Access>
            [[nodiscard]] OperandTraits describe_operand(const T* p, const Access& access,
                                                         int64_t stride_batch) noexcept
            {
                OperandTraits traits;
                traits.rows_contiguous = GemmOperandTraits<Access>::rows_contiguous(access);
                if constexpr (std::is_same<T, sycl::half>::value &&
                              GemmOperandTraits<Access>::K_MATRIX_FRAGMENTS)
                    traits.matrix_fragments = Detail::joint_matrix_operand(p, access, stride_batch);
                else
                    (void)p, (void)stride_batch;
                return traits;
            }

            /**
             * @brief Runs op(A) * op(B) into a store on the kernel plan names.
             * @tparam Store Has `wants(row0, rows, col0, cols)` and `operator()(c, row, col, sum)`.
             * @pre plan is from plan_product or settle_product_plan for this product, on the
             *      device of queue, with ProductKernels' store traits; scratch holds its bytes.
             * @return One event, or the slice kernel's and then the fold kernel's.
             * @see modules/kernels/blas_seam_kernels/README.md
             */
            template<typename T, typename AccessA, typename AccessB, typename Store>
            [[nodiscard]] Device::SubmittedEvents run_product(
                sycl::queue& queue, const ProductPlan& plan,
                int64_t m, int64_t n, int64_t k,
                const T* a, AccessA a_access, int64_t str_a,
                const T* b, AccessB b_access, int64_t str_b,
                T* c, int64_t str_c, int64_t batch_size, void* scratch,
                const std::vector<sycl::event>& deps, Store store)
            {
                using Kind = ProductPlan::Kind;
                using Allowed = ProductKernels<T, AccessA, AccessB, Store>;
                const Device::Profile& profile = Device::profile_for(queue);
                Detail::GemmFallbackLog& log = Detail::process_gemm_fallback_log();

                // Only the arms Allowed names are instantiated into the device image.
                switch (plan.kind)
                {
                    case Kind::Packed:
                        Device::note_kernel_variant(Device::KernelVariant::GemmPacked);
                        return Detail::packed_product<T>(queue, plan.packed, m, n, k, a, a_access,
                                                         str_a, b, b_access, str_b, c, str_c,
                                                         scratch, deps, store);
                    case Kind::DepthSliced:
                        if constexpr (Allowed::K_DEPTH_SLICED)
                        {
                            log.warn_rejected_gemm_tile_pin(plan.slices.pin);
                            return Detail::gemm_depth_sliced_stored<T>(
                                queue, plan.slices, m, n, k, a, a_access, str_a, b, b_access,
                                str_b, c, str_c, batch_size, scratch, deps, store);
                        }
                        break;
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
                        return Detail::gemm_local_tiled_as<T>(plan.role, queue, m, n, k, a,
                                                              a_access, str_a, b, b_access, str_b,
                                                              c, str_c, batch_size, deps, store);
                    case Kind::NoLocal:
                        break;
                }

                SB_ASSERT(K_BLAS_SEAM_KERNELS_LOG_CATEGORY, plan.kind == Kind::NoLocal,
                          "a product plan names a kernel its store or operands cannot take");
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
