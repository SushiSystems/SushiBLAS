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
 * @brief Declares run_product, the executor that launches the kernel any ProductPlan names.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/kernel_variant.hpp>
#include <SushiBLAS/launch/submit_nothing.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/product_kernels.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_depth_sliced.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_log.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_stream_k.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/packed_product.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/run_unscratched_product.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Runs op(A) * op(B) into a store on the kernel plan names, scratch included.
             * @tparam Store Has `wants(row0, rows, col0, cols)` and `operator()(c, row, col, sum)`.
             * @pre plan was drawn for this product, device and store; scratch holds its bytes.
             * @param counter A zero cell for a StreamK plan's tickets; without one it runs the
             *        plan's depth slices, else the tiled kernel.
             * @see modules/kernels/blas_seam_kernels/README.md
             */
            template<typename T, typename AccessA, typename AccessB, typename Store>
            [[nodiscard]] Device::SubmittedEvents run_product(
                sycl::queue& queue, const ProductPlan& plan,
                int64_t m, int64_t n, int64_t k,
                const T* a, AccessA a_access, int64_t str_a,
                const T* b, AccessB b_access, int64_t str_b,
                T* c, int64_t str_c, int64_t batch_size, void* scratch,
                const std::vector<sycl::event>& deps, Store store,
                std::uint32_t* counter = nullptr)
            {
                if (m <= 0 || n <= 0 || batch_size <= 0)
                    return Launch::Detail::submit_nothing(queue, deps);

                using Kind = ProductPlan::Kind;
                using Allowed = ProductKernels<T, AccessA, AccessB, Store>;
                Detail::GemmFallbackLog& log = Detail::process_gemm_fallback_log();

                // Only the arms Allowed names are instantiated into the device image.
                switch (plan.kind)
                {
                    case Kind::Packed:
                        Device::note_kernel_variant(Device::KernelVariant::GemmPacked);
                        return Detail::packed_product<T>(queue, plan.packed, m, n, k, a, a_access,
                                                         str_a, b, b_access, str_b, c, str_c,
                                                         scratch, deps, store);
                    case Kind::StreamK:
                        if constexpr (Allowed::K_STREAM_K)
                        {
                            if (const std::optional<sycl::event> shared =
                                    Detail::gemm_stream_k_stored<T>(
                                        queue, plan.stream_k, m, n, k, a, a_access, str_a, b,
                                        b_access, str_b, c, str_c, batch_size, scratch, counter,
                                        deps, store))
                            {
                                Device::note_kernel_variant(Device::KernelVariant::GemmStreamK);
                                return *shared;
                            }
                            // A plan with two slices or more leased their scratch with its own.
                            if (plan.slices.slices >= 2)
                                return Detail::gemm_depth_sliced_stored<T>(
                                    queue, plan.slices, m, n, k, a, a_access, str_a, b, b_access,
                                    str_b, c, str_c, batch_size, scratch, deps, store);
                        }
                        log.warn_rejected_gemm_tile_pin(plan.tile.pin);
                        return Detail::gemm_local_tiled_as<T>(plan.role, queue, m, n, k, a,
                                                              a_access, str_a, b, b_access, str_b,
                                                              c, str_c, batch_size, deps, store);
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
                    case Kind::DepthSplit:
                    case Kind::Tiled:
                    case Kind::NoLocal:
                        break;
                }

                return run_unscratched_product<T>(queue, plan, m, n, k, a, a_access, str_a, b,
                                                  b_access, str_b, c, str_c, batch_size, deps,
                                                  store);
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
