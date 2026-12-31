/**************************************************************************/
/* gemm_local_tiled.hpp                                                   */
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
 * @file gemm_local_tiled.hpp
 * @brief Declares the GEMM launch that tiles its operands through local memory.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/outer_groups.hpp>

#include <SushiBLAS/blas_seam_kernels/blas_seam_kernels_log_category.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_fast_float.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_half_pairs.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_staging.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/generic_tiled_kernel.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/tiled_launch.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Computes a product through GenericTiledKernel, whatever its type is.
                 * @tparam Lanes As submit_tiled takes it.
                 */
                template<int Lanes, typename T, typename Shape, typename AccessA, typename AccessB,
                         typename Out, typename Store>
                [[nodiscard]] sycl::event gemm_generic_tiled_stored(
                    sycl::queue& queue, int64_t m, int64_t n, int64_t k, const T* a,
                    const AccessA& a_access, int64_t str_a, const T* b, const AccessB& b_access,
                    int64_t str_b, Out* c, int64_t str_c, int64_t batch_size,
                    const std::vector<sycl::event>& deps, const Store& store,
                    const DepthSlices& slices)
                {
                    using Kernel = GenericTiledKernel<T, Shape, AccessA, AccessB, Out, Store>;
                    using Tile = sycl::local_accessor<typename Kernel::Element, 1>;

                    // Each operand is staged along the axis its elements are adjacent on.
                    const StagePlan a_plan =
                        stage_plan<Shape::K_BLOCK_M, Shape::K_TILE_K>(a, a_access, str_a);
                    const StagePlan b_plan =
                        stage_plan<Shape::K_TILE_K, Shape::K_BLOCK_N>(b, b_access, str_b);
                    return submit_tiled<typename Kernel::Element, Lanes>(
                        queue, tiled_launch_range<Shape>(m, n, batch_size, slices), deps,
                        Kernel::K_STAGE_A_FRAGS, Kernel::K_STAGE_B_FRAGS,
                        [&](const Tile& tile_a, const Tile& tile_b)
                        {
                            return Kernel{m, n, k, a, a_access, str_a, a_plan, b, b_access, str_b,
                                          b_plan, c, str_c, store, slices, tile_a, tile_b};
                        });
                }

                /**
                 * @brief Computes a product through the first tiled kernel that serves it: the fast
                 *        FLOAT32 kernel, the HALF pair kernel, else the generic one.
                 * @tparam Lanes As submit_tiled takes it.
                 * @pre As gemm_local_tiled_stored.
                 */
                template<int Lanes, typename T, typename Shape, typename AccessA, typename AccessB,
                         typename Out, typename Store>
                [[nodiscard]] sycl::event gemm_local_tiled_at(
                    sycl::queue& queue, int64_t m, int64_t n, int64_t k, const T* a,
                    const AccessA& a_access, int64_t str_a, const T* b, const AccessB& b_access,
                    int64_t str_b, Out* c, int64_t str_c, int64_t batch_size,
                    const std::vector<sycl::event>& deps, const Store& store,
                    const DepthSlices& slices)
                {
                    const Device::Profile& profile = Device::profile_for(queue);
                    if constexpr (runs_fast_float<T, Shape, AccessA, AccessB>())
                    {
                        if ((slices.count == 1 || slices.depth % 4 == 0) &&
                            hosts_double_tile<Shape>(profile))
                            return gemm_fast_float_stored<Lanes, Shape>(
                                queue, m, n, k, a, a_access, str_a, b, b_access, str_b, c, str_c,
                                batch_size, deps, store, slices);
                    }
                    if constexpr (K_DOT2_VERIFIED && runs_half_pairs<T, Shape, AccessA, AccessB>())
                    {
                        if (half_pairs_fit<Shape>(profile, a, a_access, str_a, b, b_access, str_b,
                                                  slices))
                            return gemm_half_pairs_stored<Shape>(
                                queue, m, n, k, a, a_access, str_a, b, b_access, str_b, c, str_c,
                                batch_size, deps, store, slices);
                    }
                    return gemm_generic_tiled_stored<Lanes, T, typename Shape::Exact>(
                        queue, m, n, k, a, a_access, str_a, b, b_access, str_b, c, str_c,
                        batch_size, deps, store, slices);
                }

                /**
                 * @brief Computes op(A) * op(B) by tiling both through local memory and hands each
                 *        sum to a store.
                 * @tparam Store Has `wants(row0, rows, col0, cols)` and `operator()(c, row, col,
                 *         sum)`, both forced inline.
                 * @pre The local allocation fits the device; the caller checks this.
                 * @param slices Cuts of whole K tiles, slice s writing from c + s * c_stride.
                 */
                template<typename T, typename Shape, typename AccessA, typename AccessB,
                         typename Out, typename Store>
                [[nodiscard]] sycl::event gemm_local_tiled_stored(
                    sycl::queue& queue,
                    int64_t m, int64_t n, int64_t k,
                    const T* a, AccessA a_access, int64_t str_a,
                    const T* b, AccessB b_access, int64_t str_b,
                    Out* c, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps,
                    Store store, DepthSlices slices = DepthSlices{})
                {
                    SB_ASSERT(K_BLAS_SEAM_KERNELS_LOG_CATEGORY, Device::hosts_local_tile(
                                  Device::profile_for(queue),
                                  {Shape::local_mem_bytes(),
                                   static_cast<std::size_t>(Shape::K_WG_ITEMS)}),
                              "gemm_local_tiled_stored launched on a device that cannot host its "
                              "local tile");
                    SB_ASSERT(K_BLAS_SEAM_KERNELS_LOG_CATEGORY,
                              slices.count == 1 || slices.depth % Shape::K_TILE_K == 0,
                              "a depth slice must hold whole K tiles");

                    return Launch::Detail::submit_in_batches(
                        batch_size, most_batch_entries(slices), deps,
                        [&](int64_t first, int64_t entries, const std::vector<sycl::event>& after)
                    {
                        const T* first_a = a + first * str_a;
                        const T* first_b = b + first * str_b;
                        Out* first_c = c + first * str_c;
                        if constexpr (K_SIMD16_TILE_VERIFIED)
                        {
                            if (pins_tile_lanes(Device::profile_for(queue)))
                                return gemm_local_tiled_at<K_INTEL_TILE_LANES, T, Shape>(
                                    queue, m, n, k, first_a, a_access, str_a, first_b, b_access,
                                    str_b, first_c, str_c, entries, after, store, slices);
                        }
                        return gemm_local_tiled_at<K_DEVICE_LANES, T, Shape>(
                            queue, m, n, k, first_a, a_access, str_a, first_b, b_access, str_b,
                            first_c, str_c, entries, after, store, slices);
                    });
                }

                /**
                 * @brief Computes GEMM by tiling A and B through local memory, for devices whose
                 *        local memory is a scratchpad.
                 * @tparam Shape A GemmTileShape of T.
                 * @pre The local allocation fits the device; gemm checks this before it calls.
                 * @param c Must not overlap A or B; read only when beta is not exactly zero.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename Shape = GemmTile<T, GemmTileRole::Balanced>,
                         typename AccessA, typename AccessB, typename Epilogue>
                [[nodiscard]] sycl::event gemm_local_tiled(
                    sycl::queue& queue,
                    int64_t m, int64_t n, int64_t k,
                    T alpha, const T* a, AccessA a_access, int64_t str_a,
                    const T* b, AccessB b_access, int64_t str_b,
                    T beta, T* c, OperandAccess c_access, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps,
                    Epilogue epilogue, DepthSlices slices = DepthSlices{})
                {
                    return gemm_local_tiled_stored<T, Shape>(
                        queue, m, n, k, a, a_access, str_a, b, b_access, str_b, c, str_c,
                        batch_size, deps, GemmStore<T, Epilogue>(alpha, beta, c_access, epilogue),
                        slices);
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
