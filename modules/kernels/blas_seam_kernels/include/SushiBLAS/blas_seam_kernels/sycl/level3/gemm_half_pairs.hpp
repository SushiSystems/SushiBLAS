/**************************************************************************/
/* gemm_half_pairs.hpp                                                    */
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
 * @file gemm_half_pairs.hpp
 * @brief Declares the HALF products the tile kernel sums two K-steps an instruction.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/NVIDIA_AMD_KERNELS.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_pipeline.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tile_order.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/tiled_kernel.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/tiled_launch.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/amd_dot2_inner_product.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/tiled_operand_stage.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /** @brief Holds whether the pair kernel passed its device tests on an AMD GPU. */
                inline constexpr bool K_DOT2_VERIFIED = true;

                /** @brief Holds the units the pair kernel unrolls: four K-steps. */
                inline constexpr int K_HALF_PAIR_UNROLL = 2;

                /** @brief Returns whether the pair kernel compiles for a shape of T. */
                template<typename T, typename Shape, typename AccessA, typename AccessB>
                [[nodiscard]] constexpr bool runs_half_pairs() noexcept
                {
                    return std::is_same<T, sycl::half>::value &&
                           std::is_same<AccessA, OperandAccess>::value &&
                           std::is_same<AccessB, OperandAccess>::value &&
                           std::is_same<typename Shape::Pipeline, GemmPrefetchedPipeline>::value &&
                           Shape::K_WG_ROWS == 16 && Shape::K_WG_COLS == 16;
                }

                /**
                 * @brief Returns whether HalfPairFetch may read an operand addressed as (e, k): one
                 *        axis steps by one, and lines, batch entries and the base are aligned to a
                 *        load, 8 halves along the depth or 4 along the edge.
                 */
                [[nodiscard]] inline bool stages_half_pairs(const sycl::half* p,
                                                            const OperandAccess& access,
                                                            int64_t stride) noexcept
                {
                    const bool by_depth = tile_order_of(access) == TileOrder::DepthContiguous;
                    if (!by_depth && access.row != 1)
                        return false;
                    const int64_t lanes = by_depth ? 8 : 4;
                    const int64_t lead = by_depth ? access.row : access.col;
                    return Indexing::strides_are_aligned(lead, lanes, stride, lanes) &&
                           reinterpret_cast<std::uintptr_t>(p) %
                                   (sizeof(sycl::half) * static_cast<std::size_t>(lanes)) ==
                               0;
                }

                /** @brief Returns whether the device and the operands suit the pair kernel. */
                template<typename Shape>
                [[nodiscard]] bool half_pairs_fit(const Device::Profile& profile,
                                                  const sycl::half* a,
                                                  const OperandAccess& a_access, int64_t str_a,
                                                  const sycl::half* b,
                                                  const OperandAccess& b_access, int64_t str_b,
                                                  const DepthSlices& slices) noexcept
                {
                    return profile.supports_packed_fp16_dot2 && hosts_double_tile<Shape>(profile) &&
                           (slices.count == 1 || slices.depth % Shape::K_TILE_K == 0) &&
                           stages_half_pairs(a, a_access, str_a) &&
                           stages_half_pairs(b, b_access.transposed(), str_b);
                }

                /** @brief Submits the pair kernel for the compile-time orders of both operands. */
                template<typename Shape, TileOrder OrderA, TileOrder OrderB, typename Out,
                         typename Store>
                [[nodiscard]] sycl::event launch_half_pairs(
                    sycl::queue& queue, int64_t m, int64_t n, int64_t k, const sycl::half* a,
                    const OperandAccess& a_access, int64_t str_a, const sycl::half* b,
                    const OperandAccess& b_edge, int64_t str_b, Out* c, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps, const Store& store,
                    const DepthSlices& slices)
                {
                    using Kernel = TiledKernel<Shape, HalfPairStaging<OrderA>,
                                               HalfPairStaging<OrderB>, Dot2InnerProduct,
                                               K_HALF_PAIR_UNROLL, Out, Store>;
                    using Tile = sycl::local_accessor<typename Kernel::Vec4, 1>;
                    return submit_tiled<typename Kernel::Vec4, K_DEVICE_LANES>(
                        queue, tiled_launch_range<Shape>(m, n, batch_size, slices), deps,
                        2 * Kernel::K_SA_FRAGS, 2 * Kernel::K_SB_FRAGS,
                        [&](const Tile& tile_a, const Tile& tile_b)
                        {
                            return Kernel{m, n, k, {a, a_access, str_a, 1}, {b, b_edge, str_b, 1},
                                          c, str_c, store, slices, tile_a, tile_b};
                        });
                }

                /**
                 * @brief Computes a HALF product through the pair kernel of Shape.
                 * @pre runs_half_pairs and half_pairs_fit hold.
                 */
                template<typename Shape, typename Out, typename Store>
                [[nodiscard]] sycl::event gemm_half_pairs_stored(
                    sycl::queue& queue, int64_t m, int64_t n, int64_t k, const sycl::half* a,
                    const OperandAccess& a_access, int64_t str_a, const sycl::half* b,
                    const OperandAccess& b_access, int64_t str_b, Out* c, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps, const Store& store,
                    const DepthSlices& slices = DepthSlices{})
                {
                    const OperandAccess b_edge = b_access.transposed();
                    return visit_tile_orders(
                        tile_order_of(a_access), tile_order_of(b_edge), [&](auto orders)
                        {
                            using Orders = decltype(orders);
                            return launch_half_pairs<Shape, Orders::K_A, Orders::K_B>(
                                queue, m, n, k, a, a_access, str_a, b, b_edge, str_b, c, str_c,
                                batch_size, deps, store, slices);
                        });
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
