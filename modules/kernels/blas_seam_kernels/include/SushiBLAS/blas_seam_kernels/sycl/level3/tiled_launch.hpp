/**************************************************************************/
/* tiled_launch.hpp                                                       */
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
 * @file tiled_launch.hpp
 * @brief Declares how the tiled kernels are sized and submitted.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/sub_group_pinned.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /** @brief Asks submit_tiled for the sub-group width the device picks. */
                inline constexpr int K_DEVICE_LANES = 0;

                /** @brief Holds the lanes of a tile pinned for an Intel GPU. */
                inline constexpr int K_INTEL_TILE_LANES = 16;

                /** @brief Holds whether the pinned tile passed its device tests on an Intel GPU. */
                inline constexpr bool K_SIMD16_TILE_VERIFIED = false;

                /** @brief Returns whether the device runs the tiled kernels pinned to 16 lanes. */
                [[nodiscard]] inline bool pins_tile_lanes(const Device::Profile& profile) noexcept
                {
                    return K_SIMD16_TILE_VERIFIED && profile.vendor == Device::Vendor::Intel &&
                           !profile.is_cpu &&
                           profile.tiled_sub_group_size ==
                               static_cast<std::size_t>(K_INTEL_TILE_LANES);
                }

                /** @brief Returns whether the device hosts both stages of a TiledKernel. */
                template<typename Shape>
                [[nodiscard]] bool hosts_double_tile(const Device::Profile& profile) noexcept
                {
                    return Device::hosts_local_tile(
                        profile, {2 * Shape::local_mem_bytes(),
                                  static_cast<std::size_t>(Shape::K_WG_ITEMS)});
                }

                /** @brief Returns the range of a launch that gives each block of C one group. */
                template<typename Shape>
                [[nodiscard]] sycl::nd_range<3> tiled_launch_range(int64_t m, int64_t n,
                                                                   int64_t batch_size,
                                                                   const DepthSlices& slices)
                {
                    const int64_t m_groups = Indexing::group_count(m, Shape::K_BLOCK_M);
                    const int64_t n_groups = Indexing::group_count(n, Shape::K_BLOCK_N);
                    return sycl::nd_range<3>(
                        sycl::range<3>(static_cast<std::size_t>(batch_size * slices.count),
                                       static_cast<std::size_t>(m_groups * Shape::K_WG_ROWS),
                                       static_cast<std::size_t>(n_groups * Shape::K_WG_COLS)),
                        sycl::range<3>(1, static_cast<std::size_t>(Shape::K_WG_ROWS),
                                       static_cast<std::size_t>(Shape::K_WG_COLS)));
                }

                /**
                 * @brief Submits a tiled kernel with its two local tiles.
                 * @tparam Element What a tile holds.
                 * @tparam Lanes The sub-group width to pin, or K_DEVICE_LANES.
                 * @param make Returns the kernel from the accessors of the A and the B tile.
                 */
                template<typename Element, int Lanes, typename MakeKernel>
                [[nodiscard]] sycl::event submit_tiled(sycl::queue& queue,
                                                       const sycl::nd_range<3>& range,
                                                       const std::vector<sycl::event>& deps,
                                                       int fragments_a, int fragments_b,
                                                       const MakeKernel& make)
                {
                    return queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        const sycl::local_accessor<Element, 1> tile_a(
                            sycl::range<1>(static_cast<std::size_t>(fragments_a)), h);
                        const sycl::local_accessor<Element, 1> tile_b(
                            sycl::range<1>(static_cast<std::size_t>(fragments_b)), h);
                        if constexpr (Lanes == K_DEVICE_LANES)
                            h.parallel_for(range, make(tile_a, tile_b));
                        else
                            h.parallel_for(range,
                                           SubGroupPinned<Lanes, decltype(make(tile_a, tile_b))>{
                                               make(tile_a, tile_b)});
                    });
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
