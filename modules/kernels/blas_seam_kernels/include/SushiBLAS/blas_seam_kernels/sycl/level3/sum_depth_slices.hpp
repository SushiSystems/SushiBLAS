/**************************************************************************/
/* sum_depth_slices.hpp                                                   */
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

/**
 * @file sum_depth_slices.hpp
 * @brief Declares the kernel that sums slices of K apart into wide partials.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/launch/kernel_variant.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_depth_slice_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_operand_traits.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tensor_float_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_joint_matrix.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_local_tiled.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /** @brief Stores wide Accumulator<T> slice partials in row-major order without narrowing. */
                template<typename W>
                struct DepthSlicePartialStore
                {
                    int64_t n = 0; /**< Row stride of one row-major m x n partial matrix. */

                    /** @brief Every block of a depth-slice partial matrix is written. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE bool wants(
                        int64_t, int64_t, int64_t, int64_t) const noexcept
                    {
                        return true;
                    }

                    /** @brief Writes the wide sum directly to `partials[row * n + col]`. */
                    SUSHIBLAS_ALWAYS_INLINE void operator()(W* partials, int64_t row, int64_t col,
                                                            W sum) const noexcept
                    {
                        partials[row * n + col] = sum;
                    }
                };

                /**
                 * @brief Calls visitor with the tag of the tile that sums the slices of plan.
                 * @return What visitor returns, which must be one type for every role.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename Visitor>
                decltype(auto) visit_slice_tile(const GemmDepthSlicePlan& plan, Visitor&& visitor)
                {
                    return visit_product_tile<T>(plan.role, plan.precision,
                                                 std::forward<Visitor>(visitor));
                }

                /**
                 * @brief Sums every depth slice of plan into wide Accumulator<T> partials with the
                 *        tiled kernel of the plan's role.
                 * @pre partials holds plan.slices row-major m x n matrices of Accumulator<T> per batch entry.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename AccessA, typename AccessB>
                [[nodiscard]] sycl::event sum_depth_slices(
                    sycl::queue& queue, const GemmDepthSlicePlan& plan,
                    int64_t m, int64_t n, int64_t k,
                    const T* a, AccessA a_access, int64_t str_a,
                    const T* b, AccessB b_access, int64_t str_b,
                    Accumulator<T>* partials, int64_t batch_size,
                    const std::vector<sycl::event>& deps)
                {
                    using W = Accumulator<T>;
                    Device::note_kernel_variant(Device::KernelVariant::GemmDepthSliced);
                    const int64_t matrix = m * n;
                    if constexpr (std::is_same<T, sycl::half>::value &&
                                  GemmOperandTraits<AccessA>::K_MATRIX_FRAGMENTS &&
                                  GemmOperandTraits<AccessB>::K_MATRIX_FRAGMENTS)
                    {
                        const Device::Profile& profile = Device::profile_for(queue);
                        const DepthSlices slices{plan.slices, plan.depth, matrix};
                        if (plan.depth % GemmJointMatrixTile::K_FRAGMENT == 0 &&
                            joint_matrix_fits(profile, m, n, k, a, a_access, str_a, b, b_access,
                                              str_b, batch_size, slices))
                        {
                            Device::note_kernel_variant(Device::KernelVariant::GemmJointMatrix);
                            return gemm_joint_matrix_stored<float>(
                                queue, m, n, k,
                                a, a_access, str_a,
                                b, b_access, str_b,
                                partials, plan.slices * matrix,
                                batch_size, deps, DepthSlicePartialStore<float>{n}, slices);
                        }
                    }
                    return visit_slice_tile<T>(plan, [&](auto tile)
                    {
                        return gemm_local_tiled_stored<T, typename decltype(tile)::Shape>(
                            queue, m, n, k,
                            a, a_access, str_a,
                            b, b_access, str_b,
                            partials, plan.slices * matrix,
                            batch_size, deps, DepthSlicePartialStore<W>{n},
                            DepthSlices{plan.slices, plan.depth, matrix});
                    });
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
