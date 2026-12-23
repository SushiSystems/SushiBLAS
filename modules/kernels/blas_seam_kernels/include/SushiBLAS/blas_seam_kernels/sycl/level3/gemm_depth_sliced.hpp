/**************************************************************************/
/* gemm_depth_sliced.hpp                                                  */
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
 * @file gemm_depth_sliced.hpp
 * @brief Declares the depth-sliced GEMM, which sums slices of K apart and folds them in order.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/fast_divisor.hpp>
#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/launch/kernel_variant.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_depth_slice_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_operand_traits.hpp>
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
                 * @brief Hands each element the store wants the partial sums of its slices,
                 *        added in ascending slice order in Accumulator<T>.
                 * @param partials Row-major Accumulator<T> slices; slice s of entry i starts at
                 *        partials + (i * slices + s) * m * n.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename Store>
                [[nodiscard]] sycl::event fold_depth_slices_stored(
                    sycl::queue& queue, int64_t slices, int64_t m, int64_t n,
                    const Accumulator<T>* partials, T* c, int64_t str_c, int64_t batch_size,
                    const std::vector<sycl::event>& deps, Store store)
                {
                    using W = Accumulator<T>;
                    const int64_t matrix = m * n;
                    if (batch_size <= 0 || matrix <= 0)
                        return sycl::event();

                    const int64_t total_elems = batch_size * matrix;
                    const bool use_32 =
                        total_elems <= static_cast<int64_t>(std::numeric_limits<std::uint32_t>::max());
                    const Launch::FastDivisor32 matrix_div32(
                        use_32 ? static_cast<std::uint32_t>(matrix) : 1u);
                    const Launch::FastDivisor32 col_div32(
                        use_32 ? static_cast<std::uint32_t>(n) : 1u);
                    const Launch::FastDivisor64 matrix_div64(static_cast<std::uint64_t>(matrix));
                    const Launch::FastDivisor64 col_div64(static_cast<std::uint64_t>(n));

                    return queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        Launch::flat_indexed(
                            h, static_cast<std::size_t>(total_elems),
                            [=](std::size_t index)
                        {
                            int64_t batch_id = 0;
                            int64_t element = 0;
                            int64_t row = 0;
                            int64_t col = 0;
                            if (use_32)
                            {
                                const Launch::DivMod32 bm =
                                    matrix_div32.divmod(static_cast<std::uint32_t>(index));
                                batch_id = static_cast<int64_t>(bm.quotient);
                                element = static_cast<int64_t>(bm.remainder);
                                const Launch::DivMod32 rc = col_div32.divmod(bm.remainder);
                                row = static_cast<int64_t>(rc.quotient);
                                col = static_cast<int64_t>(rc.remainder);
                            }
                            else
                            {
                                const Launch::DivMod64 bm =
                                    matrix_div64.divmod(static_cast<std::uint64_t>(index));
                                batch_id = static_cast<int64_t>(bm.quotient);
                                element = static_cast<int64_t>(bm.remainder);
                                const Launch::DivMod64 rc = col_div64.divmod(bm.remainder);
                                row = static_cast<int64_t>(rc.quotient);
                                col = static_cast<int64_t>(rc.remainder);
                            }
                            if (!store.wants(row, 1, col, 1))
                                return;

                            const W* first = partials + batch_id * slices * matrix + element;

                            // Slices are added in ascending slice order on every run and every device.
                            W sum = first[0];
                            for (int64_t s = 1; s < slices; ++s)
                                sum = sum + first[s * matrix];

                            store(c + batch_id * str_c, row, col, sum);
                        });
                    });
                }

                /**
                 * @brief Writes each element of C from the partial sums of its slices through a
                 *        GemmStore.
                 * @param partials Row-major Accumulator<T> slices; slice s of entry i starts at
                 *        partials + (i * slices + s) * m * n.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename Epilogue>
                [[nodiscard]] sycl::event fold_depth_slices(
                    sycl::queue& queue, int64_t slices, int64_t m, int64_t n,
                    const Accumulator<T>* partials, T alpha, T beta, T* c, OperandAccess c_access,
                    int64_t str_c, int64_t batch_size, const std::vector<sycl::event>& deps,
                    Epilogue epilogue)
                {
                    return fold_depth_slices_stored<T>(
                        queue, slices, m, n, partials, c, str_c, batch_size, deps,
                        GemmStore<T, Epilogue>(alpha, beta, c_access, epilogue));
                }

                /**
                 * @brief Calls visitor with the GemmTileTag of the shape that sums the slices of plan.
                 * @return What visitor returns, which must be one type for every role.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename Visitor>
                decltype(auto) visit_slice_tile(const GemmDepthSlicePlan& plan, Visitor&& visitor)
                {
                    return visit_gemm_tile<T>(plan.role, std::forward<Visitor>(visitor));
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

                /**
                 * @brief Computes op(A) * op(B) as slices of K summed into scratch by the tiled
                 *        kernel of the plan's role, then folded into a store.
                 * @pre depth_slices_are_ready<T>(plan, scratch, the bytes behind scratch) holds.
                 * @param c Must not overlap a, b or scratch.
                 * @return The slice kernel's event and then the fold kernel's.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename AccessA, typename AccessB, typename Store>
                [[nodiscard]] Device::SubmittedEvents gemm_depth_sliced_stored(
                    sycl::queue& queue, const GemmDepthSlicePlan& plan,
                    int64_t m, int64_t n, int64_t k,
                    const T* a, AccessA a_access, int64_t str_a,
                    const T* b, AccessB b_access, int64_t str_b,
                    T* c, int64_t str_c, int64_t batch_size, void* scratch,
                    const std::vector<sycl::event>& deps, Store store)
                {
                    using W = Accumulator<T>;
                    W* partials = static_cast<W*>(scratch);
                    const sycl::event summed = sum_depth_slices<T>(
                        queue, plan, m, n, k, a, a_access, str_a, b, b_access, str_b, partials,
                        batch_size, deps);

                    Device::SubmittedEvents submitted(summed);
                    submitted.append(fold_depth_slices_stored<T>(queue, plan.slices, m, n,
                                                                 partials, c, str_c, batch_size,
                                                                 {summed}, store));
                    return submitted;
                }

                /**
                 * @brief Computes GEMM on gemm_depth_sliced_stored through a GemmStore.
                 * @pre depth_slices_are_ready<T>(plan, scratch, the bytes behind scratch) holds.
                 * @param c Must not overlap a, b or scratch.
                 * @return The slice kernel's event and then the fold kernel's.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename AccessA, typename AccessB, typename Epilogue>
                [[nodiscard]] Device::SubmittedEvents gemm_depth_sliced(
                    sycl::queue& queue, const GemmDepthSlicePlan& plan,
                    int64_t m, int64_t n, int64_t k,
                    T alpha, const T* a, AccessA a_access, int64_t str_a,
                    const T* b, AccessB b_access, int64_t str_b,
                    T beta, T* c, OperandAccess c_access, int64_t str_c,
                    int64_t batch_size, void* scratch,
                    const std::vector<sycl::event>& deps, Epilogue epilogue)
                {
                    return gemm_depth_sliced_stored<T>(
                        queue, plan, m, n, k, a, a_access, str_a, b, b_access, str_b, c, str_c,
                        batch_size, scratch, deps,
                        GemmStore<T, Epilogue>(alpha, beta, c_access, epilogue));
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
