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
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/kernel_variant.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_depth_slice_plan.hpp>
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
                /**
                 * @brief Hands each element the store wants the partial sums of its slices,
                 *        added in slice order.
                 * @param partials Row-major slices; slice s of entry i starts at
                 *        partials + (i * slices + s) * m * n.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename Store>
                [[nodiscard]] sycl::event fold_depth_slices_stored(
                    sycl::queue& queue, int64_t slices, int64_t m, int64_t n, const T* partials,
                    T* c, int64_t str_c, int64_t batch_size, const std::vector<sycl::event>& deps,
                    Store store)
                {
                    const int64_t matrix = m * n;

                    return queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        Launch::flat_indexed(
                            h, static_cast<std::size_t>(batch_size * matrix),
                            [=](std::size_t index)
                        {
                            const int64_t flat = static_cast<int64_t>(index);
                            const int64_t batch_id = flat / matrix;
                            const int64_t element = flat % matrix;
                            const int64_t row = element / n;
                            const int64_t col = element % n;
                            if (!store.wants(row, 1, col, 1))
                                return;

                            const T* first = partials + batch_id * slices * matrix + element;

                            // Slices are added in the same order on every run and every device.
                            Accumulator<T> sum = Accumulator<T>(first[0]);
                            for (int64_t s = 1; s < slices; ++s)
                                sum = sum + Accumulator<T>(first[s * matrix]);

                            store(c + batch_id * str_c, row, col, sum);
                        });
                    });
                }

                /**
                 * @brief Writes each element of C from the partial sums of its slices through a
                 *        GemmStore.
                 * @param partials Row-major slices; slice s of entry i starts at
                 *        partials + (i * slices + s) * m * n.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename Epilogue>
                [[nodiscard]] sycl::event fold_depth_slices(
                    sycl::queue& queue, int64_t slices, int64_t m, int64_t n, const T* partials,
                    T alpha, T beta, T* c, OperandAccess c_access, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps, Epilogue epilogue)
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
                 * @brief Sums every depth slice of plan into partials with the tiled kernel of the
                 *        plan's role.
                 * @pre partials holds plan.slices row-major m x n matrices per batch entry.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename AccessA, typename AccessB>
                [[nodiscard]] sycl::event sum_depth_slices(
                    sycl::queue& queue, const GemmDepthSlicePlan& plan,
                    int64_t m, int64_t n, int64_t k,
                    const T* a, AccessA a_access, int64_t str_a,
                    const T* b, AccessB b_access, int64_t str_b,
                    T* partials, int64_t batch_size, const std::vector<sycl::event>& deps)
                {
                    Device::note_kernel_variant(Device::KernelVariant::GemmDepthSliced);
                    const int64_t matrix = m * n;
                    return visit_slice_tile<T>(plan, [&](auto tile)
                    {
                        return gemm_local_tiled<T, typename decltype(tile)::Shape>(
                            queue, m, n, k,
                            T(1), a, a_access, str_a,
                            b, b_access, str_b,
                            T(0), partials, OperandAccess{n, 1, false}, plan.slices * matrix,
                            batch_size, deps, GemmIdentityEpilogue{},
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
                    T* partials = static_cast<T*>(scratch);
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
