/**************************************************************************/
/* gemv.hpp                                                               */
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
 * @file gemv.hpp
 * @brief Defines the SYCL kernel of GEMV.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

#include <SushiBLAS/blas_kernels/blend_store.hpp>
#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/matrix_vector_index.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/group_rows.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/per_item_rows.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/row_product.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/row_reduction.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Computes GEMV, y = alpha*op(A)*x + beta*y, one output element per work-item
             *        or per work-group.
             * @see modules/kernels/README.md
             */
            template<typename T>
            [[nodiscard]] sycl::event gemv(sycl::queue& queue, Core::Layout layout,
                                           Core::Transpose trans, int64_t m, int64_t n, T alpha,
                                           const T* a, int64_t lda, const T* x, int64_t incx,
                                           T beta, T* y, int64_t incy,
                                           const std::vector<sycl::event>& deps)
            {
                using W = Accumulator<T>;
                const DenseBrick brick{operand_access(layout, trans, lda)};
                const BlendStore<T> store(alpha, beta, OperandAccess{incy, 1, false});
                const bool transposed = Core::is_transposed(trans);
                const Indexing::VectorExtents extents = Indexing::vector_extents(transposed, m, n);
                const int64_t out_len = extents.out_len;
                const int64_t in_len = extents.in_len;

                const Device::Profile& profile = Device::profile_for(queue);
                const bool row_contiguous =
                    Indexing::rows_are_contiguous(layout == Core::Layout::RowMajor, transposed);

                // Fewer rows than one work-group per compute unit leave units idle; see modules/kernels/README.md.
                const bool few_rows = !profile.is_cpu &&
                    Indexing::rows_underfill_device(out_len, profile.compute_units,
                                                    Device::work_group_size(profile));
                const std::size_t width = ((row_contiguous || few_rows) && out_len > 0)
                    ? Detail::row_reduction_width(profile, in_len)
                    : std::size_t{0};

                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    if (width != 0)
                        Detail::row_product<W>(h, Detail::GroupRows{width}, out_len, in_len,
                                               brick, a, x, incx, store, y);
                    else
                        Detail::row_product<W>(
                            h, Detail::PerItemRows{Launch::plan_scalar(
                                   queue, static_cast<std::size_t>(out_len))}, out_len,
                            in_len, brick, a, x, incx, store, y);
                });
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
