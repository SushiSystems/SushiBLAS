/**************************************************************************/
/* gbmv.hpp                                                               */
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
 * @file gbmv.hpp
 * @brief Defines the SYCL kernel of GBMV.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/blas_seam_kernels/band_access.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

#include <SushiBLAS/blas_kernels/band_brick.hpp>
#include <SushiBLAS/blas_kernels/blend_store.hpp>
#include <SushiBLAS/blas_kernels/matrix_vector_index.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/padded_group_rows.hpp>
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
             * @brief Computes GBMV, y = alpha * op(A) * x + beta * y, for a band matrix A of m
             *        rows and n columns, per work-item or per work-group by output element.
             * @param lda Elements stored per column of A (column-major) or per row (row-major).
             * @see modules/kernels/README.md
             */
            template<typename T>
            [[nodiscard]] sycl::event gbmv(sycl::queue& queue, Core::Layout layout,
                                           Core::Transpose trans, int64_t m, int64_t n, int64_t kl,
                                           int64_t ku, T alpha, const T* a, int64_t lda,
                                           const T* x, int64_t incx, T beta, T* y, int64_t incy,
                                           const std::vector<sycl::event>& deps)
            {
                using W = Accumulator<T>;
                const BandBrick brick{band_access(layout, trans, kl, ku, lda)};
                const BlendStore<T> store(alpha, beta, OperandAccess{incy, 1, false});
                const bool transposed = Core::is_transposed(trans);
                const Indexing::VectorExtents extents = Indexing::vector_extents(transposed, m, n);
                const int64_t out_len = extents.out_len;
                const int64_t in_len = extents.in_len;
                const int64_t longest_row =
                    Indexing::band_row_length(in_len, brick.access.lower, brick.access.upper);

                // As in GEMV, the work-group shape serves only rows the storage keeps contiguous.
                const std::size_t width = (brick.contiguous_rows() && out_len > 0)
                    ? Detail::row_reduction_width(Device::profile_for(queue), longest_row)
                    : std::size_t{0};

                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    if (width != 0)
                        Detail::row_product<W>(h, Detail::PaddedGroupRows{width, longest_row},
                                               out_len, in_len, brick, a, x, incx, store, y);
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
