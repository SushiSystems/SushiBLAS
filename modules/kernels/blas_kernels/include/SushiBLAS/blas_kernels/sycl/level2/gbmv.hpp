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
 * @brief Defines the SYCL kernel of GBMV, over every row of op(A) or over a range of them.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/blas_seam_kernels/band_access.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

#include <SushiBLAS/blas_kernels/band_brick.hpp>
#include <SushiBLAS/blas_kernels/blend_store.hpp>
#include <SushiBLAS/blas_kernels/matrix_vector_index.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/row_product.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/row_shape.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Computes rows [rows.first, rows.first + rows.count) of GBMV,
             *        y = alpha * op(A) * x + beta * y, for a band A of m rows and n columns.
             * @param lda Elements stored per column of A (column-major) or per row (row-major).
             * @pre 0 <= rows.first and rows.first + rows.count <= the rows of op(A).
             * @see modules/kernels/README.md
             */
            template<typename T>
            [[nodiscard]] sycl::event gbmv_rows(sycl::queue& queue, Core::Layout layout,
                                                Core::Transpose trans, int64_t m, int64_t n,
                                                int64_t kl, int64_t ku, T alpha, const T* a,
                                                int64_t lda, const T* x, int64_t incx, T beta,
                                                T* y, int64_t incy, RowRange rows,
                                                const std::vector<sycl::event>& deps)
            {
                using W = Accumulator<T>;
                const BandBrick brick{band_access(layout, trans, kl, ku, lda)};
                const BlendStore<T> store(alpha, beta, OperandAccess{incy, 1, false});
                const Indexing::VectorExtents extents =
                    Indexing::vector_extents(Core::is_transposed(trans), m, n);
                const int64_t in_len = extents.in_len;
                const int64_t longest_row =
                    Indexing::band_row_length(in_len, brick.access.lower, brick.access.upper);

                const Detail::RowShape choice =
                    Detail::choose_row_shape(Device::profile_for(queue),
                                             Detail::row_storage_of(brick), rows.count, in_len,
                                             longest_row, sizeof(T));

                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    Detail::visit_row_shape(choice, [&](const auto& shape)
                    {
                        Detail::row_product<W>(h, shape, rows, in_len, brick, a, x, incx, store,
                                               y);
                    });
                });
            }

            /**
             * @brief Computes GBMV, y = alpha * op(A) * x + beta * y: gbmv_rows over every row of
             *        op(A).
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
                const int64_t out_len =
                    Indexing::vector_extents(Core::is_transposed(trans), m, n).out_len;
                return gbmv_rows(queue, layout, trans, m, n, kl, ku, alpha, a, lda, x, incx, beta,
                                 y, incy, RowRange{0, out_len}, deps);
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
