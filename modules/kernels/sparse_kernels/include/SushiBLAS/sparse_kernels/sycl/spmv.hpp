/**************************************************************************/
/* spmv.hpp                                                               */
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
 * @file spmv.hpp
 * @brief Defines the SYCL kernel of the sparse matrix-vector product.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_kernels/blend_store.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/row_product.hpp>

#include <SushiBLAS/sparse_kernels/sparse_kernels_log_category.hpp>
#include <SushiBLAS/sparse_kernels/csr_row_fold.hpp>
#include <SushiBLAS/sparse_kernels/csr_pattern.hpp>
#include <SushiBLAS/sparse_kernels/row_block_index.hpp>
#include <SushiBLAS/sparse_kernels/sycl/row_blocks.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Scatters the entries of row i of A into partial sums of A^T x, as
                 *        scatter_block asks of a RowScatter.
                 * @see kernels/README.md
                 */
                template<typename T, typename Index>
                struct TransposedVectorScatter
                {
                    const T* x;                 /**< The vector x. */
                    int64_t incx;               /**< The stride of x. */
                    const T* values;            /**< The stored values of A. */
                    CsrPattern<Index> pattern;  /**< The structure of A. */
                    bool conjugated;            /**< Whether the values are conjugated. */

                    /** @brief Holds the entries of one row against its element of x. */
                    struct Row
                    {
                        Accumulator<T> xi;          /**< The element of x this row multiplies. */
                        const T* values;            /**< The stored values of A. */
                        CsrPattern<Index> pattern;  /**< The structure of A. */
                        bool conjugated;            /**< Whether the values are conjugated. */

                        /** @brief Adds entry k into the partial sum of its column. */
                        void operator()(Accumulator<T>* partial, int64_t k) const
                        {
                            using W = Accumulator<T>;

                            partial[pattern.column(k)] +=
                                multiply(W(conjugate_if(conjugated, values[k])), xi);
                        }
                    };

                    /** @brief Returns the entries of row i; the column is 0 for a vector. */
                    [[nodiscard]] Row begin_row(int64_t i, int64_t) const
                    {
                        return Row{Accumulator<T>(x[i * incx]), values, pattern, conjugated};
                    }
                };
            } // namespace Detail

            /**
             * @brief Computes rows [rows.first, rows.first + rows.count) of y = alpha * A * x + beta * y
             *        for a CSR matrix A and returns the event unwaited; no other entry of y is touched.
             * @param beta Exactly zero skips reading y.
             * @pre rows lies inside [0, pattern.rows).
             * @see modules/kernels/sparse_kernels/README.md
             */
            template<typename T, typename Index>
            [[nodiscard]] sycl::event csr_spmv_rows(sycl::queue& queue, CsrPattern<Index> pattern,
                                                const T* values, T alpha, const T* x, int64_t incx,
                                                T beta, T* y, int64_t incy, RowRange rows,
                                                const std::vector<sycl::event>& deps)
            {
                using W = Accumulator<T>;

                const BlendStore<T> store{alpha, beta, OperandAccess{incy, 0, false}};
                const Device::Profile& profile = Device::profile_for(queue);

                if constexpr (std::is_arithmetic_v<W>)
                {
                    const std::size_t sg = profile.sub_group_size;
                    const std::size_t wg = Device::work_group_size(profile);
                    const bool valid_sg = !profile.is_cpu && sg > 1 && (sg & (sg - 1)) == 0 &&
                                          wg >= sg && rows.count > 0 && pattern.rows > 0 &&
                                          pattern.nnz >
                                              static_cast<int64_t>(sg / 2) * pattern.rows;
                    if (valid_sg)
                    {
                        const std::size_t sg_per_wg = wg / sg;
                        const std::size_t wg_count =
                            (static_cast<std::size_t>(rows.count) + sg_per_wg - 1) / sg_per_wg;

                        return queue.submit([&](sycl::handler& h)
                        {
                            h.depends_on(deps);
                            h.parallel_for(
                                sycl::nd_range<1>(sycl::range<1>(wg_count * wg),
                                                  sycl::range<1>(wg)),
                                [=](sycl::nd_item<1> it)
                            {
                                const sycl::sub_group sub = it.get_sub_group();
                                const std::size_t lanes = sub.get_max_local_range()[0];
                                const std::size_t per_wg = wg / lanes;
                                const int64_t local_row = static_cast<int64_t>(
                                    it.get_group(0) * per_wg + sub.get_group_linear_id());
                                if (local_row >= rows.count)
                                    return;

                                const int64_t i = rows.first + local_row;
                                const std::size_t lane = sub.get_local_linear_id();
                                const int64_t begin = pattern.row_begin(i);
                                const int64_t end = pattern.row_end(i);

                                W sum(0);
                                for (int64_t k = begin + static_cast<int64_t>(lane); k < end;
                                     k += static_cast<int64_t>(lanes))
                                    sum += multiply(W(values[k]), W(x[pattern.column(k) * incx]));

                                for (std::size_t offset = lanes / 2; offset > 0; offset >>= 1)
                                {
                                    const W other = sycl::shift_group_left(sub, sum, offset);
                                    if (lane < offset)
                                        sum += other;
                                }

                                if (lane == 0)
                                    store(y, i, 0, sum);
                            });
                        });
                    }
                }

                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    Launch::indexed(h, queue, static_cast<std::size_t>(rows.count),
                                    [=](std::size_t index)
                    {
                        const int64_t i = rows.first + static_cast<int64_t>(index);

                        const W sum = csr_row_fold<T>(pattern, i, [=](int64_t k)
                        {
                            return multiply(W(values[k]), W(x[pattern.column(k) * incx]));
                        });
                        store(y, i, 0, sum);
                    });
                });
            }

            /**
             * @brief Computes y = alpha * op(A) * x + beta * y for a CSR matrix A.
             * @param beta Exactly zero skips reading y.
             * @param partials blocks * cols elements of device scratch for a transposed product.
             * @param blocks The value scatter_blocks returned for cols outputs.
             * @note A transposed result may differ in the last bits from a row-by-row sum.
             * @see kernels/README.md
             */
            template<typename T, typename Index>
            [[nodiscard]] Device::SubmittedEvents spmv(sycl::queue& queue, Core::Transpose trans,
                                           CsrPattern<Index> pattern, const T* values, T alpha,
                                           const T* x, int64_t incx, T beta, T* y, int64_t incy,
                                           Accumulator<T>* partials, std::size_t blocks,
                                           const std::vector<sycl::event>& deps)
            {
                using W = Accumulator<T>;

                if (!Core::is_transposed(trans))
                    return csr_spmv_rows<T, Index>(queue, pattern, values, alpha, x, incx, beta, y,
                                               incy, RowRange{0, pattern.rows}, deps);

                const BlendStore<T> store{alpha, beta, OperandAccess{incy, 0, false}};

                SB_ASSERT(K_SPARSE_KERNELS_LOG_CATEGORY, pattern.cols == 0 || (partials != nullptr && blocks > 0),
                          "A transposed spmv needs the partial sums its caller sized");

                const int64_t outputs = pattern.cols;
                const int64_t used_blocks = static_cast<int64_t>(std::max<std::size_t>(blocks, 1));

                // Block b alone writes partials[b * outputs, (b + 1) * outputs).
                const sycl::event scattered = Detail::launch_scatter<W>(
                    queue, deps, pattern, used_blocks, outputs, 1, partials,
                    Detail::TransposedVectorScatter<T, Index>{x, incx, values, pattern,
                                                              Core::is_conjugated(trans)});

                Device::SubmittedEvents submitted{std::vector<sycl::event>{scattered}};
                submitted.append(Detail::fold_blocks<T>(queue, scattered, outputs, 1, used_blocks,
                                                        partials, store, y));
                return submitted;
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
