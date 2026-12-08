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
 * @brief Defines the SYCL kernel of SPMV and HPMV.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/blas_seam_kernels/packed_access.hpp>

#include <SushiBLAS/blas_kernels/blas_kernels_log_category.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/symmetric_product.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Computes rows [rows.first, rows.first + rows.count) of SPMV,
             *        y = alpha * A * x + beta * y, for a symmetric A of which the uplo triangle
             *        is packed in ap; every other element of y is left as it was.
             * @tparam Conj Unconjugated for SPMV, Conjugated for HPMV.
             * @see kernels/README.md
             */
            template<typename T, typename Conj = Unconjugated>
            [[nodiscard]] sycl::event spmv_rows(sycl::queue& queue, Core::Layout layout,
                                                Core::Uplo uplo, int64_t n, T alpha, const T* ap,
                                                const T* x, int64_t incx, T beta, T* y,
                                                int64_t incy, RowRange rows,
                                                const std::vector<sycl::event>& deps)
            {
                const PackedAccess access =
                    packed_access(layout, uplo, Core::Transpose::NoTrans, n);
                return Detail::symmetric_product_rows<T, Conj>(queue, access, n, n, alpha, ap, x,
                                                               incx, beta, y, incy, rows, deps);
            }

            /**
             * @brief Computes SPMV, y = alpha * A * x + beta * y, for a symmetric matrix A of
             *        which the uplo triangle is packed in ap: spmv_rows over every row.
             * @tparam Conj Unconjugated for SPMV, Conjugated for HPMV.
             * @see kernels/README.md
             */
            template<typename T, typename Conj = Unconjugated>
            [[nodiscard]] sycl::event spmv(sycl::queue& queue, Core::Layout layout,
                                           Core::Uplo uplo, int64_t n, T alpha, const T* ap,
                                           const T* x, int64_t incx, T beta, T* y, int64_t incy,
                                           const std::vector<sycl::event>& deps)
            {
                return spmv_rows<T, Conj>(queue, layout, uplo, n, alpha, ap, x, incx, beta, y,
                                          incy, RowRange{0, n}, deps);
            }

            /**
             * @brief Computes SPMV, y = alpha * A * x + beta * y, for a symmetric matrix A packed
             *        in ap, reading each stored tile once.
             * @tparam Conj Unconjugated for SPMV, Conjugated for HPMV.
             * @param workspace Scratch of mirrored_product_workspace<T>(n, n) elements that no
             *        other task touches; null when that size is 0.
             * @see kernels/README.md
             */
            template<typename T, typename Conj = Unconjugated>
            [[nodiscard]] Device::SubmittedEvents spmv(sycl::queue& queue, Core::Layout layout,
                                                       Core::Uplo uplo, int64_t n, T alpha,
                                                       const T* ap, const T* x, int64_t incx,
                                                       T beta, T* y, int64_t incy,
                                                       Accumulator<T>* workspace,
                                                       const std::vector<sycl::event>& deps)
            {
                const PackedAccess access =
                    packed_access(layout, uplo, Core::Transpose::NoTrans, n);
                return Detail::symmetric_tile_product<T, Conj>(queue, access, n, n, alpha, ap, x,
                                                               incx, beta, y, incy, workspace,
                                                               deps);
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
