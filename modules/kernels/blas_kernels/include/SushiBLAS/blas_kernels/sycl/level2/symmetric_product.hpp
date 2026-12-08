/**************************************************************************/
/* symmetric_product.hpp                                                  */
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
 * @file symmetric_product.hpp
 * @brief Defines the SYCL symmetric matrix-vector product SBMV and SPMV share.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

#include <SushiBLAS/blas_kernels/access_brick.hpp>
#include <SushiBLAS/blas_kernels/band_brick.hpp>
#include <SushiBLAS/blas_kernels/blend_store.hpp>
#include <SushiBLAS/blas_kernels/mirrored.hpp>
#include <SushiBLAS/blas_kernels/packed_brick.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/mirrored_tiles.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Computes rows [rows.first, rows.first + rows.count) of y = alpha*A*x +
                 *        beta*y from one stored triangle of A; other rows of y stay as they were.
                 * @tparam Access BandAccess or PackedAccess of the stored triangle.
                 * @param longest_row The most elements one row of A holds, both triangles counted.
                 * @see modules/kernels/README.md
                 */
                template<typename T, typename Conj, typename Access>
                [[nodiscard]] sycl::event symmetric_product_rows(
                    sycl::queue& queue, const Access& access, int64_t n, int64_t longest_row,
                    T alpha, const T* a, const T* x, int64_t incx, T beta, T* y, int64_t incy,
                    RowRange rows, const std::vector<sycl::event>& deps)
                {
                    const auto brick = mirrored<Conj>(AccessBrick<Access>{access});
                    const BlendStore<T> store(alpha, beta, OperandAccess{incy, 1, false});
                    return mirrored_row_product<T>(queue, brick, n, longest_row, a, x, incx,
                                                   store, y, rows, deps);
                }

                /**
                 * @brief Computes y = alpha * A * x + beta * y for a symmetric or Hermitian A of
                 *        which one triangle is stored: symmetric_product_rows over every row.
                 * @tparam Conj Unconjugated for a symmetric A, Conjugated for a Hermitian one.
                 * @tparam Access BandAccess or PackedAccess of the stored triangle.
                 * @see modules/kernels/README.md
                 */
                template<typename T, typename Conj, typename Access>
                [[nodiscard]] sycl::event symmetric_product(sycl::queue& queue,
                                                            const Access& access, int64_t n,
                                                            int64_t longest_row,
                                                            T alpha, const T* a, const T* x,
                                                            int64_t incx, T beta, T* y,
                                                            int64_t incy,
                                                            const std::vector<sycl::event>& deps)
                {
                    return symmetric_product_rows<T, Conj>(queue, access, n, longest_row, alpha, a,
                                                           x, incx, beta, y, incy, RowRange{0, n},
                                                           deps);
                }

                /**
                 * @brief Computes y = alpha * A * x + beta * y for a symmetric or Hermitian A of
                 *        which one triangle is stored, reading each stored tile once.
                 * @tparam Access BandAccess or PackedAccess of the stored triangle.
                 * @param longest_row The most elements one row of A holds, both triangles counted.
                 * @param workspace Scratch of mirrored_product_workspace<T>(n, longest_row)
                 *        elements no other task touches; null when that size is 0.
                 */
                template<typename T, typename Conj, typename Access>
                [[nodiscard]] Device::SubmittedEvents symmetric_tile_product(
                    sycl::queue& queue, const Access& access, int64_t n, int64_t longest_row,
                    T alpha, const T* a, const T* x, int64_t incx, T beta, T* y, int64_t incy,
                    Accumulator<T>* workspace, const std::vector<sycl::event>& deps)
                {
                    const auto brick = mirrored<Conj>(AccessBrick<Access>{access});
                    const BlendStore<T> store(alpha, beta, OperandAccess{incy, 1, false});
                    return mirrored_product<T>(queue, brick, n, longest_row, a, x, incx, store, y,
                                               workspace, deps);
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
