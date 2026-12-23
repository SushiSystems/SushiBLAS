/**************************************************************************/
/* triangular_product.hpp                                                 */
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
 * @file triangular_product.hpp
 * @brief Defines the SYCL triangular matrix-vector product TRMV, TBMV and TPMV share.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

#include <SushiBLAS/blas_kernels/access_brick.hpp>
#include <SushiBLAS/blas_kernels/band_brick.hpp>
#include <SushiBLAS/blas_kernels/overwrite_store.hpp>
#include <SushiBLAS/blas_kernels/packed_brick.hpp>
#include <SushiBLAS/blas_kernels/triangle_window.hpp>
#include <SushiBLAS/blas_kernels/unit_diagonal.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/row_product.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/row_shape.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/vector_snapshot.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Computes x = op(A) * x in place: a snapshot of x into work, then one
                 *        row product per row of the triangle, read from the snapshot.
                 * @tparam Shape A shape RowShape holds; Brick reads op(A).
                 * @param upper Whether the triangle of op(A) is the upper one.
                 * @param work Device scratch of n elements no other task touches; null when n is 0.
                 * @see modules/kernels/README.md
                 */
                template<typename T, typename Shape, typename Brick>
                [[nodiscard]] Device::SubmittedEvents triangular_product(sycl::queue& queue,
                                                             const Shape& shape, const Brick& brick,
                                                             bool upper, bool unit_diag, int64_t n,
                                                             const T* a, T* x, int64_t incx,
                                                             T* work,
                                                             const std::vector<sycl::event>& deps)
                {
                    using W = Accumulator<T>;
                    const VectorSnapshot<T> snapshot{x, incx, work};
                    const OverwriteStore<T> store(OperandAccess{incx, 1, false});
                    const std::size_t rows = static_cast<std::size_t>(n);
                    const sycl::event copied = queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        Launch::indexed(h, queue, rows, snapshot);
                    });
                    Device::SubmittedEvents submitted{std::vector<sycl::event>{copied}};
                    submitted.append(queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(copied);
                        if (unit_diag)
                            row_product<W>(h, shape, n, n,
                                           TriangleWindow<UnitDiagonal<Brick>>{
                                               UnitDiagonal<Brick>{brick}, upper},
                                           a, work, int64_t{1}, store, x);
                        else
                            row_product<W>(h, shape, n, n, TriangleWindow<Brick>{brick, upper}, a,
                                           work, int64_t{1}, store, x);
                    }));
                    return submitted;
                }

                /**
                 * @brief Computes x = op(A) * x in place for a triangular op(A) read through
                 *        access, in the row shape choose_row_shape picks.
                 * @tparam Access BandAccess or PackedAccess of op(A).
                 * @param longest_row The most elements one row of op(A) stores.
                 * @param work Scratch of n elements no other task touches; null when n is 0.
                 * @see modules/kernels/README.md
                 */
                template<typename T, typename Access>
                [[nodiscard]] Device::SubmittedEvents triangular_product(sycl::queue& queue,
                                                             const Access& access, bool unit_diag,
                                                             int64_t n, int64_t longest_row,
                                                             const T* a, T* x, int64_t incx,
                                                             T* work,
                                                             const std::vector<sycl::event>& deps)
                {
                    const AccessBrick<Access> brick{access};
                    const RowShape choice =
                        choose_row_shape(Device::profile_for(queue), row_storage_of(brick), n, n,
                                         longest_row, sizeof(T));
                    return visit_row_shape(choice, [&](const auto& shape)
                    {
                        return triangular_product<T>(queue, shape, brick, brick.stores_upper(),
                                                     unit_diag, n, a, x, incx, work, deps);
                    });
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
