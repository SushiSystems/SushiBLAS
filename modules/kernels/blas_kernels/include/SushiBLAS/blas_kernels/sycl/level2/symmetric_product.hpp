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
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

#include <SushiBLAS/blas_kernels/access_brick.hpp>
#include <SushiBLAS/blas_kernels/band_brick.hpp>
#include <SushiBLAS/blas_kernels/blend_store.hpp>
#include <SushiBLAS/blas_kernels/mirrored.hpp>
#include <SushiBLAS/blas_kernels/packed_brick.hpp>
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
            namespace Detail
            {
                /**
                 * @brief Computes y = alpha * A * x + beta * y for a symmetric or Hermitian A of
                 *        which one triangle is stored, per work-item or per work-group by row.
                 * @tparam Conj Unconjugated for a symmetric A, Conjugated for a Hermitian one.
                 * @tparam Access BandAccess or PackedAccess of the stored triangle.
                 * @param longest_row The most elements one row of A holds, both triangles counted.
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
                    using W = Accumulator<T>;
                    const auto brick = mirrored<Conj>(AccessBrick<Access>{access});
                    const BlendStore<T> store(alpha, beta, OperandAccess{incy, 1, false});

                    const std::size_t width = (n > 0)
                        ? row_reduction_width(Device::profile_for(queue), longest_row)
                        : std::size_t{0};

                    return queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        if (width != 0)
                            row_product<W>(h, PaddedGroupRows{width, longest_row}, n, n, brick, a,
                                           x, incx, store, y);
                        else
                            row_product<W>(h, PerItemRows{Launch::plan_scalar(
                                                  queue, static_cast<std::size_t>(n))},
                                           n, n, brick, a, x, incx, store, y);
                    });
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
