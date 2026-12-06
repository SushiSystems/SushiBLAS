/**************************************************************************/
/* symv.hpp                                                               */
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
 * @file symv.hpp
 * @brief Defines the SYCL kernel of SYMV and HEMV.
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
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

#include <SushiBLAS/blas_kernels/blend_store.hpp>
#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/mirrored.hpp>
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
             * @brief Computes SYMV or HEMV, y = alpha*A*x + beta*y, reading one triangle of A.
             * @tparam Conj Unconjugated for symv, Conjugated for hemv.
             * @see modules/kernels/README.md
             */
            template<typename T, typename Conj = Unconjugated>
            [[nodiscard]] sycl::event symv(sycl::queue& queue, Core::Layout layout, Core::Uplo uplo,
                             int64_t n, T alpha, const T* a, int64_t lda,
                             const T* x, int64_t incx, T beta, T* y, int64_t incy,
                             const std::vector<sycl::event>& deps)
            {
                using W = Accumulator<T>;
                const DenseBrick stored{operand_access(layout, Core::Transpose::NoTrans, lda)};
                const auto brick = mirrored<Conj>(stored, uplo == Core::Uplo::Upper);
                const BlendStore<T> store(alpha, beta, OperandAccess{incy, 1, false});

                const std::size_t width = (n > 0)
                    ? Detail::row_reduction_width(Device::profile_for(queue), n)
                    : std::size_t{0};

                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    if (width != 0)
                        Detail::row_product<W>(h, Detail::GroupRows{width}, n, n, brick, a, x,
                                               incx, store, y);
                    else
                        Detail::row_product<W>(
                            h, Detail::PerItemRows{Launch::plan_scalar(
                                   queue, static_cast<std::size_t>(n))}, n, n, brick, a, x,
                            incx, store, y);
                });
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
