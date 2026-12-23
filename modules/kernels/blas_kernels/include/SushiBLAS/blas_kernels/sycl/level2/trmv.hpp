/**************************************************************************/
/* trmv.hpp                                                               */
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
 * @file trmv.hpp
 * @brief Defines the SYCL kernel of TRMV on the triangular product TBMV and TPMV share.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/matrix_vector_index.hpp>
#include <SushiBLAS/blas_kernels/triangular_solve_index.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/group_rows.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/per_item_rows.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/row_shape.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/triangular_product.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Computes TRMV, x = op(A) * x, with a given work-group width per row.
             * @param group_width 0 for one work-item per row; else a power of two the device takes
             *        as a work-group size, and then n must be above zero.
             * @param work Device scratch of n elements that no other task touches; may be null when
             *        n is 0.
             * @see modules/kernels/README.md
             */
            template<typename T>
            [[nodiscard]] Device::SubmittedEvents trmv(sycl::queue& queue, std::size_t group_width,
                                           Core::Layout layout, Core::Uplo uplo,
                                           Core::Transpose trans, Core::Diag diag,
                                           int64_t n, const T* a, int64_t lda, T* x, int64_t incx,
                                           T* work, const std::vector<sycl::event>& deps)
            {
                const bool eff_upper = Indexing::effective_upper(Core::is_transposed(trans),
                                                                 uplo == Core::Uplo::Upper);
                const bool unit_diag = (diag == Core::Diag::Unit);
                const DenseBrick brick{operand_access(layout, trans, lda)};
                if (group_width != 0)
                    return Detail::triangular_product<T>(queue, Detail::GroupRows{group_width},
                                                         brick, eff_upper, unit_diag, n, a, x,
                                                         incx, work, deps);
                const Detail::PerItemRows per_item{
                    Launch::plan_scalar(queue, static_cast<std::size_t>(n))};
                return Detail::triangular_product<T>(queue, per_item, brick, eff_upper, unit_diag,
                                                     n, a, x, incx, work, deps);
            }

            /**
             * @brief Computes TRMV, x = op(A) * x, in the row shape choose_row_shape picks.
             * @param work Device scratch of n elements that no other task touches; may be null when
             *        n is 0.
             * @see modules/kernels/README.md
             */
            template<typename T>
            [[nodiscard]] Device::SubmittedEvents trmv(sycl::queue& queue, Core::Layout layout, Core::Uplo uplo,
                                           Core::Transpose trans, Core::Diag diag,
                                           int64_t n, const T* a, int64_t lda, T* x, int64_t incx,
                                           T* work, const std::vector<sycl::event>& deps)
            {
                const bool eff_upper = Indexing::effective_upper(Core::is_transposed(trans),
                                                                 uplo == Core::Uplo::Upper);
                const bool unit_diag = (diag == Core::Diag::Unit);
                const DenseBrick brick{operand_access(layout, trans, lda)};
                const Detail::RowShape choice = Detail::choose_row_shape(
                    Device::profile_for(queue), Detail::row_storage_of(brick), n, n, n, sizeof(T));
                return Detail::visit_row_shape(choice, [&](const auto& shape)
                {
                    return Detail::triangular_product<T>(queue, shape, brick, eff_upper,
                                                         unit_diag, n, a, x, incx, work, deps);
                });
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
