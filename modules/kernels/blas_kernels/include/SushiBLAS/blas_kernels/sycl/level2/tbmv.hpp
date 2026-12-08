/**************************************************************************/
/* tbmv.hpp                                                               */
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
 * @file tbmv.hpp
 * @brief Defines the SYCL kernel of TBMV.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/blas_seam_kernels/band_access.hpp>

#include <SushiBLAS/blas_kernels/blas_kernels_log_category.hpp>
#include <SushiBLAS/blas_kernels/matrix_vector_index.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/triangular_product.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Computes TBMV, x = op(A) * x, in place for a triangular band matrix A with k
             *        off-diagonals.
             * @param lda Elements stored per column of A (column-major) or per row (row-major).
             * @param work Device scratch of n elements that no other task touches; may be null when
             *        n is 0.
             * @see kernels/README.md
             */
            template<typename T>
            [[nodiscard]] Device::SubmittedEvents tbmv(sycl::queue& queue, Core::Layout layout,
                                           Core::Uplo uplo, Core::Transpose trans, Core::Diag diag,
                                           int64_t n, int64_t k, const T* a, int64_t lda, T* x,
                                           int64_t incx, T* work,
                                           const std::vector<sycl::event>& deps)
            {
                const BandAccess access = triangle_band_access(layout, uplo, trans, k, lda);
                const bool unit_diag = (diag == Core::Diag::Unit);
                const int64_t longest_row = Indexing::band_row_length(n, k, 0);
                return Detail::triangular_product(queue, access, unit_diag, n, longest_row, a, x,
                                                  incx, work, deps);
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
