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

#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

#include <SushiBLAS/blas_kernels/blend_store.hpp>
#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/mirrored.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/mirrored_tiles.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Computes rows [rows.first, rows.first + rows.count) of SYMV or HEMV,
             *        y = alpha*A*x + beta*y, from one triangle of A; other rows of y stay as they were.
             * @tparam Conj Unconjugated for symv, Conjugated for hemv.
             * @pre 0 <= rows.first and rows.first + rows.count <= n.
             * @see modules/kernels/README.md
             */
            template<typename T, typename Conj = Unconjugated>
            [[nodiscard]] sycl::event symv_rows(sycl::queue& queue, Core::Layout layout,
                                                Core::Uplo uplo, int64_t n, T alpha, const T* a,
                                                int64_t lda, const T* x, int64_t incx, T beta,
                                                T* y, int64_t incy, RowRange rows,
                                                const std::vector<sycl::event>& deps)
            {
                const DenseBrick stored{operand_access(layout, Core::Transpose::NoTrans, lda)};
                const auto brick = mirrored<Conj>(stored, uplo == Core::Uplo::Upper);
                const BlendStore<T> store(alpha, beta, OperandAccess{incy, 1, false});
                return Detail::mirrored_row_product<T>(queue, brick, n, n, a, x, incx, store, y,
                                                       rows, deps);
            }

            /**
             * @brief Computes SYMV or HEMV, y = alpha*A*x + beta*y: symv_rows over every row.
             * @tparam Conj Unconjugated for symv, Conjugated for hemv.
             * @see modules/kernels/README.md
             */
            template<typename T, typename Conj = Unconjugated>
            [[nodiscard]] sycl::event symv(sycl::queue& queue, Core::Layout layout, Core::Uplo uplo,
                             int64_t n, T alpha, const T* a, int64_t lda,
                             const T* x, int64_t incx, T beta, T* y, int64_t incy,
                             const std::vector<sycl::event>& deps)
            {
                return symv_rows<T, Conj>(queue, layout, uplo, n, alpha, a, lda, x, incx, beta, y,
                                          incy, RowRange{0, n}, deps);
            }

            /**
             * @brief Computes SYMV or HEMV, y = alpha*A*x + beta*y, reading each stored tile of
             *        one triangle of A once.
             * @tparam Conj Unconjugated for symv, Conjugated for hemv.
             * @param workspace Scratch of mirrored_product_workspace<T>(n, n) elements no other
             *        task touches; null when that size is 0.
             * @see modules/kernels/README.md
             */
            template<typename T, typename Conj = Unconjugated>
            [[nodiscard]] Device::SubmittedEvents symv(sycl::queue& queue, Core::Layout layout,
                                                       Core::Uplo uplo, int64_t n, T alpha,
                                                       const T* a, int64_t lda, const T* x,
                                                       int64_t incx, T beta, T* y, int64_t incy,
                                                       Accumulator<T>* workspace,
                                                       const std::vector<sycl::event>& deps)
            {
                const DenseBrick stored{operand_access(layout, Core::Transpose::NoTrans, lda)};
                const auto brick = mirrored<Conj>(stored, uplo == Core::Uplo::Upper);
                const BlendStore<T> store(alpha, beta, OperandAccess{incy, 1, false});
                return Detail::mirrored_product<T>(queue, brick, n, n, a, x, incx, store, y,
                                                   workspace, deps);
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
