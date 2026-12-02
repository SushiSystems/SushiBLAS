/**************************************************************************/
/* spr2.hpp                                                               */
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
 * @file spr2.hpp
 * @brief Defines the SYCL kernel of SPR2 and HPR2.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/blas_seam_kernels/packed_access.hpp>

#include <SushiBLAS/blas_kernels/blas_kernels_log_category.hpp>
#include <SushiBLAS/blas_kernels/rank_update_index.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/syr2.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Computes SPR2, A += alpha * (x * y^T + y * x^T), on the uplo triangle of A
             *        packed in ap, one work-item per element of the square.
             * @tparam Conj Unconjugated for SPR2, Conjugated for HPR2, which adds
             *         alpha * x * y^H + conj(alpha) * y * x^H.
             * @see kernels/README.md
             */
            template<typename T, typename Conj = Unconjugated>
            [[nodiscard]] sycl::event spr2(sycl::queue& queue, Core::Layout layout,
                                           Core::Uplo uplo, int64_t n, T alpha, const T* x,
                                           int64_t incx, const T* y, int64_t incy, T* ap,
                                           const std::vector<sycl::event>& deps)
            {
                using W = Accumulator<T>;

                const PackedAccess access =
                    packed_access(layout, uplo, Core::Transpose::NoTrans, n);

                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    // The fastest index walks the axis a stored line runs along.
                    const bool by_rows = access.by_rows;
                    h.parallel_for(
                        sycl::range<2>(static_cast<std::size_t>(n), static_cast<std::size_t>(n)),
                        [=](sycl::id<2> idx)
                        {
                            const Indexing::GridCoord at = Indexing::element_coord(
                                static_cast<int64_t>(idx[0]), static_cast<int64_t>(idx[1]),
                                !by_rows);
                            const int64_t i = at.row;
                            const int64_t j = at.col;
                            if (!access.holds(i, j))
                                return;

                            T& ref = ap[access.index(i, j)];
                            const W term = Detail::rank2_term(Conj{}, W(alpha),
                                                              W(x[i * incx]), W(y[j * incy]),
                                                              W(y[i * incy]), W(x[j * incx]));
                            const W updated = W(ref) + term;
                            ref = T((i == j) ? Conj::diagonal(updated) : updated);
                        });
                });
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
