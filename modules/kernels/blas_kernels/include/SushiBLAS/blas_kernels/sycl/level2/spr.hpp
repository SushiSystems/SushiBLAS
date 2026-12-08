/**************************************************************************/
/* spr.hpp                                                                */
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
 * @file spr.hpp
 * @brief Defines the SYCL kernel of SPR and HPR.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstdint>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/blas_seam_kernels/packed_access.hpp>

#include <SushiBLAS/blas_kernels/blas_kernels_log_category.hpp>
#include <SushiBLAS/blas_kernels/packed_cells.hpp>
#include <SushiBLAS/blas_kernels/rank_one_term.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/rank_update.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Computes SPR, A += alpha * x * x^T, on the uplo triangle of A packed in ap,
             *        one work-item per element of the square.
             * @tparam Conj Unconjugated for SPR, Conjugated for HPR, which adds alpha * x * x^H.
             * @tparam Scalar T for SPR, the real component type of T for HPR.
             * @see kernels/README.md
             */
            template<typename T, typename Conj = Unconjugated, typename Scalar = T>
            [[nodiscard]] sycl::event spr(sycl::queue& queue, Core::Layout layout, Core::Uplo uplo,
                                          int64_t n, Scalar alpha, const T* x, int64_t incx,
                                          T* ap, const std::vector<sycl::event>& deps)
            {
                static_assert(std::is_same_v<Scalar, T> || std::is_same_v<Scalar, RealType<T>>,
                              "alpha is a T for SPR and the real component type of T for HPR.");

                using W = Accumulator<T>;
                using Term = RankOneTerm<T, Conj, Scalar>;

                const PackedCells cells{packed_access(layout, uplo, Core::Transpose::NoTrans, n)};
                const Term term{alpha, x, incx, x, incx};

                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    Detail::rank_update<W, PackedCells, Term, Conj>(h, cells, term, ap,
                                                                    RowRange{0, n});
                });
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
