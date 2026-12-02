/**************************************************************************/
/* syrk.hpp                                                               */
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
 * @file syrk.hpp
 * @brief Defines the reference kernels of SYRK, single and batched.
 * @author Mustafa Garip
 */

#pragma once

#include <complex>
#include <cstdint>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/reference/reference_accumulator.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

#include <SushiBLAS/blas_kernels/rank_update_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace Reference
        {
            /**
             * @brief Computes C = alpha*op(A)*Conj(op(A))^T + beta*C on one triangle of C.
             * @tparam Conj Unconjugated for SYRK, Conjugated for HERK.
             * @tparam Scalar The type of alpha and beta: T, or its real component for HERK.
             * @param beta Exactly zero skips reading C.
             * @see kernels/README.md
             */
            template<typename T, typename Conj = Unconjugated, typename Scalar = T>
            void syrk(Core::Layout layout, Core::Uplo uplo, Core::Transpose trans,
                      int64_t n, int64_t k,
                      Scalar alpha, const T* a, int64_t lda,
                      Scalar beta, T* c, int64_t ldc)
            {
                using RW = ReferenceAccumulator<T>;
                using RWS = ReferenceAccumulator<Scalar>;
                const bool upper = (uplo == Core::Uplo::Upper);
                const OperandAccess op_a = operand_access(layout, trans, lda);

                for (int64_t i = 0; i < n; ++i)
                {
                    for (int64_t j = 0; j < n; ++j)
                    {
                        if (Indexing::outside_triangle(upper, i, j))
                            continue;

                        // The second factor is op(A)(j, l), conjugated under Conjugated.
                        ReferenceSum<T> sum;
                        for (int64_t l = 0; l < k; ++l)
                            sum.add(RW(op_a.at(a, i, l)) * Conj::apply(RW(op_a.at(a, j, l))));

                        // A zero beta must not read the prior value of C.
                        T& out =
                            c[Indexing::layout_offset(layout == Core::Layout::RowMajor, i, j, ldc)];
                        const RW updated = (beta == Scalar(0))
                            ? RW(RWS(alpha) * sum.value())
                            : RW(RWS(alpha) * sum.value() + RWS(beta) * RW(out));
                        out = T((i == j) ? Conj::diagonal(updated) : updated);
                    }
                }
            }

            /**
             * @brief Computes a batch of rank-k updates with the reference kernel.
             * @tparam Conj Unconjugated for SYRK, Conjugated for HERK.
             * @tparam Scalar The type of alpha and beta: T, or its real component for HERK.
             * @param str_a Element stride between consecutive A matrices; str_c likewise.
             * @see kernels/README.md
             */
            template<typename T, typename Conj = Unconjugated, typename Scalar = T>
            void syrk(Core::Layout layout, Core::Uplo uplo, Core::Transpose trans,
                      int64_t n, int64_t k,
                      Scalar alpha, const T* a, int64_t lda, int64_t str_a,
                      Scalar beta, T* c, int64_t ldc, int64_t str_c,
                      int64_t batch_size)
            {
                for (int64_t b_idx = 0; b_idx < batch_size; ++b_idx)
                {
                    syrk<T, Conj>(layout, uplo, trans, n, k, alpha,
                                  a + b_idx * str_a, lda,
                                  beta, c + b_idx * str_c, ldc);
                }
            }

        } // namespace Reference
    } // namespace Kernels
} // namespace SushiBLAS
