/**************************************************************************/
/* csc_gather.hpp                                                         */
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
 * @file csc_gather.hpp
 * @brief Defines gather_columns, which computes a transposed product over a column view.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/DOMAIN_KERNELS.md
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

#include <SushiBLAS/sparse_kernels/sycl/csc_view.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /** @brief Holds the dense operand and the result of a product over a column view. */
            template<typename T, typename Store>
            struct CscGatherOperands
            {
                int64_t nrhs;        /**< Columns of the dense operand and of the result. */
                const T* b;          /**< The dense operand, indexed by a row of A. */
                OperandAccess at_b;  /**< How element (row of A, rhs) of b is addressed. */
                bool conjugated;     /**< Whether the values of A are conjugated. */
                bool rhs_fastest;    /**< Whether neighbouring items take neighbouring rhs. */
                Store store;         /**< Writes element (column of A, rhs) of the result. */
                T* c;                /**< The result. */
            };

            /**
             * @brief Computes element (j, r) of op(A) * B for every column j of A and rhs r, one
             *        item each, summing column j's entries by ascending row.
             * @return The event of the product, unwaited.
             */
            template<typename T, typename Store>
            [[nodiscard]] sycl::event gather_columns(sycl::queue& queue, const CscView<T>& view,
                                                     const CscGatherOperands<T, Store>& operands,
                                                     const sycl::event& built)
            {
                using W = Accumulator<T>;
                const CscView<T> v = view;
                const CscGatherOperands<T, Store> o = operands;
                const auto outputs = static_cast<std::size_t>(v.cols * o.nrhs);
                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(built);
                    h.parallel_for(sycl::range<1>{outputs}, [=](sycl::id<1> id)
                    {
                        const auto flat = static_cast<int64_t>(id[0]);
                        const int64_t column = o.rhs_fastest ? flat / o.nrhs : flat % v.cols;
                        const int64_t rhs = o.rhs_fastest ? flat % o.nrhs : flat / v.cols;
                        W sum(0);
                        for (std::uint32_t k = v.starts[column]; k < v.starts[column + 1]; ++k)
                        {
                            const CscEntry<T> entry = v.entries[k];
                            sum += multiply(W(conjugate_if(o.conjugated, entry.value)),
                                            W(o.b[o.at_b.index(entry.row, rhs)]));
                        }
                        o.store(o.c, column, rhs, sum);
                    });
                });
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
