/**************************************************************************/
/* row_product.hpp                                                        */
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
 * @file row_product.hpp
 * @brief Defines row_product, the one matrix-vector product kernel over a row-windowed matrix brick.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>

#include <SushiBLAS/blas_kernels/matrix_brick.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/row_terms.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Records y(row) = store(sum over the row's window of op(A)(row, k) * x(k))
                 *        for every row, in the launch shape and summation order Shape names.
                 * @tparam W Accumulator<T>, the type a row is summed in.
                 * @tparam Shape PerItemRows, GroupRows or PaddedGroupRows.
                 * @pre rows is above zero when Shape launches work-groups.
                 * @see modules/kernels/blas_kernels/README.md
                 */
                template<typename W, typename Brick, typename Store, typename Shape, typename T>
                void row_product(sycl::handler& h, const Shape& shape, int64_t rows, int64_t cols,
                                 const Brick& brick, const T* a, const T* x, int64_t incx,
                                 const Store& store, T* y)
                {
                    static_assert(MatrixBrickCheck<Brick, T>::value, "Brick is a matrix brick.");
                    static_assert(Brick::K_HAS_CURSOR, "A row product walks a row by cursor.");
                    static_assert(std::is_same<W, Accumulator<T>>::value,
                                  "A row is summed in Accumulator<T>.");

                    const RowTerms<W, Brick, T> terms{brick, a, x, incx, cols};
                    shape.template launch<W>(h, rows, terms, store, y);
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
