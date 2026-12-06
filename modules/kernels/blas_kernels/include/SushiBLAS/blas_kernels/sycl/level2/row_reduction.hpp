/**************************************************************************/
/* row_reduction.hpp                                                      */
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
 * @file row_reduction.hpp
 * @brief Defines the work-group-per-row reduction GEMV, SYMV and TRMV share.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>

#include <SushiBLAS/blas_kernels/matrix_vector_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Returns the work-group width that reduces one row of length len, or 0 for one work-item per row.
                 * @return A power of two the device accepts, or 0 when the device profile keeps the per-item shape.
                 * @see kernels/README.md
                 */
                [[nodiscard]] inline std::size_t row_reduction_width(const Device::Profile& p,
                                                                     int64_t len) noexcept
                {
                    if (len <= 0)
                        return 0;
                    if (Reduce::planned_partials(p, static_cast<std::size_t>(len)) == 0)
                        return 0;
                    return Reduce::group_width(p);
                }

                /**
                 * @brief Launches one work-group per row; each folds `element(row, k)` over the
                 *        row's window in a fixed-order tree.
                 * @tparam T The partial type: Accumulator of the element type.
                 * @tparam Window Callable `(int64_t row) -> Indexing::RowWindow`.
                 * @pre width is a power of two from row_reduction_width, and rows is above zero.
                 * @see kernels/README.md
                 */
                template<typename T, typename Window, typename Element, typename Store>
                void reduce_row_windows_by_group(sycl::handler& h, int64_t rows, std::size_t width,
                                                 Window window, Element element, Store store)
                {
                    sycl::local_accessor<T, 1> tile(sycl::range<1>(width), h);

                    Launch::per_group(h, static_cast<std::size_t>(rows), width,
                                      [=](std::size_t group_row, const sycl::nd_item<1>& it)
                    {
                        const int64_t row = static_cast<int64_t>(group_row);
                        const Indexing::RowWindow columns = window(row);

                        // A window is never negative, so its columns convert to std::size_t unchanged.
                        const Reduce::LaneWalk walk{
                            static_cast<std::size_t>(columns.first) + it.get_local_id(0),
                            static_cast<std::size_t>(columns.last), width};

                        Reduce::group_fold<Reduce::PlainSum, T, Reduce::SubGroupTailEnding>(
                            it, width, tile, walk,
                            [&](std::size_t k) -> T
                            {
                                SUSHIBLAS_INLINE_CALL return element(row, static_cast<int64_t>(k));
                            },
                            [&](T sum) { SUSHIBLAS_INLINE_CALL store(row, sum); });
                    });
                }

                /**
                 * @brief Launches one work-group per row; each folds `element(row, k)` over k in a fixed-order tree.
                 * @tparam T The partial type: Accumulator of the element type.
                 * @tparam Element Callable `(int64_t row, int64_t k) -> T`.
                 * @tparam Store Callable `(int64_t row, T sum)`, called once per row by local item 0.
                 * @pre width is a power of two returned by row_reduction_width.
                 * @see kernels/README.md
                 */
                template<typename T, typename Element, typename Store>
                void reduce_rows_by_group(sycl::handler& h, int64_t rows, int64_t len,
                                          std::size_t width, Element element, Store store)
                {
                    reduce_row_windows_by_group<T>(h, rows, width, Indexing::WholeRow{len},
                                                   std::move(element), std::move(store));
                }
            } // namespace Detail

            /** @brief Names Detail::row_reduction_width, the work-group width a row reduction takes, to the tests that pin its threshold. */
            using Detail::row_reduction_width;
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
