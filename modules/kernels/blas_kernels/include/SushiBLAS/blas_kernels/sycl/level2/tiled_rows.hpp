/**************************************************************************/
/* tiled_rows.hpp                                                         */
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
 * @file tiled_rows.hpp
 * @brief Declares TiledRows, the row-product shape in which a work-group owns a block of rows, a lane a row and a slice a run of columns.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/force_inline.hpp>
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
                 * @brief Folds a block of `lanes` rows per work-group: local item l takes row
                 *        `group * lanes + l % lanes` and slice `l / lanes` of the columns, ascending,
                 *        and the slices are added in a halving tree of fixed order.
                 * @see modules/kernels/blas_kernels/README.md
                 */
                struct TiledRows
                {
                    std::size_t lanes = 1;  /**< Rows of one block: one per lane of a sub-group. */
                    std::size_t slices = 1; /**< Column slices of a block; a power of two. */

                    /** @brief Returns the work-items of one work-group: lanes times slices. */
                    [[nodiscard]] constexpr std::size_t group_size() const noexcept
                    {
                        return lanes * slices;
                    }

                    /** @brief Returns the work-groups that cover rows rows. */
                    [[nodiscard]] constexpr std::size_t blocks(int64_t rows) const noexcept
                    {
                        const std::size_t count = static_cast<std::size_t>(rows);
                        return (count + lanes - 1) / lanes;
                    }

                    /**
                     * @brief Records the fold of every row into a handler.
                     * @tparam Terms RowTerms of the brick.
                     * @tparam Store A store called as store(y, row, 0, sum).
                     * @pre rows is above zero; lanes and slices are above zero, slices a power of
                     *      two, and the device accepts a work-group of group_size() items.
                     */
                    template<typename W, typename Terms, typename Store, typename T>
                    void launch(sycl::handler& h, int64_t rows, const Terms& terms,
                                const Store& store, T* y) const
                    {
                        const std::size_t width = lanes;
                        const std::size_t parts = slices;
                        sycl::local_accessor<W, 1> partials(sycl::range<1>(width * parts), h);

                        Launch::per_group(h, blocks(rows), width * parts,
                                          [=](std::size_t block, const sycl::nd_item<1>& it)
                        {
                            const std::size_t local = it.get_local_id(0);
                            const std::size_t lane = local % width;
                            const std::size_t slice = local / width;
                            const int64_t row = static_cast<int64_t>(block * width + lane);
                            const bool live = row < rows;

                            Indexing::RowWindow own{0, 0};
                            if (live)
                                own = terms.window(row);
                            const bool holds = live && own.first < own.last;

                            // The block's columns are the union of its rows' windows; an empty row adds none.
                            const int64_t low = sycl::reduce_over_group(
                                it.get_group(),
                                holds ? own.first : std::numeric_limits<int64_t>::max(),
                                sycl::minimum<int64_t>());
                            const int64_t high = sycl::reduce_over_group(
                                it.get_group(),
                                holds ? own.last : std::numeric_limits<int64_t>::min(),
                                sycl::maximum<int64_t>());

                            W sum(0);
                            if (holds)
                            {
                                const int64_t count = static_cast<int64_t>(parts);
                                const int64_t chunk = (high - low + count - 1) / count;
                                const int64_t start = low + static_cast<int64_t>(slice) * chunk;
                                const int64_t begin = start > own.first ? start : own.first;
                                const int64_t stop = start + chunk < own.last ? start + chunk
                                                                              : own.last;
                                if (begin < stop)
                                {
                                    auto walk = terms.cursor(row, begin);
                                    for (int64_t k = begin; k < stop; ++k)
                                    {
                                        SUSHIBLAS_INLINE_CALL sum = terms.accumulate(sum, row, k,
                                                                                     walk);
                                        terms.advance(walk, row, k);
                                    }
                                }
                            }
                            partials[local] = sum;
                            sycl::group_barrier(it.get_group());

                            for (std::size_t half = parts / 2; half > 0; half /= 2)
                            {
                                if (slice < half)
                                    partials[local] += partials[local + half * width];
                                sycl::group_barrier(it.get_group());
                            }

                            if (slice == 0 && live)
                                SUSHIBLAS_INLINE_CALL store(y, row, int64_t{0}, partials[lane]);
                        });
                    }
                };

                /** @brief The fewest bytes of one column a block reads: one 128-byte line. */
                inline constexpr std::size_t K_TILED_COLUMN_RUN_BYTES = 128;

                /** @brief Groups each compute unit holds before the lanes of a block narrow. */
                inline constexpr std::size_t K_TILED_GROUPS_PER_UNIT = 2;

                /**
                 * @brief Returns the lanes of a block of rows on a GPU: halved from @p widest while
                 *        the blocks give fewer than K_TILED_GROUPS_PER_UNIT groups a compute unit
                 *        and half the lanes still read K_TILED_COLUMN_RUN_BYTES of a column.
                 */
                [[nodiscard]] inline std::size_t occupying_lanes(const Device::Profile& p,
                                                                 int64_t rows, std::size_t widest,
                                                                 std::size_t element_bytes) noexcept
                {
                    const std::size_t units = p.compute_units > 0 ? p.compute_units : 1;
                    const std::size_t wanted = units * K_TILED_GROUPS_PER_UNIT;
                    const std::size_t count = rows > 0 ? static_cast<std::size_t>(rows) : 1;
                    const std::size_t bytes = element_bytes > 0 ? element_bytes : 1;
                    std::size_t lanes = widest;
                    while (lanes > 1 && (count + lanes - 1) / lanes < wanted &&
                           (lanes / 2) * bytes >= K_TILED_COLUMN_RUN_BYTES)
                        lanes /= 2;
                    return lanes;
                }

                /**
                 * @brief Returns the TiledRows a device gives rows rows of row_length columns of
                 *        element_bytes each: on a CPU a lane per sub-group item, on a GPU the lanes
                 *        of occupying_lanes, and as many slices as the work-group width allows,
                 *        no more than the row holds lanes-wide runs.
                 * @return A shape whose lanes and slices are powers of two above zero.
                 * @see modules/kernels/blas_kernels/README.md
                 */
                [[nodiscard]] inline TiledRows tiled_rows_for(const Device::Profile& p,
                                                              int64_t rows, int64_t row_length,
                                                              std::size_t element_bytes) noexcept
                {
                    const std::size_t width = Reduce::group_width(p);
                    const std::size_t sub_group = Reduce::floor_pow2(p.sub_group_size);
                    const std::size_t widest = sub_group < width ? sub_group : width;
                    const std::size_t lanes =
                        p.is_cpu ? widest : occupying_lanes(p, rows, widest, element_bytes);
                    const std::size_t most = width / lanes;
                    const std::size_t length =
                        row_length > 0 ? static_cast<std::size_t>(row_length) : std::size_t{0};
                    const std::size_t runs = Reduce::floor_pow2((length + lanes - 1) / lanes);
                    return TiledRows{lanes, runs < most ? runs : most};
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
