/**************************************************************************/
/* row_shape.hpp                                                          */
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
 * @file row_shape.hpp
 * @brief Declares RowShape and choose_row_shape, the one rule that picks the launch shape of a row product.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <variant>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>

#include <SushiBLAS/blas_kernels/sycl/level2/group_rows.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/padded_group_rows.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/per_item_rows.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/row_reduction.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/tiled_rows.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Names one launch shape of a row product, each holding its own geometry.
                 * @see modules/kernels/blas_kernels/README.md
                 */
                using RowShape = std::variant<PerItemRows, GroupRows, PaddedGroupRows, TiledRows>;

                /** @brief Holds which axis of a brick's storage is adjacent in memory. */
                struct RowStorage
                {
                    bool rows_contiguous = false;    /**< Consecutive columns of a row are adjacent. */
                    bool columns_contiguous = false; /**< Consecutive rows of a column are adjacent. */
                };

                /** @brief Returns the storage axes of a matrix brick, from its own queries. */
                template<typename Brick>
                [[nodiscard]] constexpr RowStorage row_storage_of(const Brick& brick) noexcept
                {
                    return RowStorage{brick.contiguous_rows(), brick.contiguous_columns()};
                }

                /**
                 * @brief Returns the work-group shape of rows of cols columns whose longest window
                 *        holds longest_row: GroupRows over whole rows, PaddedGroupRows over narrower.
                 */
                [[nodiscard]] inline RowShape group_shape(std::size_t width, int64_t cols,
                                                          int64_t longest_row) noexcept
                {
                    if (longest_row < cols)
                        return PaddedGroupRows{width, longest_row};
                    return GroupRows{width};
                }

                /**
                 * @brief Chooses the shape of a product over rows rows of cols columns of
                 *        element_bytes each, the longest window holding longest_row: a work-group
                 *        per row when a row is contiguous and long enough, TiledRows when a column
                 *        is contiguous unless a GPU would hold fewer blocks than units, else by
                 *        length.
                 * @see modules/kernels/blas_kernels/README.md
                 */
                [[nodiscard]] inline RowShape choose_row_shape(const Device::Profile& p,
                                                               RowStorage storage, int64_t rows,
                                                               int64_t cols, int64_t longest_row,
                                                               std::size_t element_bytes) noexcept
                {
                    const std::size_t count = rows > 0 ? static_cast<std::size_t>(rows)
                                                       : std::size_t{0};
                    const RowShape per_item =
                        PerItemRows{Launch::plan_for(p, count, std::size_t{1})};
                    if (rows <= 0)
                        return per_item;

                    const std::size_t width = row_reduction_width(p, longest_row);
                    if (storage.columns_contiguous && !storage.rows_contiguous)
                    {
                        const TiledRows tiled =
                            tiled_rows_for(p, rows, longest_row, element_bytes);
                        const bool few_blocks = !p.is_cpu && tiled.blocks(rows) < p.compute_units;
                        if (width != 0 && few_blocks)
                            return group_shape(width, cols, longest_row);
                        return tiled;
                    }
                    if (width != 0)
                        return group_shape(width, cols, longest_row);
                    return per_item;
                }

                /**
                 * @brief Calls visit with the shape a RowShape holds.
                 * @return What visit returns.
                 */
                template<typename Visit>
                decltype(auto) visit_row_shape(const RowShape& shape, Visit&& visit)
                {
                    return std::visit(std::forward<Visit>(visit), shape);
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
