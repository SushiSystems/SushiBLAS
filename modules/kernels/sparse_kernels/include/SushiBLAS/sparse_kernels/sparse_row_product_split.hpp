/**************************************************************************/
/* sparse_row_product_split.hpp                                           */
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
 * @file sparse_row_product_split.hpp
 * @brief Declares sparse_row_product_split_of, the split of the sparse row product brick: rows of the result.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiRuntime/machine/node_split.hpp>
#include <SushiRuntime/machine/operand_map.hpp>
#include <SushiRuntime/machine/windowed_band_map.hpp>

#include <SushiBLAS/launch/split_maps.hpp>
#include <SushiBLAS/blas_kernels/row_product_split.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Holds where one array of a CSR matrix lies: its position among the bound operands,
         *        its first byte and the bytes of one element.
         * @see modules/kernels/sparse_kernels/README.md
         */
        struct ArrayPlace
        {
            std::uint32_t operand = 0;       /**< Position among the operands the task bound. */
            std::uint64_t byte_offset = 0;   /**< Bytes from the allocation's base to element 0. */
            std::uint64_t element_bytes = 0; /**< Bytes of one element. */
        };

        /**
         * @brief Holds what the split of one sparse row product C = alpha * A * B + beta * C reads:
         *        the extents of the CSR A, where its three arrays lie, and where B and C lie.
         * @see modules/kernels/sparse_kernels/README.md
         */
        struct SparseRowProductSplitShape
        {
            std::int64_t rows = 0;       /**< Rows of A, the rows of C. */
            std::int64_t columns = 0;    /**< Columns of A, the rows of B. */
            std::int64_t nnz = 0;        /**< Stored entries of A. */
            std::int64_t rhs = 1;        /**< Columns of B and C; 1 for a vector. */
            ArrayPlace offsets;          /**< The rows + 1 row offsets of A. */
            ArrayPlace indices;          /**< The column index of each stored entry. */
            ArrayPlace values;           /**< The value of each stored entry. */
            Launch::MatrixPlace dense;   /**< B, or x as a matrix of one column. */
            Launch::MatrixPlace result;  /**< C, or y as a matrix of one column. */
            bool reads_result = false;   /**< Whether the product reads C before it writes it. */
        };

        /**
         * @brief Returns the split shape of SpMV, y = alpha * A * x + beta * y: x and y as
         *        matrices of one column whose rows lie increment elements apart.
         * @pre x.increment > 0 and y.increment > 0.
         * @see modules/kernels/sparse_kernels/README.md
         */
        [[nodiscard]] inline SparseRowProductSplitShape
        sparse_vector_product_shape(std::int64_t rows, std::int64_t columns, std::int64_t nnz,
                                    const ArrayPlace& offsets, const ArrayPlace& indices,
                                    const ArrayPlace& values, const VectorPlace& x,
                                    const VectorPlace& y, bool reads_y) noexcept
        {
            const Launch::MatrixPlace dense{x.operand, x.byte_offset, x.element_bytes, x.increment, true};
            const Launch::MatrixPlace result{y.operand, y.byte_offset, y.element_bytes, y.increment, true};
            return SparseRowProductSplitShape{rows, columns, nnz, 1, offsets, indices, values,
                                              dense, result, reads_y};
        }

        /**
         * @brief Returns the split shape of SpMM, C = alpha * A * B + beta * C, with rhs columns
         *        of B and C stored row-major or column-major.
         * @param b B as stored; its rows_are_lines is set here.
         * @param c C as stored; its rows_are_lines is set here.
         * @see modules/kernels/sparse_kernels/README.md
         */
        [[nodiscard]] inline SparseRowProductSplitShape
        sparse_matrix_product_shape(std::int64_t rows, std::int64_t columns, std::int64_t nnz,
                                    std::int64_t rhs, bool row_major, const ArrayPlace& offsets,
                                    const ArrayPlace& indices, const ArrayPlace& values,
                                    Launch::MatrixPlace b, Launch::MatrixPlace c, bool reads_c) noexcept
        {
            b.rows_are_lines = row_major;
            c.rows_are_lines = row_major;
            return SparseRowProductSplitShape{rows, columns, nnz, rhs, offsets, indices, values,
                                              b, c, reads_c};
        }

        /**
         * @brief Returns the map of an array of count elements every part reads whole.
         * @see modules/kernels/sparse_kernels/README.md
         */
        [[nodiscard]] inline SushiRuntime::OperandMap whole_array_map(const ArrayPlace& place,
                                                                      std::int64_t count) noexcept
        {
            const Launch::MatrixPlace line{place.operand, place.byte_offset, place.element_bytes, count, true};
            return Launch::whole_map(line, 1, count);
        }

        /**
         * @brief Returns the map of the row offsets a part of rows [first, last) reads: offsets
         *        [first, last], one window of two offsets per row.
         * @see modules/kernels/sparse_kernels/README.md
         */
        [[nodiscard]] inline SushiRuntime::OperandMap row_offsets_map(const ArrayPlace& place) noexcept
        {
            return {place.operand, {SushiRuntime::WindowedBandMap{place.byte_offset, place.element_bytes,
                                                                  2 * place.element_bytes}}};
        }

        /**
         * @brief Returns the stored entries the cost model charges each row: nnz / rows rounded up.
         * @see modules/kernels/sparse_kernels/README.md
         */
        [[nodiscard]] constexpr std::uint64_t mean_row_entries(std::int64_t rows, std::int64_t nnz) noexcept
        {
            return rows <= 0 || nnz <= 0
                       ? 0
                       : (static_cast<std::uint64_t>(nnz) + static_cast<std::uint64_t>(rows) - 1) /
                             static_cast<std::uint64_t>(rows);
        }

        /**
         * @brief Returns the split of a sparse row product: rows of C, grain 1, the maps of the
         *        three arrays of A, of B and of C, and the cost of a row of mean length; the caller
         *        names the operation and its parameters.
         * @see modules/kernels/sparse_kernels/README.md
         */
        [[nodiscard]] inline SushiRuntime::NodeSplit
        sparse_row_product_split_of(const SparseRowProductSplitShape& shape)
        {
            SushiRuntime::NodeSplit split;
            split.axis = 0;
            split.extent = static_cast<std::uint64_t>(shape.rows);
            split.grain = 1;

            split.reads.push_back(row_offsets_map(shape.offsets));
            split.reads.push_back(whole_array_map(shape.indices, shape.nnz));
            split.reads.push_back(whole_array_map(shape.values, shape.nnz));
            split.reads.push_back(Launch::whole_map(shape.dense, shape.columns, shape.rhs));
            const SushiRuntime::OperandMap result = Launch::rows_map(shape.result, shape.rhs);
            if (shape.reads_result)
                split.reads.push_back(result);
            split.writes.push_back(result);

            const std::uint64_t entries = mean_row_entries(shape.rows, shape.nnz);
            const std::uint64_t rhs = static_cast<std::uint64_t>(shape.rhs);
            split.cost.operations.linear = 2 * entries * rhs;
            split.cost.bytes.linear =
                (entries * (shape.values.element_bytes + shape.indices.element_bytes)) +
                (entries * rhs * shape.dense.element_bytes) + shape.offsets.element_bytes +
                ((shape.reads_result ? 2 : 1) * rhs * shape.result.element_bytes);
            split.cost.bytes.fixed = shape.offsets.element_bytes;
            return split;
        }
    } // namespace Kernels
} // namespace SushiBLAS
