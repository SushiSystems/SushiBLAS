/**************************************************************************/
/* row_product_split.hpp                                                  */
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
 * @file row_product_split.hpp
 * @brief Declares row_product_split_of, the split of the row product brick: rows of the result.
 * @author Mustafa Garip
 */

#pragma once

#include <algorithm>
#include <cstdint>

#include <SushiRuntime/machine/node_split.hpp>

#include <SushiBLAS/launch/split_maps.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Holds where a strided vector operand lies: its position among the bound operands,
         *        its first byte, its element size and the elements between two of its entries.
         * @see modules/kernels/blas_kernels/README.md
         */
        struct VectorPlace
        {
            std::uint32_t operand = 0;       /**< Position among the operands the task bound. */
            std::uint64_t byte_offset = 0;   /**< Bytes from the allocation's base to entry 0. */
            std::uint64_t element_bytes = 0; /**< Bytes of one element. */
            std::int64_t increment = 1;      /**< Elements between two entries; above zero. */
        };

        /**
         * @brief Holds what the split of one row product y = alpha * op(A) * x + beta * y reads:
         *        rows x cols of op(A), how A is stored and where x and y lie.
         *
         * A is stored as lines leading_dimension elements apart, each holding line_elements
         * elements; a.rows_are_lines says whether row i of op(A) lies in stored line i.
         * @see modules/kernels/blas_kernels/README.md
         */
        struct RowProductSplitShape
        {
            std::int64_t rows = 0;          /**< Rows of op(A), the length of y. */
            std::int64_t cols = 0;          /**< Columns of op(A), the length of x. */
            std::int64_t row_terms = 0;     /**< Terms the longest row of op(A) sums. */
            Launch::MatrixPlace a;          /**< A as stored. */
            std::int64_t line_elements = 0; /**< Elements one stored line of A holds. */
            VectorPlace x;                  /**< The vector multiplied. */
            VectorPlace y;                  /**< The vector written. */
            bool reads_y = false;           /**< Whether the product reads y before it writes it. */
            std::int64_t stored_lines = 0;  /**< Stored lines of A a part reads when it reads A whole. */
        };

        /**
         * @brief Returns the split shape of GEMV over a dense A: a row of op(A) is a stored line
         *        when a row-major A is not transposed or a column-major A is.
         * @param a A as stored; its rows_are_lines is set here.
         * @see modules/kernels/blas_kernels/README.md
         */
        [[nodiscard]] inline RowProductSplitShape
        dense_row_product_shape(std::int64_t rows, std::int64_t cols, bool row_major,
                                bool transposed, Launch::MatrixPlace a, const VectorPlace& x,
                                const VectorPlace& y, bool reads_y) noexcept
        {
            a.rows_are_lines = row_major != transposed;
            return RowProductSplitShape{rows, cols, cols, a, a.rows_are_lines ? cols : rows, x, y,
                                        reads_y, cols};
        }

        /**
         * @brief Returns the split shape of GBMV over a band A of lower and upper diagonals: each
         *        stored line holds lower + upper + 1 elements, and a row of op(A) is a stored line
         *        when a row-major A is not transposed or a column-major A is.
         * @param a A as stored; its rows_are_lines is set here.
         * @see modules/kernels/blas_kernels/README.md
         */
        [[nodiscard]] inline RowProductSplitShape
        band_row_product_shape(std::int64_t rows, std::int64_t cols, std::int64_t lower,
                               std::int64_t upper, bool row_major, bool transposed,
                               Launch::MatrixPlace a, const VectorPlace& x, const VectorPlace& y,
                               bool reads_y) noexcept
        {
            a.rows_are_lines = row_major != transposed;
            const std::int64_t width = lower + upper + 1;
            return RowProductSplitShape{rows, cols, std::min(cols, width), a, width, x, y,
                                        reads_y, cols};
        }

        /**
         * @brief Returns the split shape of a mirrored product of order n: every part reads A
         *        whole, stored_lines lines of line_elements elements, since a row reads a column too.
         * @param longest_row The most elements one row of A holds, both triangles counted.
         * @see modules/kernels/blas_kernels/README.md
         */
        [[nodiscard]] inline RowProductSplitShape
        mirrored_row_product_shape(std::int64_t n, std::int64_t longest_row, Launch::MatrixPlace a,
                                   std::int64_t stored_lines, std::int64_t line_elements,
                                   const VectorPlace& x, const VectorPlace& y, bool reads_y) noexcept
        {
            a.rows_are_lines = false;
            return RowProductSplitShape{n, n, longest_row, a, line_elements, x, y, reads_y,
                                        stored_lines};
        }

        /**
         * @brief Returns the split of a row product: rows of y, grain 1, the maps of A, x and y
         *        and the cost of a row; the caller names the operation and its parameters.
         * @see modules/kernels/blas_kernels/README.md
         */
        [[nodiscard]] inline SushiRuntime::NodeSplit row_product_split_of(const RowProductSplitShape& shape)
        {
            SushiRuntime::NodeSplit split;
            split.axis = 0;
            split.extent = static_cast<std::uint64_t>(shape.rows);
            split.grain = 1;

            if (shape.a.rows_are_lines)
                split.reads.push_back(Launch::rows_map(shape.a, shape.line_elements));
            else
            {
                Launch::MatrixPlace lines = shape.a;
                lines.rows_are_lines = true;
                split.reads.push_back(Launch::whole_map(lines, shape.stored_lines, shape.line_elements));
            }
            const Launch::MatrixPlace x{shape.x.operand, shape.x.byte_offset, shape.x.element_bytes,
                                        shape.x.increment, true};
            split.reads.push_back(Launch::whole_map(x, shape.cols, 1));
            const SushiRuntime::OperandMap y = Launch::elements_map(
                shape.y.operand, shape.y.byte_offset, shape.y.element_bytes, shape.y.increment);
            if (shape.reads_y)
                split.reads.push_back(y);
            split.writes.push_back(y);

            const std::uint64_t terms = static_cast<std::uint64_t>(shape.row_terms);
            split.cost.operations.linear = 2 * terms;
            split.cost.bytes.linear = (terms * shape.a.element_bytes) +
                                      (shape.reads_y ? 2 : 1) * shape.y.element_bytes;
            split.cost.bytes.fixed = static_cast<std::uint64_t>(shape.cols) * shape.x.element_bytes;
            return split;
        }
    } // namespace Kernels
} // namespace SushiBLAS
