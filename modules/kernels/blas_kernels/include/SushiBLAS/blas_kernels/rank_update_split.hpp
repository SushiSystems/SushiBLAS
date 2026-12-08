/**************************************************************************/
/* rank_update_split.hpp                                                  */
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
 * @file rank_update_split.hpp
 * @brief Declares rank_update_split_of, the split of the rank update brick: rows of the matrix.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include <SushiRuntime/machine/node_split.hpp>

#include <SushiBLAS/launch/split_maps.hpp>
#include <SushiBLAS/blas_kernels/row_product_split.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Holds what the split of one rank update A += term reads: the rows x cols of A,
         *        how A is stored, the vectors a part reads as its own band and those it reads
         *        whole, and how many cells each row holds.
         *
         * Row u holds cols cells, or u + 1 cells when lower_triangle is set.
         * @see modules/kernels/blas_kernels/README.md
         */
        struct RankUpdateSplitShape
        {
            std::int64_t rows = 0;                   /**< Rows of A, the axis cut. */
            std::int64_t cols = 0;                   /**< Columns of A. */
            Launch::MatrixPlace a;                   /**< A as stored. */
            std::vector<VectorPlace> banded;         /**< Vectors indexed by the row: a part reads its band. */
            std::vector<VectorPlace> whole;          /**< Vectors indexed by the column: every part reads cols entries. */
            std::uint64_t cell_operations = 0;       /**< Operations of one cell. */
            bool lower_triangle = false;             /**< Whether row u holds u + 1 cells, not cols. */
        };

        /**
         * @brief Returns the split shape of GER over a dense m x n A: x is indexed by the row, so a
         *        part reads its band, and y by the column, so every part reads it whole.
         * @param a A as stored; its rows_are_lines is set here.
         * @see modules/kernels/blas_kernels/README.md
         */
        [[nodiscard]] inline RankUpdateSplitShape
        general_rank_update_shape(std::int64_t m, std::int64_t n, bool row_major,
                                  Launch::MatrixPlace a, const VectorPlace& x, const VectorPlace& y,
                                  std::uint64_t cell_operations)
        {
            a.rows_are_lines = row_major;
            return RankUpdateSplitShape{m, n, a, {x}, {y}, cell_operations, false};
        }

        /**
         * @brief Returns the split shape of SYR, SYR2, HER or HER2 over the lower triangle of a
         *        dense A of order n: a cell (i, j) reads entry j of each vector, which may lie
         *        anywhere in [0, i], so every part reads each vector whole.
         * @param a A as stored; its rows_are_lines is set here.
         * @see modules/kernels/blas_kernels/README.md
         */
        [[nodiscard]] inline RankUpdateSplitShape
        lower_rank_update_shape(std::int64_t n, bool row_major, Launch::MatrixPlace a,
                                std::vector<VectorPlace> vectors, std::uint64_t cell_operations)
        {
            a.rows_are_lines = row_major;
            return RankUpdateSplitShape{n, n, a, {}, std::move(vectors), cell_operations, true};
        }

        /**
         * @brief Returns the split of a rank update: rows of A, grain 1, join none, the whole
         *        stored rows each part reads and writes, the vectors and the cost of a part's
         *        trapezoid; the caller names the operation and its parameters.
         * @see modules/kernels/blas_kernels/README.md
         */
        [[nodiscard]] inline SushiRuntime::NodeSplit rank_update_split_of(const RankUpdateSplitShape& shape)
        {
            SushiRuntime::NodeSplit split;
            split.axis = 0;
            split.extent = static_cast<std::uint64_t>(shape.rows);
            split.grain = 1;

            const SushiRuntime::OperandMap a = Launch::rows_map(shape.a, shape.cols);
            split.reads.push_back(a);
            std::uint64_t band_bytes = 0;
            for (const VectorPlace& v : shape.banded)
            {
                split.reads.push_back(Launch::elements_map(v.operand, v.byte_offset, v.element_bytes,
                                                           v.increment));
                band_bytes += v.element_bytes;
            }
            std::uint64_t whole_bytes = 0;
            for (const VectorPlace& v : shape.whole)
            {
                const Launch::MatrixPlace place{v.operand, v.byte_offset, v.element_bytes,
                                                v.increment, true};
                split.reads.push_back(Launch::whole_map(place, shape.cols, 1));
                whole_bytes += static_cast<std::uint64_t>(shape.cols) * v.element_bytes;
            }
            split.writes.push_back(a);

            const std::uint64_t cell_bytes = 2 * shape.a.element_bytes;
            const std::uint64_t row_cells = shape.lower_triangle ? 1 : static_cast<std::uint64_t>(shape.cols);
            const std::uint64_t slope_cells = shape.lower_triangle ? 1 : 0;
            split.cost.operations.linear = shape.cell_operations * row_cells;
            split.cost.operations.slope = shape.cell_operations * slope_cells;
            split.cost.bytes.linear = cell_bytes * row_cells + band_bytes;
            split.cost.bytes.slope = cell_bytes * slope_cells;
            split.cost.bytes.fixed = whole_bytes;
            return split;
        }
    } // namespace Kernels
} // namespace SushiBLAS
