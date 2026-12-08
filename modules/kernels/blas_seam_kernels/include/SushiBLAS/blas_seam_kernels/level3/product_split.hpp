/**************************************************************************/
/* product_split.hpp                                                      */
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
 * @file product_split.hpp
 * @brief Declares product_split_of, the split of the product brick plan_product plans: rows or columns of C.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiRuntime/machine/node_split.hpp>

#include <SushiBLAS/launch/split_maps.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Names the axis of C a product is cut along, as NodeSplit::axis carries it.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        enum class ProductSplitAxis : std::uint32_t
        {
            Rows = 0,   /**< Parts hold consecutive rows of C and of op(A). */
            Columns = 1, /**< Parts hold consecutive columns of C and of op(B). */
            Batch = 2    /**< Parts hold consecutive matrices of a batched product. */
        };

        /**
         * @brief Holds what the split of one product reads: C = op(A) op(B), m x n with depth k,
         *        each operand placed as the product reads it, op applied.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        struct ProductSplitShape
        {
            std::int64_t m = 0;       /**< Rows of C. */
            std::int64_t n = 0;       /**< Columns of C. */
            std::int64_t k = 0;       /**< The depth. */
            Launch::MatrixPlace a;    /**< op(A), m x k. */
            Launch::MatrixPlace b;    /**< op(B), k x n. */
            Launch::MatrixPlace c;    /**< C, m x n. */
            bool reads_c = false;     /**< Whether the product reads C before it writes it. */
        };

        /**
         * @brief Returns the axis a product is cut along: the longer side of C, rows on a tie.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        [[nodiscard]] constexpr ProductSplitAxis product_split_axis(std::int64_t m, std::int64_t n) noexcept
        {
            return m >= n ? ProductSplitAxis::Rows : ProductSplitAxis::Columns;
        }

        /**
         * @brief Returns the split of a product: the axis, its extent, the map of each operand,
         *        the grain and the cost; the caller names the operation and its parameters.
         * @tparam T The element type, whose Balanced tile's block along the axis is the grain.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        template<typename T>
        [[nodiscard]] SushiRuntime::NodeSplit product_split_of(const ProductSplitShape& shape)
        {
            constexpr GemmTileTraits tile = gemm_tile_traits_of<T, GemmTileRole::Balanced>();
            const ProductSplitAxis axis = product_split_axis(shape.m, shape.n);
            const bool rows = axis == ProductSplitAxis::Rows;
            const std::int64_t other = rows ? shape.n : shape.m;

            SushiRuntime::NodeSplit split;
            split.axis = static_cast<std::uint32_t>(axis);
            split.extent = static_cast<std::uint64_t>(rows ? shape.m : shape.n);
            split.grain = static_cast<std::uint64_t>(rows ? tile.block_m : tile.block_n);

            const SushiRuntime::OperandMap c_part = rows ? Launch::rows_map(shape.c, shape.n)
                                                         : Launch::columns_map(shape.c, shape.m);
            if (rows)
            {
                split.reads.push_back(Launch::rows_map(shape.a, shape.k));
                split.reads.push_back(Launch::whole_map(shape.b, shape.k, shape.n));
            }
            else
            {
                split.reads.push_back(Launch::whole_map(shape.a, shape.m, shape.k));
                split.reads.push_back(Launch::columns_map(shape.b, shape.k));
            }
            if (shape.reads_c)
                split.reads.push_back(c_part);
            split.writes.push_back(c_part);

            // One unit of the axis is a line of C: other dot products of depth k.
            const std::uint64_t unit_operations = 2 * static_cast<std::uint64_t>(shape.k) *
                                                  static_cast<std::uint64_t>(other);
            const std::uint64_t unit_elements = static_cast<std::uint64_t>(shape.k) +
                                                static_cast<std::uint64_t>(other) * (shape.reads_c ? 2 : 1);
            const std::uint64_t whole_elements = static_cast<std::uint64_t>(shape.k) *
                                                 static_cast<std::uint64_t>(other);
            split.cost.operations.linear = unit_operations;
            split.cost.bytes.linear = unit_elements * sizeof(T);
            split.cost.bytes.fixed = whole_elements * sizeof(T);
            return split;
        }

        /**
         * @brief Holds what the batch split of a product reads: each operand placed as for one
         *        matrix, and the elements between two of its matrices, 0 for one every matrix shares.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        struct BatchedProductSplitShape
        {
            ProductSplitShape product;       /**< One matrix of the product. */
            std::int64_t batch = 0;          /**< Matrices in the batch. */
            std::int64_t stride_a = 0;       /**< Elements between two matrices of A. */
            std::int64_t stride_b = 0;       /**< Elements between two matrices of B. */
            std::int64_t stride_c = 0;       /**< Elements between two matrices of C. */
        };

        namespace Detail
        {
            /** @brief Returns the elements one matrix of rows x columns spans from its first element. */
            [[nodiscard]] constexpr std::int64_t matrix_span(const Launch::MatrixPlace& place,
                                                             std::int64_t rows, std::int64_t columns) noexcept
            {
                const std::int64_t lines = place.rows_are_lines ? rows : columns;
                const std::int64_t length = place.rows_are_lines ? columns : rows;
                return lines <= 0 || length <= 0 ? 0 : (lines - 1) * place.leading_dimension + length;
            }

            /**
             * @brief Returns the map of the matrices [begin, end) of an operand whose matrices
             *        step by stride elements, or the first matrix whole when every part shares it.
             */
            [[nodiscard]] inline SushiRuntime::OperandMap batch_map(const Launch::MatrixPlace& place,
                                                                    std::int64_t rows, std::int64_t columns,
                                                                    std::int64_t stride) noexcept
            {
                if (stride == 0)
                    return Launch::whole_map(place, rows, columns);
                const std::uint64_t span = static_cast<std::uint64_t>(matrix_span(place, rows, columns));
                return {place.operand, {SushiRuntime::WindowedBandMap{place.byte_offset,
                                                                      static_cast<std::uint64_t>(stride) * place.element_bytes,
                                                                      span * place.element_bytes}}};
            }
        } // namespace Detail

        /**
         * @brief Returns the split of a batched product along its batch: a part computes whole
         *        matrices [begin, end), the grain is one matrix, and the caller names the operation.
         * @pre shape.stride_c covers one matrix of C, so two parts write disjoint matrices.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        template<typename T>
        [[nodiscard]] SushiRuntime::NodeSplit batched_product_split_of(const BatchedProductSplitShape& shape)
        {
            const ProductSplitShape& one = shape.product;
            SushiRuntime::NodeSplit split;
            split.axis = static_cast<std::uint32_t>(ProductSplitAxis::Batch);
            split.extent = static_cast<std::uint64_t>(shape.batch);
            split.grain = 1;

            const SushiRuntime::OperandMap c_part = Detail::batch_map(one.c, one.m, one.n, shape.stride_c);
            split.reads.push_back(Detail::batch_map(one.a, one.m, one.k, shape.stride_a));
            split.reads.push_back(Detail::batch_map(one.b, one.k, one.n, shape.stride_b));
            if (one.reads_c)
                split.reads.push_back(c_part);
            split.writes.push_back(c_part);

            // One unit of the axis is one product; an operand every matrix shares moves once.
            const std::uint64_t a_elements = static_cast<std::uint64_t>(one.m * one.k);
            const std::uint64_t b_elements = static_cast<std::uint64_t>(one.k * one.n);
            const std::uint64_t c_elements = static_cast<std::uint64_t>(one.m * one.n) * (one.reads_c ? 2 : 1);
            split.cost.operations.linear = 2 * static_cast<std::uint64_t>(one.m) *
                                           static_cast<std::uint64_t>(one.n) * static_cast<std::uint64_t>(one.k);
            split.cost.bytes.linear = (c_elements + (shape.stride_a != 0 ? a_elements : 0) +
                                       (shape.stride_b != 0 ? b_elements : 0)) * sizeof(T);
            split.cost.bytes.fixed = ((shape.stride_a == 0 ? a_elements : 0) +
                                      (shape.stride_b == 0 ? b_elements : 0)) * sizeof(T);
            return split;
        }
    } // namespace Kernels
} // namespace SushiBLAS
