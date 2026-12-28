/**************************************************************************/
/* test_column_major_product.cpp                                          */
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
 * @file test_column_major_product.cpp
 * @brief Tests that the column-major form of a product computes the product it was made from.
 * @author Mustafa Garip
 * @see tests/applications/benchmarks/cublas/README.md
 */

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>

#include <column_major_product.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        using CublasReference::ColumnMajorProduct;
        using CublasReference::Product;

        /** @brief Holds a layout and the way each operand is read. */
        struct ProductReading
        {
            Core::Layout layout;  /**< The layout of all three matrices. */
            Core::Transpose op_a; /**< How A is read. */
            Core::Transpose op_b; /**< How B is read. */
        };

        /** @brief Returns @p count values that all differ, the first of them @p first. */
        [[nodiscard]] std::vector<std::int64_t> distinct_values(std::int64_t count,
                                                                std::int64_t first)
        {
            std::vector<std::int64_t> values(static_cast<std::size_t>(count));
            std::iota(values.begin(), values.end(), first);
            return values;
        }

        /** @brief Returns op(X)(row, column) of a matrix whose lines are @p stride apart. */
        [[nodiscard]] std::int64_t element(const std::vector<std::int64_t>& matrix,
                                           Core::Layout layout, Core::Transpose op,
                                           std::int64_t stride, std::int64_t row,
                                           std::int64_t column)
        {
            const bool lines_are_rows =
                (layout == Core::Layout::RowMajor) != Core::is_transposed(op);
            const std::int64_t line = lines_are_rows ? row : column;
            const std::int64_t within = lines_are_rows ? column : row;
            return matrix[static_cast<std::size_t>(line * stride + within)];
        }

        /** @brief Multiplies the stated product by its definition, its matrices contiguous. */
        [[nodiscard]] std::vector<std::int64_t>
        multiply_as_stated(const Product& stated, Core::Layout layout,
                           const std::vector<std::int64_t>& a, const std::vector<std::int64_t>& b)
        {
            const bool by_rows = layout == Core::Layout::RowMajor;
            const std::int64_t stride_a =
                by_rows != Core::is_transposed(stated.op_a) ? stated.k : stated.m;
            const std::int64_t stride_b =
                by_rows != Core::is_transposed(stated.op_b) ? stated.n : stated.k;
            std::vector<std::int64_t> c(static_cast<std::size_t>(stated.m * stated.n), 0);
            for (std::int64_t i = 0; i < stated.m; ++i)
                for (std::int64_t j = 0; j < stated.n; ++j)
                    for (std::int64_t l = 0; l < stated.k; ++l)
                        c[static_cast<std::size_t>(by_rows ? i * stated.n + j
                                                           : j * stated.m + i)] +=
                            element(a, layout, stated.op_a, stride_a, i, l) *
                            element(b, layout, stated.op_b, stride_b, l, j);
            return c;
        }

        /** @brief Multiplies as a column-major library does, by the strides the form gives. */
        [[nodiscard]] std::vector<std::int64_t>
        multiply_by_columns(const ColumnMajorProduct& form, const std::vector<std::int64_t>& a,
                            const std::vector<std::int64_t>& b)
        {
            constexpr Core::Layout K_COLUMNS = Core::Layout::ColumnMajor;
            const Product& asked = form.product;
            const std::vector<std::int64_t>& first = form.swaps_operands ? b : a;
            const std::vector<std::int64_t>& second = form.swaps_operands ? a : b;
            std::vector<std::int64_t> c(static_cast<std::size_t>(form.ldc * asked.n), 0);
            for (std::int64_t i = 0; i < asked.m; ++i)
                for (std::int64_t j = 0; j < asked.n; ++j)
                    for (std::int64_t l = 0; l < asked.k; ++l)
                        c[static_cast<std::size_t>(j * form.ldc + i)] +=
                            element(first, K_COLUMNS, asked.op_a, form.lda, i, l) *
                            element(second, K_COLUMNS, asked.op_b, form.ldb, l, j);
            return c;
        }

        /** @brief Forms a 2 x 3 x 4 product in one layout and one reading at a time. */
        class Small_ColumnMajorProduct : public ::testing::TestWithParam<ProductReading>
        {

        };

        TEST_P(Small_ColumnMajorProduct, TheFormWritesTheResultOfTheStatedProduct)
        {
            const ProductReading& reading = GetParam();
            const Product stated{reading.op_a, reading.op_b, 2, 3, 4};
            const std::vector<std::int64_t> a = distinct_values(stated.m * stated.k, 1);
            const std::vector<std::int64_t> b = distinct_values(stated.k * stated.n, 101);

            const ColumnMajorProduct form = ColumnMajorProduct::of(stated, reading.layout);

            EXPECT_EQ(multiply_by_columns(form, a, b),
                      multiply_as_stated(stated, reading.layout, a, b));
        }

        INSTANTIATE_TEST_SUITE_P(
            Readings, Small_ColumnMajorProduct,
            ::testing::Values(
                ProductReading{Core::Layout::ColumnMajor, Core::Transpose::NoTrans,
                               Core::Transpose::NoTrans},
                ProductReading{Core::Layout::ColumnMajor, Core::Transpose::Trans,
                               Core::Transpose::NoTrans},
                ProductReading{Core::Layout::ColumnMajor, Core::Transpose::NoTrans,
                               Core::Transpose::Trans},
                ProductReading{Core::Layout::RowMajor, Core::Transpose::NoTrans,
                               Core::Transpose::NoTrans},
                ProductReading{Core::Layout::RowMajor, Core::Transpose::Trans,
                               Core::Transpose::NoTrans},
                ProductReading{Core::Layout::RowMajor, Core::Transpose::NoTrans,
                               Core::Transpose::Trans},
                ProductReading{Core::Layout::RowMajor, Core::Transpose::Trans,
                               Core::Transpose::Trans}));
    } // namespace Test
} // namespace SushiBLAS
