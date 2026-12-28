/**************************************************************************/
/* column_major_product.hpp                                               */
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
 * @file column_major_product.hpp
 * @brief Declares ColumnMajorProduct, the column-major form of a product in either layout.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>

namespace SushiBLAS::CublasReference
{
    /** @brief Holds one product C = op(A) op(B) as SushiBLAS's benchmark states it. */
    struct Product
    {
        Core::Transpose op_a = Core::Transpose::NoTrans; /**< How A is read. */
        Core::Transpose op_b = Core::Transpose::NoTrans; /**< How B is read. */
        std::int64_t m = 0;                              /**< Rows of C. */
        std::int64_t n = 0;                              /**< Columns of C. */
        std::int64_t k = 0;                              /**< The summed extent. */
    };

    /**
     * @brief Holds the same product for a library that reads column-major matrices alone.
     *
     * A row-major matrix is the column-major one of its transpose, so a row-major product is
     * C^T = op(B)^T op(A)^T: the operands change places and each keeps its operation.
     */
    struct ColumnMajorProduct
    {
        Product product;             /**< The product to ask for. */
        bool swaps_operands = false; /**< Whether A and B change places. */
        std::int64_t lda = 0;        /**< Distance of the columns of the first operand. */
        std::int64_t ldb = 0;        /**< Distance of the columns of the second operand. */
        std::int64_t ldc = 0;        /**< Distance of the columns of C. */

        /** @brief Returns the column-major form of a product whose matrices are in @p layout. */
        [[nodiscard]] static ColumnMajorProduct of(const Product& stated, Core::Layout layout)
        {
            ColumnMajorProduct result;
            result.product = stated;
            if (layout == Core::Layout::RowMajor)
            {
                result.product = Product{stated.op_b, stated.op_a, stated.n, stated.m, stated.k};
                result.swaps_operands = true;
            }
            const Product& asked = result.product;
            result.lda = Core::is_transposed(asked.op_a) ? asked.k : asked.m;
            result.ldb = Core::is_transposed(asked.op_b) ? asked.n : asked.k;
            result.ldc = asked.m;
            return result;
        }
    };
} // namespace SushiBLAS::CublasReference
