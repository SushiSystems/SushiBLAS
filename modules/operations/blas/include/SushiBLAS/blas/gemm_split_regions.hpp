/**************************************************************************/
/* gemm_split_regions.hpp                                                 */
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
 * @file gemm_split_regions.hpp
 * @brief Declares gemm_split_shape, how the operands of a GEMM lie for the split of the product brick.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/launch/split_maps.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_split.hpp>

#include <SushiBLAS/blas/gemm_bindings.hpp>
#include <SushiBLAS/blas/shape_check.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        /**
         * @brief Returns where op(A), op(B) and C of a GEMM lie, as the product brick's split reads them.
         * @param reads_c Whether the GEMM reads C, which it does when beta is not zero.
         * @see modules/operations/blas/README.md
         */
        [[nodiscard]] inline Kernels::ProductSplitShape
        gemm_split_shape(const GemmGeometry& geometry, Core::Layout layout, Core::Transpose trans_a,
                         Core::Transpose trans_b, bool reads_c, std::size_t element_bytes,
                         const GemmBindings& bindings) noexcept
        {
            const bool row_major = layout == Core::Layout::RowMajor;
            const auto place = [element_bytes](const OperandBinding& binding, int64_t leading_dimension,
                                               bool rows_are_lines)
            {
                return Launch::MatrixPlace{static_cast<std::uint32_t>(binding.slot),
                                           static_cast<std::uint64_t>(binding.byte_offset),
                                           static_cast<std::uint64_t>(element_bytes), leading_dimension,
                                           rows_are_lines};
            };

            Kernels::ProductSplitShape shape;
            shape.m = geometry.m;
            shape.n = geometry.n;
            shape.k = geometry.k;
            // A row of op(X) steps by the leading dimension in a row major X read as it is, or a column major X transposed.
            shape.a = place(bindings.a, geometry.a.leading_dimension, row_major != Core::is_transposed(trans_a));
            shape.b = place(bindings.b, geometry.b.leading_dimension, row_major != Core::is_transposed(trans_b));
            shape.c = place(bindings.c, geometry.c.leading_dimension, row_major);
            shape.reads_c = reads_c;
            return shape;
        }
    } // namespace Dispatch
} // namespace SushiBLAS
