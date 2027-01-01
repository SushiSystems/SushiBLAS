/**************************************************************************/
/* matrix_block_task.hpp                                                  */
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
 * @file matrix_block_task.hpp
 * @brief Declares the block of a HALF product one work-group sums on the matrix units.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /** @brief Names the source of one 16-byte load and how much of it is read. */
                struct MatrixChunkSource
                {
                    const sycl::half* data; /**< An address inside the operand. */
                    std::uint32_t bytes;    /**< Bytes to read; the rest of the load is zero. */
                };

                /**
                 * @brief Holds the part of one operand a block reads, addressed as (e, k): e along
                 *        the edge of the block the operand spans, k along the summed extent.
                 * @tparam Access As GatheredOperandTraits takes it; its rows are edge elements.
                 */
                template<typename Access>
                struct MatrixOperandOf
                {
                    const sycl::half* data; /**< The first element of the batch entry. */
                    Access access;          /**< Rows are edge elements, columns K-steps. */
                    int64_t edge0;          /**< The first edge element of the block. */
                    int64_t edge_end;       /**< The edge extent of the operand. */

                    /** @brief Returns the load of @p bytes from (e, k) on, none in the padding. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE MatrixChunkSource chunk(
                        int64_t e, int64_t k, std::uint32_t bytes) const noexcept
                    {
                        const int64_t offset = bytes > 0 ? access.offset(e, k) : int64_t{-1};
                        return offset < 0 ? MatrixChunkSource{data, 0}
                                          : MatrixChunkSource{data + offset, bytes};
                    }
                };

                /** @brief Holds the part of one strided operand a block reads. */
                template<>
                struct MatrixOperandOf<OperandAccess>
                {
                    const sycl::half* data; /**< The first element of the batch entry. */
                    OperandAccess access;   /**< Rows are edge elements, columns K-steps. */
                    int64_t edge0;          /**< The first edge element of the block. */
                    int64_t edge_end;       /**< The edge extent of the operand. */

                    /** @brief Returns the address of element (e, k). */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE const sycl::half* at(int64_t e,
                                                                              int64_t k) const
                        noexcept
                    {
                        return data + access.index(e, k);
                    }

                    /** @brief Returns the load of @p bytes from (e, k) on. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE MatrixChunkSource chunk(
                        int64_t e, int64_t k, std::uint32_t bytes) const noexcept
                    {
                        return MatrixChunkSource{bytes > 0 ? at(e, k) : data, bytes};
                    }
                };

                /** @brief Names a strided operand, which every policy reads. */
                using MatrixOperand = MatrixOperandOf<OperandAccess>;

                /** @brief Holds the two operands and the K-steps of one work-group's block. */
                template<typename AccessA, typename AccessB>
                struct MatrixBlockTaskOf
                {
                    MatrixOperandOf<AccessA> a; /**< op(A), whose edge is M. */
                    MatrixOperandOf<AccessB> b; /**< op(B) transposed, whose edge is N. */
                    Indexing::DepthRange depth; /**< The K-steps to sum. */
                };

                /** @brief Names the task of two strided operands, which every policy sums. */
                using MatrixBlockTask = MatrixBlockTaskOf<OperandAccess, OperandAccess>;
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
