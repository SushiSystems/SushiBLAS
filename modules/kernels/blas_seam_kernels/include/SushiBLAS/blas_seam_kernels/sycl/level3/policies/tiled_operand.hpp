/**************************************************************************/
/* tiled_operand.hpp                                                      */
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
 * @file tiled_operand.hpp
 * @brief Declares one operand of a SIMT tile kernel, addressed as (edge, k).
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/launch/force_inline.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /** @brief Names how a stage moves its share of a tile into local memory. */
                enum class StageTransfer : std::uint8_t
                {
                    Registers, /**< load holds the share in registers and store writes it. */
                    AsyncCopy, /**< load starts copies the kernel commits and waits for. */
                    Blocking   /**< load reads the share and writes it before it returns. */
                };

                /**
                 * @brief Holds the part of one operand a block reads: edge elements from edge0 on,
                 *        zeros past edge_end and past depth_end.
                 * @tparam ElementT Elements of the operand; @tparam AccessT How one is addressed.
                 */
                template<typename ElementT, typename AccessT>
                struct TiledOperandBlock
                {
                    const ElementT* data; /**< The first element of the batch entry. */
                    AccessT access;       /**< Rows are edge elements, columns K-steps. */
                    int64_t edge0;        /**< The first edge element of the block. */
                    int64_t edge_end;     /**< The edge extent of the operand. */
                    int64_t depth_end;    /**< The K-step after the last one. */
                    int width;            /**< Elements one load of a run reads. */
                };

                /**
                 * @brief Holds one operand of a launch: op(A), or op(B) transposed, so that both
                 *        are read as (edge, k).
                 */
                template<typename ElementT, typename AccessT>
                struct TiledOperand
                {
                    using Element = ElementT;                          /**< An element. */
                    using Access = AccessT;                            /**< The access brick. */
                    using Block = TiledOperandBlock<ElementT, AccessT>; /**< What a stage reads. */

                    const ElementT* data; /**< The first element of the operand. */
                    AccessT access;       /**< Rows are edge elements, columns K-steps. */
                    int64_t stride;       /**< Elements between two batch entries. */
                    int width;            /**< Elements one load of a run reads. */

                    /** @brief Returns the part of entry @p batch a block at @p edge0 reads. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE Block block(
                        int64_t batch, int64_t edge0, int64_t edge_end, int64_t depth_end) const
                        noexcept
                    {
                        return Block{data + batch * stride, access, edge0, edge_end, depth_end,
                                     width};
                    }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
