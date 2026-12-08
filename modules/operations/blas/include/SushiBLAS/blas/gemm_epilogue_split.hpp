/**************************************************************************/
/* gemm_epilogue_split.hpp                                                */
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
 * @file gemm_epilogue_split.hpp
 * @brief Declares what a GEMM epilogue states about each tensor it is handed, and the map of
 *        each tensor in one part of a split GEMM.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <SushiRuntime/machine/operand_map.hpp>
#include <SushiRuntime/machine/whole_map.hpp>

#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/launch/split_maps.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_split.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        /**
         * @brief Holds what an epilogue states about one tensor it is handed: whether it writes
         *        it and, for a write, whether it writes element (row, col) of C at
         *        row * row_stride + col * column_stride elements from the tensor's first element.
         * @see modules/operations/blas/README.md
         */
        struct EpilogueOperandSplit
        {
            bool written = false;          /**< Whether the functor writes the tensor. */
            bool placed = false;           /**< Whether a write is declared at the element's own (row, col). */
            std::int64_t row_stride = 0;   /**< Elements between rows of a placed write. */
            std::int64_t column_stride = 0; /**< Elements between columns of a placed write. */
            std::int64_t element_span = 0; /**< Elements from the tensor's first element to past its last. */
        };

        /**
         * @brief Holds the tensors an epilogue is handed, as a split reads them: what it states
         *        about each and where each sits in the bound operands, in declaration order.
         * @see modules/operations/blas/README.md
         */
        struct GemmEpilogueSplit
        {
            std::vector<EpilogueOperandSplit> operands; /**< What the epilogue states about each tensor. */
            std::vector<OperandBinding> bindings;       /**< Where each tensor sits in the bound operands. */
        };

        /**
         * @brief Holds the maps of the epilogue's tensors in one part and the bytes they move.
         * @see modules/operations/blas/README.md
         */
        struct EpilogueSplitMaps
        {
            std::vector<SushiRuntime::OperandMap> reads;  /**< Each read tensor, whole. */
            std::vector<SushiRuntime::OperandMap> writes; /**< Each placed write, the band of the part. */
            std::uint64_t whole_bytes = 0;                /**< Bytes every part reads whole. */
            std::uint64_t unit_bytes = 0;                 /**< Bytes a part writes per unit of the axis. */
        };

        namespace Detail
        {
            /**
             * @brief Returns where a placed write lies as a matrix, or nothing when neither of its
             *        strides is one element, which no line map describes.
             */
            [[nodiscard]] inline std::optional<Launch::MatrixPlace>
            placed_write_of(const EpilogueOperandSplit& operand, const OperandBinding& binding,
                            std::size_t element_bytes) noexcept
            {
                const bool rows_are_lines = operand.column_stride == 1;
                const std::int64_t leading_dimension = rows_are_lines ? operand.row_stride : operand.column_stride;
                if (!rows_are_lines && operand.row_stride != 1)
                    return std::nullopt;
                if (leading_dimension <= 0)
                    return std::nullopt;
                return Launch::MatrixPlace{static_cast<std::uint32_t>(binding.slot),
                                           static_cast<std::uint64_t>(binding.byte_offset),
                                           static_cast<std::uint64_t>(element_bytes), leading_dimension,
                                           rows_are_lines};
            }
        } // namespace Detail

        /**
         * @brief Returns the maps of an epilogue's tensors in a part of a split along axis of an
         *        m x n C, or nothing when a write is not placed, is placed with no unit stride, or
         *        the split is along the batch, where every entry writes the same elements.
         * @see modules/operations/blas/README.md
         */
        [[nodiscard]] inline std::optional<EpilogueSplitMaps>
        epilogue_split_maps(const GemmEpilogueSplit& epilogue, Kernels::ProductSplitAxis axis,
                            std::int64_t m, std::int64_t n, std::size_t element_bytes)
        {
            EpilogueSplitMaps maps;
            for (std::size_t k = 0; k < epilogue.operands.size(); ++k)
            {
                const EpilogueOperandSplit& operand = epilogue.operands[k];
                const OperandBinding& binding = epilogue.bindings.at(k);
                if (!operand.written)
                {
                    const std::uint64_t bytes = static_cast<std::uint64_t>(binding.byte_offset) +
                                                static_cast<std::uint64_t>(operand.element_span) * element_bytes;
                    maps.reads.push_back({static_cast<std::uint32_t>(binding.slot), {SushiRuntime::WholeMap{bytes}}});
                    maps.whole_bytes += static_cast<std::uint64_t>(operand.element_span) * element_bytes;
                    continue;
                }
                if (!operand.placed || axis == Kernels::ProductSplitAxis::Batch)
                    return std::nullopt;
                const std::optional<Launch::MatrixPlace> place = Detail::placed_write_of(operand, binding, element_bytes);
                if (!place)
                    return std::nullopt;
                const bool rows = axis == Kernels::ProductSplitAxis::Rows;
                maps.writes.push_back(rows ? Launch::rows_map(*place, n) : Launch::columns_map(*place, m));
                maps.unit_bytes += static_cast<std::uint64_t>(rows ? n : m) * element_bytes;
            }
            return maps;
        }
    } // namespace Dispatch
} // namespace SushiBLAS
