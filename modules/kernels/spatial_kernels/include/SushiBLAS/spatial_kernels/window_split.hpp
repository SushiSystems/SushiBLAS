/**************************************************************************/
/* window_split.hpp                                                       */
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
 * @file window_split.hpp
 * @brief Declares BatchRange and window_split_of, the split of the window kernel brick: whole batch entries.
 * @author Mustafa Garip
 * @see modules/kernels/spatial_kernels/README.md
 */

#pragma once

#include <cstdint>
#include <vector>

#include <SushiRuntime/machine/node_split.hpp>
#include <SushiRuntime/machine/operand_map.hpp>
#include <SushiRuntime/machine/whole_map.hpp>
#include <SushiRuntime/machine/windowed_band_map.hpp>

#include <SushiBLAS/spatial_kernels/pixel_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Holds the batch entries one launch of the window kernel covers: [first, first + count).
         * @see modules/kernels/spatial_kernels/README.md
         */
        struct BatchRange
        {
            int64_t first = 0; /**< The first batch entry. */
            int64_t count = 0; /**< How many batch entries. */
        };

        /**
         * @brief Holds where an operand indexed by batch lies: its position among the bound
         *        operands, its first byte, its element size, the elements between two entries
         *        and the elements one entry spans from its first.
         * @see modules/kernels/spatial_kernels/README.md
         */
        struct BatchPlace
        {
            std::uint32_t operand = 0;       /**< Position among the operands the task bound. */
            std::uint64_t byte_offset = 0;   /**< Bytes from the allocation's base to entry 0. */
            std::uint64_t element_bytes = 0; /**< Bytes of one element. */
            int64_t entry_stride = 0;        /**< Elements between two batch entries. */
            int64_t entry_elements = 0;      /**< Elements one entry spans, first to last. */
        };

        /**
         * @brief Holds where an operand every part reads whole lies, and the elements it spans.
         * @see modules/kernels/spatial_kernels/README.md
         */
        struct WholePlace
        {
            std::uint32_t operand = 0;       /**< Position among the operands the task bound. */
            std::uint64_t byte_offset = 0;   /**< Bytes from the allocation's base to its first element. */
            std::uint64_t element_bytes = 0; /**< Bytes of one element. */
            int64_t elements = 0;            /**< Elements it spans, first to last. */
        };

        /**
         * @brief Holds what the split of one window operation reads: the batch, the operands
         *        read and written by batch entry, the operands read whole and the work of one entry.
         * @see modules/kernels/spatial_kernels/README.md
         */
        struct WindowSplitShape
        {
            int64_t batch = 0;                     /**< Batch entries. */
            std::vector<BatchPlace> banded_reads;  /**< Operands a part reads for its own entries. */
            std::vector<WholePlace> whole_reads;   /**< Operands every part reads whole. */
            std::vector<BatchPlace> writes;        /**< Operands a part writes for its own entries. */
            std::uint64_t entry_operations = 0;    /**< Arithmetic operations of one entry. */
        };

        /**
         * @brief Returns the elements one entry of an `[N, height, width, channels]` tensor spans,
         *        first to last, or 0 when an extent is not positive.
         * @pre Every stride is at least 0.
         * @see modules/kernels/spatial_kernels/README.md
         */
        [[nodiscard]] constexpr int64_t image_entry_elements(int64_t height, int64_t width,
                                                             int64_t channels,
                                                             const Indexing::Strides& strides) noexcept
        {
            if (height <= 0 || width <= 0 || channels <= 0)
                return 0;
            return (height - 1) * strides.row + (width - 1) * strides.col +
                   (channels - 1) * strides.channel + 1;
        }

        /**
         * @brief Returns the map of a part that holds batch entries [begin, end) of place.
         * @see modules/kernels/spatial_kernels/README.md
         */
        [[nodiscard]] inline SushiRuntime::OperandMap batch_entries_map(const BatchPlace& place) noexcept
        {
            return {place.operand,
                    {SushiRuntime::WindowedBandMap{place.byte_offset,
                                                   static_cast<std::uint64_t>(place.entry_stride) * place.element_bytes,
                                                   static_cast<std::uint64_t>(place.entry_elements) * place.element_bytes}}};
        }

        /**
         * @brief Returns the map of an operand every part reads whole.
         * @see modules/kernels/spatial_kernels/README.md
         */
        [[nodiscard]] inline SushiRuntime::OperandMap whole_place_map(const WholePlace& place) noexcept
        {
            return {place.operand,
                    {SushiRuntime::WholeMap{place.byte_offset +
                                            static_cast<std::uint64_t>(place.elements) * place.element_bytes}}};
        }

        /**
         * @brief Returns the split of a window operation: batch entries, grain 1, no join, the map
         *        of each operand and the cost of one entry; the caller names the operation and its parameters.
         * @pre Each written operand's entry_stride is at least its entry_elements, so parts write disjoint bytes.
         * @see modules/kernels/spatial_kernels/README.md
         */
        [[nodiscard]] inline SushiRuntime::NodeSplit window_split_of(const WindowSplitShape& shape)
        {
            SushiRuntime::NodeSplit split;
            split.axis = 0;
            split.extent = static_cast<std::uint64_t>(shape.batch);
            split.grain = 1;

            std::uint64_t entry_bytes = 0;
            std::uint64_t whole_bytes = 0;
            for (const BatchPlace& place : shape.banded_reads)
            {
                split.reads.push_back(batch_entries_map(place));
                entry_bytes += static_cast<std::uint64_t>(place.entry_elements) * place.element_bytes;
            }
            for (const WholePlace& place : shape.whole_reads)
            {
                split.reads.push_back(whole_place_map(place));
                whole_bytes += static_cast<std::uint64_t>(place.elements) * place.element_bytes;
            }
            for (const BatchPlace& place : shape.writes)
            {
                split.writes.push_back(batch_entries_map(place));
                entry_bytes += static_cast<std::uint64_t>(place.entry_elements) * place.element_bytes;
            }

            split.cost.operations.linear = shape.entry_operations;
            split.cost.bytes.linear = entry_bytes;
            split.cost.bytes.fixed = whole_bytes;
            return split;
        }
    } // namespace Kernels
} // namespace SushiBLAS
