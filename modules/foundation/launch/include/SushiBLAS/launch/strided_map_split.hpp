/**************************************************************************/
/* strided_map_split.hpp                                                  */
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
 * @file strided_map_split.hpp
 * @brief Declares strided_map_split_of, strided_zip_split_of and strided_outer_split_of, the splits of the element map, the in-place zip and the two-dimensional map over its outer index.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include <SushiRuntime/machine/node_split.hpp>

#include <SushiBLAS/launch/split_maps.hpp>

namespace SushiBLAS
{
    namespace Launch
    {
        /**
         * @brief Holds where an operand of a map lies: its position among the bound operands,
         *        its first byte and the elements between two of its elements.
         * @see modules/foundation/launch/README.md
         */
        struct ElementPlace
        {
            std::uint32_t operand = 0;     /**< Position among the operands the task bound. */
            std::uint64_t byte_offset = 0; /**< Bytes from the allocation's base to element 0. */
            std::int64_t increment = 1;    /**< Elements from element i to element i + 1; above zero. */
        };

        /**
         * @brief Returns the split of `out[i] = op(ins[i]...)` over count elements: the elements,
         *        one band per operand stepping by its increment, grain 1, one operation and every
         *        operand's bytes per element.
         * @pre Every increment is above zero.
         * @see modules/foundation/launch/README.md
         */
        template<std::size_t Inputs>
        [[nodiscard]] SushiRuntime::NodeSplit
        strided_map_split_of(std::uint64_t count, std::uint64_t element_bytes, const ElementPlace& out,
                             const std::array<ElementPlace, Inputs>& ins)
        {
            SushiRuntime::NodeSplit split;
            split.axis = 0;
            split.extent = count;
            split.grain = 1;
            for (const ElementPlace& in : ins)
                split.reads.push_back(elements_map(in.operand, in.byte_offset, element_bytes, in.increment));
            split.writes.push_back(elements_map(out.operand, out.byte_offset, element_bytes, out.increment));
            split.cost.operations.linear = 1;
            split.cost.bytes.linear = (Inputs + 1) * element_bytes;
            return split;
        }

        /**
         * @brief Returns the split of `op(operands[i]...)` in place over count elements: the
         *        elements, one band per operand read and written stepping by its increment, grain 1,
         *        one operation and every operand's bytes twice per element.
         * @pre Every increment is above zero.
         * @see modules/foundation/launch/README.md
         */
        template<std::size_t Operands>
        [[nodiscard]] SushiRuntime::NodeSplit
        strided_zip_split_of(std::uint64_t count, std::uint64_t element_bytes,
                             const std::array<ElementPlace, Operands>& operands)
        {
            SushiRuntime::NodeSplit split;
            split.axis = 0;
            split.extent = count;
            split.grain = 1;
            for (const ElementPlace& operand : operands)
            {
                split.reads.push_back(elements_map(operand.operand, operand.byte_offset, element_bytes, operand.increment));
                split.writes.push_back(elements_map(operand.operand, operand.byte_offset, element_bytes, operand.increment));
            }
            split.cost.operations.linear = 1;
            split.cost.bytes.linear = 2 * Operands * element_bytes;
            return split;
        }
        /**
         * @brief Holds where an operand of a two-dimensional map lies along the outer index: its
         *        position among the bound operands, its first byte, the elements of one outer
         *        index's slice and whether every outer index reads that one slice.
         * @see modules/foundation/launch/README.md
         */
        struct SlicePlace
        {
            std::uint32_t operand = 0;         /**< Position among the operands the task bound. */
            std::uint64_t byte_offset = 0;     /**< Bytes from the allocation's base to slice 0. */
            std::uint64_t slice_elements = 0;  /**< Elements of one slice; slices are contiguous and adjacent. */
            bool reused = false;               /**< Whether every outer index reads slice 0, so a part reads it whole. */
        };

        /**
         * @brief Returns the split of `out[o, n] = op(ins...)` over its outer indices: a band of
         *        slices per operand, a reused input whole, grain 1, and per outer index one
         *        operation per element of out's slice and the bytes of each band's slice, plus
         *        each reused slice once per part.
         * @pre out is not reused.
         * @see modules/foundation/launch/README.md
         */
        template<std::size_t Inputs>
        [[nodiscard]] SushiRuntime::NodeSplit
        strided_outer_split_of(std::uint64_t outer, std::uint64_t element_bytes, const SlicePlace& out,
                               const std::array<SlicePlace, Inputs>& ins)
        {
            SushiRuntime::NodeSplit split;
            split.axis = 0;
            split.extent = outer;
            split.grain = 1;
            split.cost.operations.linear = out.slice_elements;
            split.cost.bytes.linear = out.slice_elements * element_bytes;
            for (const SlicePlace& in : ins)
            {
                const std::uint64_t slice_bytes = in.slice_elements * element_bytes;
                if (in.reused)
                {
                    split.reads.push_back({in.operand, {SushiRuntime::WholeMap{in.byte_offset + slice_bytes}}});
                    split.cost.bytes.fixed += slice_bytes;
                }
                else
                {
                    split.reads.push_back({in.operand, {SushiRuntime::BandMap{in.byte_offset, slice_bytes}}});
                    split.cost.bytes.linear += slice_bytes;
                }
            }
            split.writes.push_back({out.operand, {SushiRuntime::BandMap{out.byte_offset,
                                                                       out.slice_elements * element_bytes}}});
            return split;
        }
    } // namespace Launch
} // namespace SushiBLAS
