/**************************************************************************/
/* split_maps.hpp                                                         */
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
 * @file split_maps.hpp
 * @brief Declares the range maps a brick's split states for a strided matrix or vector operand.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiRuntime/machine/band_map.hpp>
#include <SushiRuntime/machine/operand_map.hpp>
#include <SushiRuntime/machine/panel_map.hpp>
#include <SushiRuntime/machine/range_map.hpp>
#include <SushiRuntime/machine/whole_map.hpp>
#include <SushiRuntime/machine/windowed_band_map.hpp>

namespace SushiBLAS
{
    namespace Launch
    {
        /**
         * @brief Holds where a matrix operand lies: its position among the bound operands, its
         *        first byte, its element size and how its rows and columns step.
         * @see modules/foundation/launch/README.md
         */
        struct MatrixPlace
        {
            std::uint32_t operand = 0;         /**< Position among the operands the task bound. */
            std::uint64_t byte_offset = 0;     /**< Bytes from the allocation's base to element (0, 0). */
            std::uint64_t element_bytes = 0;   /**< Bytes of one element. */
            std::int64_t leading_dimension = 0; /**< Elements between two lines. */
            bool rows_are_lines = true;        /**< Whether row i starts at i * leading_dimension. */
        };

        /**
         * @brief Returns the map of a part that holds rows [begin, end) of a matrix of columns columns.
         * @see modules/foundation/launch/README.md
         */
        [[nodiscard]] inline SushiRuntime::OperandMap rows_map(const MatrixPlace& place,
                                                               std::int64_t columns) noexcept
        {
            const std::uint64_t line = static_cast<std::uint64_t>(place.leading_dimension) * place.element_bytes;
            const std::uint64_t count = static_cast<std::uint64_t>(columns);
            if (place.rows_are_lines)
                return {place.operand, {SushiRuntime::WindowedBandMap{place.byte_offset, line,
                                                                      count * place.element_bytes}}};
            return {place.operand, {SushiRuntime::PanelMap{place.byte_offset, place.element_bytes, line, count}}};
        }

        /**
         * @brief Returns the map of a part that holds columns [begin, end) of a matrix of rows rows.
         * @see modules/foundation/launch/README.md
         */
        [[nodiscard]] inline SushiRuntime::OperandMap columns_map(const MatrixPlace& place,
                                                                  std::int64_t rows) noexcept
        {
            MatrixPlace turned = place;
            turned.rows_are_lines = !place.rows_are_lines;
            return rows_map(turned, rows);
        }

        /**
         * @brief Returns the map of an operand every part reads whole: rows x columns elements.
         * @see modules/foundation/launch/README.md
         */
        [[nodiscard]] inline SushiRuntime::OperandMap whole_map(const MatrixPlace& place, std::int64_t rows,
                                                                std::int64_t columns) noexcept
        {
            const std::int64_t lines = place.rows_are_lines ? rows : columns;
            const std::int64_t length = place.rows_are_lines ? columns : rows;
            const std::uint64_t span = lines <= 0 || length <= 0
                                           ? 0
                                           : static_cast<std::uint64_t>((lines - 1) * place.leading_dimension + length);
            return {place.operand, {SushiRuntime::WholeMap{place.byte_offset + span * place.element_bytes}}};
        }

        /**
         * @brief Returns the map of a part that holds elements [begin, end) of a vector whose
         *        elements step by increment elements.
         * @pre increment > 0.
         * @see modules/foundation/launch/README.md
         */
        [[nodiscard]] inline SushiRuntime::OperandMap elements_map(std::uint32_t operand,
                                                                   std::uint64_t byte_offset,
                                                                   std::uint64_t element_bytes,
                                                                   std::int64_t increment) noexcept
        {
            if (increment == 1)
                return {operand, {SushiRuntime::BandMap{byte_offset, element_bytes}}};
            return {operand, {SushiRuntime::WindowedBandMap{byte_offset,
                                                            static_cast<std::uint64_t>(increment) * element_bytes,
                                                            element_bytes}}};
        }
    } // namespace Launch
} // namespace SushiBLAS
