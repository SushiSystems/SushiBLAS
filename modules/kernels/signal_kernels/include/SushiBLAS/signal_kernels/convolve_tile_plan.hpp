/**************************************************************************/
/* convolve_tile_plan.hpp                                                 */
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
 * @file convolve_tile_plan.hpp
 * @brief Declares the tile of the one-dimensional convolution that stages its inputs locally.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/SOLVERS_AND_SIGNAL.md
 */

#pragma once

#include <cstddef>
#include <cstdint>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace Indexing
        {
            /** @brief Holds the neighbouring outputs one work-item of a tile computes. */
            inline constexpr std::int64_t K_CONVOLVE_TILE_OUTPUTS = 8;

            /** @brief Holds the widest work-group a tile is given. */
            inline constexpr std::size_t K_CONVOLVE_TILE_GROUP = 256;

            /**
             * @brief Returns where staged input @p i sits in local memory: one gap after every
             *        K_CONVOLVE_TILE_OUTPUTS inputs, so items K_CONVOLVE_TILE_OUTPUTS apart
             *        read different banks.
             */
            template<typename Index>
            [[nodiscard]] constexpr Index convolve_tile_slot(Index i) noexcept
            {
                return i + i / static_cast<Index>(K_CONVOLVE_TILE_OUTPUTS);
            }

            /** @brief Returns the outputs of a tile of @p group work-items. */
            [[nodiscard]] constexpr std::int64_t convolve_tile_outputs(std::size_t group) noexcept
            {
                return static_cast<std::int64_t>(group) * K_CONVOLVE_TILE_OUTPUTS;
            }

            /** @brief Returns the inputs a tile of @p group items stages with @p tap_count taps. */
            [[nodiscard]] constexpr std::int64_t convolve_tile_inputs(
                std::size_t group, std::int64_t tap_count) noexcept
            {
                return convolve_tile_outputs(group) + tap_count - 1;
            }

            /** @brief Returns the local slots that hold a tile's staged inputs. */
            [[nodiscard]] constexpr std::int64_t convolve_tile_slots(
                std::size_t group, std::int64_t tap_count) noexcept
            {
                return convolve_tile_slot(convolve_tile_inputs(group, tap_count) - 1) + 1;
            }

            /** @brief Returns the local bytes of a tile: its staged inputs and the taps. */
            [[nodiscard]] constexpr std::size_t convolve_tile_local_bytes(
                std::size_t group, std::int64_t tap_count, std::size_t element_bytes) noexcept
            {
                return static_cast<std::size_t>(convolve_tile_slots(group, tap_count) + tap_count) *
                       element_bytes;
            }
        } // namespace Indexing
    } // namespace Kernels
} // namespace SushiBLAS
