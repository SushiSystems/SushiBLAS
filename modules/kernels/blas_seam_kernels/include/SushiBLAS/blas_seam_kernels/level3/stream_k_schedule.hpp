/**************************************************************************/
/* stream_k_schedule.hpp                                                  */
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
 * @file stream_k_schedule.hpp
 * @brief Declares StreamKSchedule, how a stream-K launch shares a product among its workers.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/GEMM_DECOMPOSITION.md
 */

#pragma once

#include <cstdint>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Holds one piece of a worker's shared range: a tile and the K tiles of it the
         *        worker sums, and whether the worker holds the tile's first or last K tile.
         */
        struct StreamKSegment
        {
            int64_t tile = 0;     /**< The output tile. */
            int64_t begin = 0;    /**< First K tile of the tile summed. */
            int64_t end = 0;      /**< One past the last K tile summed. */
            bool starts = false;  /**< Holds K tile 0: the worker finishes the tile. */
            bool ends = false;    /**< Holds the tile's last K tile. */
        };

        /**
         * @brief Holds how a stream-K launch shares a product: the first shared_tiles tiles are
         *        cut into K tiles and dealt out in equal ranges, worker w taking
         *        [w * S / workers, (w + 1) * S / workers) of the S shared K tiles; the tiles after
         *        them run whole, worker w taking every workers-th from shared_tiles + w.
         * @see docs/design/PUBLIC_SEAM/GEMM_DECOMPOSITION.md
         */
        struct StreamKSchedule
        {
            int64_t workers = 0;      /**< Workers, one resident group each. */
            int64_t tiles = 0;        /**< Output tiles of every batch entry. */
            int64_t k_tiles = 0;      /**< K tiles of one output tile. */
            int64_t shared_tiles = 0; /**< Tiles shared by K tile; the rest run whole. */

            /** @brief Returns whether the schedule has a worker. */
            [[nodiscard]] constexpr bool runs() const noexcept
            {
                return workers > 0;
            }

            /** @brief Returns the K tiles the shared tiles hold. */
            [[nodiscard]] constexpr int64_t shared_iterations() const noexcept
            {
                return shared_tiles * k_tiles;
            }

            /** @brief Returns the first shared K tile of worker @p w; workers gives the end. */
            [[nodiscard]] constexpr int64_t first_iteration(int64_t w) const noexcept
            {
                return w * shared_iterations() / workers;
            }

            /** @brief Returns the segment of the shared range that starts at @p iteration. */
            [[nodiscard]] constexpr StreamKSegment segment_at(int64_t iteration,
                                                              int64_t range_end) const noexcept
            {
                const int64_t tile = iteration / k_tiles;
                const int64_t tile_first = tile * k_tiles;
                const int64_t tile_end = tile_first + k_tiles;
                const int64_t stop = range_end < tile_end ? range_end : tile_end;
                return StreamKSegment{tile, iteration - tile_first, stop - tile_first,
                                      iteration == tile_first, range_end >= tile_end};
            }

            /** @brief Returns the whole tiles worker @p w runs after its shared range. */
            [[nodiscard]] constexpr int64_t whole_tiles(int64_t w) const noexcept
            {
                const int64_t first = shared_tiles + w;
                return first < tiles ? (tiles - first - 1) / workers + 1 : 0;
            }
        };

        /**
         * @brief Returns the schedule of @p tiles tiles of @p k_tiles K tiles on @p workers
         *        workers: with two or more full waves all but the last full wave run whole, and
         *        that wave and the remainder are shared; no worker gets an empty range.
         * @see docs/design/PUBLIC_SEAM/GEMM_DECOMPOSITION.md
         */
        [[nodiscard]] constexpr StreamKSchedule make_stream_k_schedule(int64_t tiles,
                                                                       int64_t k_tiles,
                                                                       int64_t workers) noexcept
        {
            if (tiles <= 0 || k_tiles <= 0 || workers <= 0)
                return StreamKSchedule{};
            const int64_t waves = tiles / workers;
            const int64_t whole = waves >= 2 ? (waves - 1) * workers : 0;
            const int64_t shared = tiles - whole;
            const int64_t used = shared * k_tiles < workers ? shared * k_tiles : workers;
            return StreamKSchedule{used, tiles, k_tiles, shared};
        }
    } // namespace Kernels
} // namespace SushiBLAS
