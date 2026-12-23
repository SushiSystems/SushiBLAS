/**************************************************************************/
/* stream_k_plan.hpp                                                      */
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
 * @file stream_k_plan.hpp
 * @brief Declares plan_stream_k, which decides whether a product runs as one stream-K launch.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/GEMM_DECOMPOSITION.md
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/group_tickets.hpp>

#include <SushiBLAS/blas_seam_kernels/extent_index.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/stream_k_schedule.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /** @brief Holds the workers one compute unit holds: one group of the 256-item fast tile. */
        inline constexpr int64_t K_STREAM_K_GROUPS_PER_UNIT = 1;

        /** @brief Holds the fraction, 1 / K_STREAM_K_IDLE_PARTS, of idle slots sharing removes. */
        inline constexpr int64_t K_STREAM_K_IDLE_PARTS = 6;

        /** @brief Holds the fewest K tiles a worker sums for the sharing to pay. */
        inline constexpr int64_t K_STREAM_K_MIN_SHARE = 8;

        /** @brief Holds the alignment of the ticket cells behind the partial tiles, in bytes. */
        inline constexpr std::size_t K_STREAM_K_CELL_ALIGNMENT = 16;

        /**
         * @brief Holds how a product runs as one stream-K launch: the tile its workers run, the
         *        most workers it takes, and the scratch of their partial tiles and ticket cells.
         * @see docs/design/PUBLIC_SEAM/GEMM_DECOMPOSITION.md
         */
        struct StreamKPlan
        {
            int64_t workers = 0;                      /**< Most workers; 0 when it does not run. */
            GemmTileRole role = GemmTileRole::Large;  /**< The tile every worker runs. */
            std::size_t tile_bytes = 0;               /**< Bytes of one partial tile. */
            std::size_t scratch_bytes = 0;            /**< Partial tiles, then ticket cells. */

            /** @brief Returns whether the product runs as a stream-K launch. */
            [[nodiscard]] constexpr bool runs() const noexcept
            {
                return workers > 0;
            }

            /** @brief Returns where the ticket cells start in the scratch, in bytes. */
            [[nodiscard]] constexpr std::size_t cells_offset() const noexcept
            {
                const std::size_t partials = static_cast<std::size_t>(workers) * tile_bytes;
                return (partials + K_STREAM_K_CELL_ALIGNMENT - 1) / K_STREAM_K_CELL_ALIGNMENT *
                       K_STREAM_K_CELL_ALIGNMENT;
            }
        };

        /** @brief Returns whether the fast FLOAT32 kernel runs the shape @p role gives T. */
        template<typename T>
        [[nodiscard]] bool stages_fast_float_tile(GemmTileRole role) noexcept
        {
            return visit_gemm_tile<T>(role, [](auto tile)
            {
                return decltype(tile)::Shape::K_FAST_FLOAT;
            });
        }

        /**
         * @brief Returns whether sharing pays for @p tiles tiles of @p k_tiles K tiles on
         *        @p workers workers: whole tiles would leave more than 1 / K_STREAM_K_IDLE_PARTS
         *        of their slots idle, and every worker sums K_STREAM_K_MIN_SHARE K tiles.
         */
        [[nodiscard]] constexpr bool stream_k_pays(int64_t tiles, int64_t k_tiles,
                                                   int64_t workers) noexcept
        {
            if (tiles <= 0 || k_tiles <= 0 || workers <= 0)
                return false;
            const int64_t slots = Indexing::ceil_div(tiles, workers) * workers;
            const StreamKSchedule schedule = make_stream_k_schedule(tiles, k_tiles, workers);
            return (slots - tiles) * K_STREAM_K_IDLE_PARTS > slots &&
                   schedule.shared_iterations() >= K_STREAM_K_MIN_SHARE * schedule.workers;
        }

        /**
         * @brief Returns the stream-K plan of an m x n x k product of @p batch entries cut in
         *        blocks of @p shape: none without device-scope atomics or dedicated local
         *        memory, or where stream_k_pays does not hold for the device's workers.
         * @param partial_bytes Bytes of one partial element, Accumulator<T>.
         * @see docs/design/PUBLIC_SEAM/GEMM_DECOMPOSITION.md
         */
        [[nodiscard]] inline StreamKPlan plan_stream_k(const Device::Profile& profile, int64_t m,
                                                       int64_t n, int64_t k, int64_t batch,
                                                       const GemmTileTraits& shape,
                                                       std::size_t partial_bytes) noexcept
        {
            if (!profile.supports_device_scope_fold || !profile.has_dedicated_local_memory ||
                m <= 0 || n <= 0 || k <= 0 || batch <= 0)
                return StreamKPlan{};
            const int64_t workers =
                static_cast<int64_t>(profile.compute_units) * K_STREAM_K_GROUPS_PER_UNIT;
            const int64_t tiles = Indexing::ceil_div(m, shape.block_m) *
                                  Indexing::ceil_div(n, shape.block_n) * batch;
            const int64_t k_tiles = Indexing::ceil_div(k, shape.tile_k);
            if (!stream_k_pays(tiles, k_tiles, workers))
                return StreamKPlan{};
            StreamKPlan plan;
            plan.workers = workers;
            plan.role = shape.role;
            plan.tile_bytes =
                static_cast<std::size_t>(shape.block_m * shape.block_n) * partial_bytes;
            plan.scratch_bytes = plan.cells_offset() +
                                 Launch::group_ticket_bytes(static_cast<std::size_t>(workers));
            return plan;
        }

        /**
         * @brief Returns whether @p scratch of @p bytes holds the partial tiles and the ticket
         *        cells of @p plan, aligned for both.
         */
        [[nodiscard]] inline bool stream_k_is_ready(const StreamKPlan& plan, const void* scratch,
                                                    std::size_t bytes) noexcept
        {
            return plan.runs() && scratch != nullptr && bytes >= plan.scratch_bytes &&
                   reinterpret_cast<std::uintptr_t>(scratch) % K_STREAM_K_CELL_ALIGNMENT == 0;
        }
    } // namespace Kernels
} // namespace SushiBLAS
