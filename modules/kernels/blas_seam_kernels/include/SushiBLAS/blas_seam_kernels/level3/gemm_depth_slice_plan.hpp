/**************************************************************************/
/* gemm_depth_slice_plan.hpp                                              */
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
 * @file gemm_depth_slice_plan.hpp
 * @brief Declares the plan that cuts the K extent of an under-filled tiled GEMM into slices.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <type_traits>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_seam_kernels/extent_index.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_choice.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_shape.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /** @brief Holds the work-items per compute unit a depth-sliced launch aims for. */
        inline constexpr int64_t K_SLICE_ITEMS_PER_UNIT = 512;

        /** @brief Holds the fewest K-steps one depth slice sums. */
        inline constexpr int64_t K_MIN_SLICE_DEPTH = 256;

        /** @brief Holds the most slices one tile's depth is cut into. */
        inline constexpr int64_t K_MAX_DEPTH_SLICES = 8;

        /**
         * @brief Holds how a GEMM cuts K into slices and the scratch their partial sums take.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        struct GemmDepthSlicePlan
        {
            int64_t slices = 0;            /**< Slices per batch entry; 0 when not sliced. */
            int64_t depth = 0;             /**< K-steps per slice, the last one cut at k. */
            std::size_t scratch_bytes = 0; /**< Bytes of the partial sums of every slice. */
            GemmTileRole role = GemmTileRole::Balanced; /**< The shape that sums the slices. */
            GemmTilePinStatus pin = GemmTilePinStatus::None; /**< What became of the pin. */
        };

        /** @brief Holds the extents and the device facts a depth-slice plan is drawn from. */
        struct GemmDepthSliceProblem
        {
            int64_t m = 0;                 /**< Rows of C. */
            int64_t n = 0;                 /**< Columns of C. */
            int64_t k = 0;                 /**< The summed extent. */
            int64_t batch = 1;             /**< Matrices of C. */
            int64_t block_m = 1;           /**< Rows of C one work-group owns. */
            int64_t block_n = 1;           /**< Columns of C one work-group owns. */
            int64_t tile_k = 1;            /**< K-steps one work-group stages at a time. */
            int64_t compute_units = 1;     /**< Compute units of the device. */
            int64_t groups_per_unit = 1;   /**< Work-groups one compute unit holds at once. */
            std::size_t element_bytes = 1; /**< Bytes of one element of C. */
            int64_t work_group_items = 128; /**< Work-items of one work-group. */
        };

        /**
         * @brief Returns the slices, 2 to K_MAX_DEPTH_SLICES per tile, that fill the device when
         *        C has fewer tiles than the device has compute units.
         * @return A plan with zero slices when the tiles reach the unit count or K is too short
         *         for two slices of K_MIN_SLICE_DEPTH.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        [[nodiscard]] constexpr GemmDepthSlicePlan plan_depth_slices(
            const GemmDepthSliceProblem& p) noexcept
        {
            const int64_t tiles = Indexing::ceil_div(p.m, p.block_m) *
                                  Indexing::ceil_div(p.n, p.block_n) * p.batch;
            if (tiles <= 0 || tiles >= p.compute_units)
                return GemmDepthSlicePlan{};

            const int64_t items = p.work_group_items > 0 ? p.work_group_items : int64_t{1};
            const int64_t aimed = K_SLICE_ITEMS_PER_UNIT / items > 1 ? K_SLICE_ITEMS_PER_UNIT / items
                                                                     : int64_t{1};
            const int64_t held = p.groups_per_unit > 1 ? p.groups_per_unit : int64_t{1};
            const int64_t per_unit = held < aimed ? held : aimed;
            const int64_t wanted = p.compute_units * per_unit;

            const int64_t by_fill = Indexing::ceil_div(wanted, tiles);
            const int64_t by_depth = p.k / K_MIN_SLICE_DEPTH;
            const int64_t by_fold = by_fill < K_MAX_DEPTH_SLICES ? by_fill : K_MAX_DEPTH_SLICES;
            const int64_t count = by_fold < by_depth ? by_fold : by_depth;
            if (count < 2)
                return GemmDepthSlicePlan{};

            const int64_t depth =
                Indexing::ceil_div(Indexing::ceil_div(p.k, count), p.tile_k) * p.tile_k;
            const int64_t slices = Indexing::ceil_div(p.k, depth);
            if (slices < 2)
                return GemmDepthSlicePlan{};

            return GemmDepthSlicePlan{
                slices, depth,
                static_cast<std::size_t>(slices * p.batch * p.m * p.n) * p.element_bytes};
        }

        /**
         * @brief Returns the work-groups of local_bytes each that one compute unit's local
         *        memory holds.
         * @return At least 1.
         */
        [[nodiscard]] inline int64_t groups_per_unit_of(const Device::Profile& profile,
                                                        std::size_t local_bytes) noexcept
        {
            const std::size_t held =
                local_bytes != 0 ? profile.local_mem_per_compute_unit / local_bytes : 0;
            return held > 1 ? static_cast<int64_t>(held) : int64_t{1};
        }

        /**
         * @brief Returns the work-groups of one shape one compute unit's local memory holds.
         * @return At least 1.
         */
        [[nodiscard]] inline int64_t gemm_tile_groups_per_unit(const Device::Profile& profile,
                                                               const GemmTileTraits& shape) noexcept
        {
            return groups_per_unit_of(profile, shape.local_bytes);
        }

        /** @brief Returns the slice problem of an m x n x k product cut in blocks of one shape. */
        [[nodiscard]] inline GemmDepthSliceProblem tiled_slice_problem(
            const Device::Profile& profile, int64_t m, int64_t n, int64_t k, int64_t batch,
            const GemmTileTraits& shape, std::size_t element_bytes) noexcept
        {
            return GemmDepthSliceProblem{m, n, k, batch, shape.block_m, shape.block_n,
                                         shape.tile_k,
                                         static_cast<int64_t>(profile.compute_units),
                                         gemm_tile_groups_per_unit(profile, shape),
                                         element_bytes,
                                         static_cast<int64_t>(shape.work_group_items)};
        }

        /**
         * @brief Returns the depth-slice plan of a GEMM of T: cut for the shape choose_slice_tile
         *        gives, and sliced when that shape's tiles leave the device idle.
         * @return A plan with zero slices when the device hosts no catalog shape, T accumulates
         *         wider than it stores, or plan_depth_slices declines.
         * @param pin The role name the caller pins, as `SB_GEMM_TILE` holds it; empty pins none.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        template<typename T>
        [[nodiscard]] GemmDepthSlicePlan plan_gemm_depth_slices(
            const Device::Profile& profile, int64_t m, int64_t n, int64_t k, int64_t batch,
            std::string_view pin) noexcept
        {
            if (!std::is_same<Accumulator<T>, T>::value)
                return GemmDepthSlicePlan{};

            const auto shapes = gemm_tile_traits<T>();
            const GemmTileChoice choice = choose_slice_shape(profile, shapes, m, n, pin);
            if (!choice.role)
            {
                GemmDepthSlicePlan none;
                none.pin = choice.pin;
                return none;
            }

            GemmDepthSlicePlan plan = plan_depth_slices(tiled_slice_problem(
                profile, m, n, k, batch, shapes[static_cast<std::size_t>(*choice.role)],
                sizeof(T)));
            plan.role = *choice.role;
            plan.pin = choice.pin;
            return plan;
        }

        /** @brief Returns the bytes the partial sums of a GEMM of T are aligned to: one vector load. */
        template<typename T>
        [[nodiscard]] constexpr std::size_t depth_slice_scratch_alignment() noexcept
        {
            return GemmVectorLanes<T>::K_VALUE > 1
                ? static_cast<std::size_t>(GemmVectorLanes<T>::K_VALUE) * sizeof(T)
                : alignof(T);
        }

        /**
         * @brief Returns whether scratch of scratch_bytes holds the partial sums plan asks for,
         *        aligned for a GEMM of T.
         */
        template<typename T>
        [[nodiscard]] inline bool depth_slices_are_ready(const GemmDepthSlicePlan& plan,
                                                         const void* scratch,
                                                         std::size_t scratch_bytes) noexcept
        {
            return plan.slices >= 2 && scratch != nullptr && scratch_bytes >= plan.scratch_bytes &&
                   reinterpret_cast<std::uintptr_t>(scratch) % depth_slice_scratch_alignment<T>() == 0;
        }
    } // namespace Kernels
} // namespace SushiBLAS
