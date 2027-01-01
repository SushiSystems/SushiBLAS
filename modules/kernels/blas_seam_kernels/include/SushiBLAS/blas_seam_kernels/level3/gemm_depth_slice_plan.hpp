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
#include <SushiBLAS/core/product_precision.hpp>
#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_seam_kernels/extent_index.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_joint_matrix_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_choice.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_dtype.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_shape.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_choice.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /** @brief Holds the target resident work-groups per compute unit for depth slicing. */
        inline constexpr int64_t K_TARGET_GROUPS_PER_CU = 4;

        /** @brief Holds the fewest K-steps one depth slice sums. */
        inline constexpr int64_t K_MIN_SLICE_DEPTH = 256;

        /** @brief Holds the upper bound on slices per tile so fold work stays bounded. */
        inline constexpr int64_t K_MAX_DEPTH_SLICES = 512;

        /** @brief Holds the default scratch budget in bytes for depth-slice partial sums. */
        inline constexpr std::size_t K_DEFAULT_DEPTH_SLICE_SCRATCH_BYTES = std::size_t{64} << 20;

        /**
         * @brief Computes the depth-slice count bounded by SM occupancy, work-per-slice floor,
         *        and scratch memory budget.
         * @return Chosen slice count in `[1, K_MAX_DEPTH_SLICES]`.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        [[nodiscard]] inline constexpr int64_t choose_depth_slices(
            int64_t tile_count, int64_t k_extent, int64_t m, int64_t n, int64_t batch,
            const Device::Profile& profile, std::size_t scratch_budget_bytes,
            std::size_t sizeof_accumulator, int64_t min_depth_per_slice = K_MIN_SLICE_DEPTH) noexcept
        {
            if (tile_count <= 0 || k_extent <= 0 || m <= 0 || n <= 0 || batch <= 0 ||
                sizeof_accumulator == 0 || min_depth_per_slice <= 0)
                return 1;

            const int64_t target_groups =
                static_cast<int64_t>(profile.compute_units) * K_TARGET_GROUPS_PER_CU;
            const int64_t s_occ = Indexing::ceil_div(target_groups, tile_count);
            const int64_t s_work = k_extent / min_depth_per_slice;

            const std::size_t slice_elements =
                static_cast<std::size_t>(batch) * static_cast<std::size_t>(m) *
                static_cast<std::size_t>(n);
            const std::size_t slice_bytes = slice_elements * sizeof_accumulator;
            const int64_t s_mem =
                slice_bytes > 0 ? static_cast<int64_t>(scratch_budget_bytes / slice_bytes) : 0;

            int64_t chosen = s_occ < s_work ? s_occ : s_work;
            if (s_mem < chosen)
                chosen = s_mem;
            if (chosen > K_MAX_DEPTH_SLICES)
                chosen = K_MAX_DEPTH_SLICES;
            return chosen < 1 ? 1 : chosen;
        }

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
            Core::ProductPrecision precision =
                Core::ProductPrecision::Float32; /**< How the slices round their factors. */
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
            std::size_t element_bytes = 1; /**< Bytes of one partial element (Accumulator<T>). */
            int64_t work_group_items = 128; /**< Work-items of one work-group. */
            std::size_t scratch_budget_bytes = K_DEFAULT_DEPTH_SLICE_SCRATCH_BYTES; /**< Scratch ceiling in bytes. */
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

            const int64_t held = p.groups_per_unit > 1 ? p.groups_per_unit : int64_t{1};
            const int64_t per_unit =
                held < K_TARGET_GROUPS_PER_CU ? held : K_TARGET_GROUPS_PER_CU;
            const int64_t wanted = p.compute_units * per_unit;

            const int64_t by_fill = Indexing::ceil_div(wanted, tiles);
            const int64_t by_depth = p.k / K_MIN_SLICE_DEPTH;
            const std::size_t slice_bytes =
                static_cast<std::size_t>(p.batch * p.m * p.n) * p.element_bytes;
            const int64_t by_mem =
                slice_bytes > 0 ? static_cast<int64_t>(p.scratch_budget_bytes / slice_bytes) : 0;

            int64_t count = by_fill < K_MAX_DEPTH_SLICES ? by_fill : K_MAX_DEPTH_SLICES;
            if (by_depth < count)
                count = by_depth;
            if (by_mem < count)
                count = by_mem;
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
            const auto shapes = gemm_tile_traits<T>();
            const GemmTileChoice choice = choose_slice_shape(
                profile, shapes, GemmTileProduct{m, n, k, batch, gemm_tile_dtype<T>()}, pin);
            if (!choice.role)
            {
                GemmDepthSlicePlan none;
                none.pin = choice.pin;
                return none;
            }

            GemmDepthSlicePlan plan = plan_depth_slices(tiled_slice_problem(
                profile, m, n, k, batch, shapes[static_cast<std::size_t>(*choice.role)],
                sizeof(Accumulator<T>)));
            plan.role = *choice.role;
            plan.pin = choice.pin;
            return plan;
        }

        /**
         * @brief Returns the slices of an m x n x k HALF product that runs a matrix-unit policy:
         *        planned on the policy's block, each slice a multiple of its K tile, and summed by
         *        the SIMT shape plan_gemm_depth_slices names if the launch refuses the policy.
         * @pre policy is what choose_matrix_policy gives the sliced product.
         * @see docs/design/PUBLIC_SEAM/GEMM_DECOMPOSITION.md
         */
        [[nodiscard]] inline GemmDepthSlicePlan plan_joint_matrix_depth_slices(
            const Device::Profile& profile, int64_t m, int64_t n, int64_t k, int64_t batch,
            const MatrixPolicyChoice& policy, std::string_view pin)
        {
            using Tile = GemmJointMatrixTile;
            const GemmTileChoice choice =
                choose_slice_shape(
                    profile, gemm_tile_traits<sycl::half>(),
                    GemmTileProduct{m, n, k, batch, gemm_tile_dtype<sycl::half>()}, pin);
            GemmDepthSliceProblem problem;
            problem.m = m;
            problem.n = n;
            problem.k = k;
            problem.batch = batch;
            problem.block_m =
                policy.small_block ? GemmJointMatrixSmallTile::K_BLOCK_M : Tile::K_BLOCK_M;
            problem.block_n = Tile::K_BLOCK_N;
            problem.tile_k = Tile::K_TILE_K;
            problem.compute_units = static_cast<int64_t>(profile.compute_units);
            problem.groups_per_unit = groups_per_unit_of(profile, policy.local_bytes);
            problem.element_bytes = sizeof(Accumulator<sycl::half>);
            problem.work_group_items = Tile::K_WG_ITEMS;

            GemmDepthSlicePlan plan = plan_depth_slices(problem);
            plan.role = choice.role.value_or(GemmTileRole::Balanced);
            plan.pin = choice.pin;
            return plan;
        }

        /** @brief Returns the bytes the partial sums of a GEMM of T are aligned to: one vector load of Accumulator<T>. */
        template<typename T>
        [[nodiscard]] constexpr std::size_t depth_slice_scratch_alignment() noexcept
        {
            using W = Accumulator<T>;
            return GemmVectorLanes<W>::K_VALUE > 1
                ? static_cast<std::size_t>(GemmVectorLanes<W>::K_VALUE) * sizeof(W)
                : alignof(W);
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
