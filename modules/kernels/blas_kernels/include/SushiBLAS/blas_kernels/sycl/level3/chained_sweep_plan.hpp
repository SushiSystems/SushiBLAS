/**************************************************************************/
/* chained_sweep_plan.hpp                                                 */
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
 * @file chained_sweep_plan.hpp
 * @brief Declares ChainedSweepPlan, the blocks, groups, tickets and flags of a one-launch sweep.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/double_rate.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/product_update_threshold.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /** @brief Holds the widest sub-group whose chunks the block rows split into. */
            inline constexpr std::size_t K_SWEEP_WIDEST_SUB_GROUP = 64;

            /** @brief Holds the steps one ready flag covers, at most a sub-group chunk of a GPU. */
            inline constexpr int64_t K_SWEEP_FLAG_STEPS = 8;

            /** @brief Holds the widest running value, in bytes, that takes the larger blocks. */
            inline constexpr std::size_t K_SWEEP_NARROW_BYTES = 4;

            /** @brief Holds the most rows of a block, a power of two. */
            inline constexpr int64_t K_SWEEP_WIDEST_ROWS = 256;

            /**
             * @brief Returns the most right-hand-side vectors one group solves on the device of
             *        @p profile: fewer where its units take the running value at a low rate.
             */
            [[nodiscard]] inline int64_t chained_sweep_group_vectors(
                const Device::Profile& profile, std::size_t wide_bytes) noexcept
            {
                const bool fast = wide_bytes <= K_SWEEP_NARROW_BYTES ||
                                  Device::has_fast_doubles(profile.architecture);
                return fast ? 4 : 2;
            }

            /** @brief Returns the ready flags one substitution of @p order steps sets at most. */
            [[nodiscard]] inline constexpr int64_t chained_sweep_flags(int64_t order) noexcept
            {
                return (order + K_SWEEP_FLAG_STEPS - 1) / K_SWEEP_FLAG_STEPS;
            }

            /** @brief Returns the flag that covers the last step before position @p end. */
            [[nodiscard]] inline constexpr int64_t chained_sweep_flag(int64_t end) noexcept
            {
                return (end - 1) / K_SWEEP_FLAG_STEPS;
            }

            /**
             * @brief Returns whether every step of the flag before position @p end is solved once
             *        the steps before @p end are, in a triangle of @p order steps.
             */
            [[nodiscard]] inline constexpr bool completes_chained_sweep_flag(int64_t end,
                                                                             int64_t order) noexcept
            {
                return end % K_SWEEP_FLAG_STEPS == 0 || end >= order;
            }

            /**
             * @brief Returns the local memory of a group: a square of its rows by one chunk of
             *        columns, each chunk's own triangle, and a chunk of solved values a vector.
             * @param columns Steps of the widest chunk, the device's widest sub-group.
             */
            [[nodiscard]] inline constexpr std::size_t chained_sweep_local_bytes(
                int64_t rows, int64_t columns, int64_t group_vectors,
                std::size_t wide_bytes) noexcept
            {
                return static_cast<std::size_t>(2 * rows * (columns + 1) +
                                                group_vectors * columns) *
                       wide_bytes;
            }

            /**
             * @brief Holds how a one-launch block sweep cuts a triangular solve: blocks of rows,
             *        groups of vectors and one ticket per (batch entry, block, vector group).
             * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
             */
            struct ChainedSweepPlan
            {
                int64_t rows = 0;            /**< Rows of a block; 0 when the sweep cannot run. */
                int64_t columns = 0;         /**< Steps of the widest sub-group chunk. */
                int64_t blocks = 0;          /**< Blocks of one substitution. */
                int64_t group_vectors = 0;   /**< Vectors one group solves. */
                int64_t vector_groups = 0;   /**< Groups that share one block. */
                int64_t vectors = 0;         /**< Vectors of one batch entry. */
                int64_t batches = 0;         /**< Entries of the batch. */
                int64_t vector_flags = 0;    /**< Ready flags of one vector's solve. */
                std::size_t local_bytes = 0; /**< Local memory of one group. */

                /** @brief Returns whether the plan runs a sweep. */
                [[nodiscard]] bool runs() const noexcept
                {
                    return rows > 0;
                }

                /** @brief Returns the tickets of the launch, one per block of each vector group. */
                [[nodiscard]] std::size_t tickets() const noexcept
                {
                    return static_cast<std::size_t>(batches * blocks * vector_groups);
                }

                /** @brief Returns the ready flags of the launch. */
                [[nodiscard]] std::size_t flags() const noexcept
                {
                    return static_cast<std::size_t>(batches * vectors * vector_flags);
                }

                /** @brief Returns the work-items of one group: one per row of each vector. */
                [[nodiscard]] std::size_t items() const noexcept
                {
                    return static_cast<std::size_t>(rows * group_vectors);
                }
            };

            /**
             * @brief Returns the ready flags a sweep of this shape takes at most on any device,
             *        a size known before the device is; 0 for a shape no sweep runs.
             */
            [[nodiscard]] inline std::size_t chained_sweep_flag_bound(int64_t order,
                                                                      int64_t vectors,
                                                                      int64_t batches)
            {
                if (order <= 0 || vectors <= 0 || batches <= 0 ||
                    vectors >= K_PRODUCT_UPDATE_VECTORS)
                    return 0;
                return static_cast<std::size_t>(batches * vectors * chained_sweep_flags(order));
            }

            /**
             * @brief Returns how the device of @p profile sweeps a triangle of @p order steps
             *        for @p vectors vectors: the largest groups that fill its compute units,
             *        else the smallest; a plan that does not run where no group fits.
             * @param most_items The most work-items a group of the kernel may hold there.
             * @param wide_bytes Bytes of the running value, Accumulator<T>.
             * @param resident Returns how many groups of (items, local bytes) run at once.
             */
            template<typename Resident>
            [[nodiscard]] ChainedSweepPlan plan_chained_sweep(const Device::Profile& profile,
                                                              std::size_t most_items,
                                                              int64_t order, int64_t vectors,
                                                              int64_t batches,
                                                              std::size_t wide_bytes,
                                                              Resident&& resident)
            {
                if (chained_sweep_flag_bound(order, vectors, batches) == 0 ||
                    !profile.supports_device_scope_fold ||
                    profile.sub_group_size > K_SWEEP_WIDEST_SUB_GROUP)
                    return ChainedSweepPlan{};

                const int64_t columns = static_cast<int64_t>(profile.sub_group_size);
                const int64_t items = static_cast<int64_t>(
                    std::min(most_items, profile.max_work_group_size));
                const auto fits = [&](int64_t rows, int64_t group_vectors)
                {
                    return rows * group_vectors <= items &&
                           chained_sweep_local_bytes(rows, columns, group_vectors, wide_bytes) <=
                               profile.local_mem_bytes;
                };
                // A sweep whose groups do not run together solves one block after another.
                const auto fills = [&](int64_t rows, int64_t group_vectors)
                {
                    return fits(rows, group_vectors) &&
                           resident(static_cast<std::size_t>(rows * group_vectors),
                                    chained_sweep_local_bytes(rows, columns, group_vectors,
                                                              wide_bytes)) >=
                               profile.compute_units;
                };

                // Every sub-group width the device runs divides the rows, all powers of two.
                int64_t rows = K_SWEEP_WIDEST_ROWS;
                while (rows > columns && !fills(rows, 1))
                    rows /= 2;
                int64_t group_vectors =
                    std::min(vectors, chained_sweep_group_vectors(profile, wide_bytes));
                while (group_vectors > 1 && !fills(rows, group_vectors))
                    --group_vectors;
                if (rows < columns || !fits(rows, group_vectors))
                    return ChainedSweepPlan{};

                return ChainedSweepPlan{
                    rows, columns, (order + rows - 1) / rows, group_vectors,
                    (vectors + group_vectors - 1) / group_vectors, vectors, batches,
                    chained_sweep_flags(order),
                    chained_sweep_local_bytes(rows, columns, group_vectors, wide_bytes)};
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
