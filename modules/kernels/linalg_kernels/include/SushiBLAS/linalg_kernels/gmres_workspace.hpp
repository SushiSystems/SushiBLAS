/**************************************************************************/
/* gmres_workspace.hpp                                                    */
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
 * @file gmres_workspace.hpp
 * @brief Declares GmresSettings and GmresLayout, the stopping rule and scratch shape of a solve.
 * @author Mustafa Garip
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Holds the stopping rule and the preconditioner block of one GMRES solve.
         * @see modules/kernels/linalg_kernels/README.md
         */
        struct GmresSettings
        {
                std::size_t restart = 30;         /**< Krylov vectors kept before a restart. */
                std::size_t max_iterations = 300; /**< Inner iterations across all restarts. */
                double relative_tolerance = 1e-6; /**< Stop once |r| / |b| falls below it. */
                std::size_t block_size = 1;       /**< Diagonal block of block-Jacobi. */
        };

        /** @brief Holds the matrix bytes below which one work-group solves the system. */
        inline constexpr std::size_t K_GMRES_GRID_MATRIX_BYTES = std::size_t{1} << 20;

        /** @brief Holds the rows each work-group of a grid solve owns, about. */
        inline constexpr std::size_t K_GMRES_GROUP_ROWS = 32;

        /** @brief Holds the most work-groups a grid solve runs. */
        inline constexpr std::size_t K_GMRES_MOST_GROUPS = 1024;

        /**
         * @brief Returns the work-groups a solve of order @p n with diagonal blocks of @p block
         *        and elements @p element_bytes wide runs on a device that holds them all.
         * @pre block divides n and is at least 1.
         */
        [[nodiscard]] constexpr std::size_t gmres_group_bound(std::size_t n, std::size_t block,
                                                              std::size_t element_bytes) noexcept
        {
            if (n * n * element_bytes < K_GMRES_GRID_MATRIX_BYTES)
                return 1;
            const std::size_t by_rows = (n + K_GMRES_GROUP_ROWS - 1) / K_GMRES_GROUP_ROWS;
            return std::max<std::size_t>(1, std::min({by_rows, n / block, K_GMRES_MOST_GROUPS}));
        }

        /**
         * @brief Holds where each array of a GMRES workspace starts, in T elements.
         * @see modules/kernels/linalg_kernels/README.md
         */
        struct GmresLayout
        {
                /**
                 * @brief Lays out the workspace of order @p n with @p kept vectors and @p block,
                 *        with the sums of up to @p grid work-groups.
                 * @pre block divides n; kept, block and grid are at least 1.
                 */
                GmresLayout(std::size_t n, std::size_t kept, std::size_t block,
                            std::size_t grid = 1) noexcept
                    : order(n), restart(kept), block_size(block), groups(grid)
                {
                    basis = 0;
                    hessenberg = basis + (kept + 1) * n;
                    cosines = hessenberg + (kept + 1) * kept;
                    sines = cosines + kept;
                    projection = sines + kept;
                    coefficients = projection + kept + 1;
                    residual = coefficients + kept;
                    work = residual + n;
                    preconditioned = work + n;
                    factors = preconditioned + n;
                    first_pass = factors + n * block;
                    second_pass = first_pass + grid * (kept + 1);
                    summed = second_pass + grid * (kept + 1);
                    norms = summed + grid * (kept + 1);
                    scalars = norms + 2 * grid;
                }

                /** @brief Returns the bytes of the workspace for elements @p element_bytes wide. */
                [[nodiscard]] std::size_t bytes(std::size_t element_bytes) const noexcept
                {
                    return scalars * element_bytes + (order + 1) * sizeof(std::uint32_t);
                }

                std::size_t order = 0;          /**< Order of the matrix. */
                std::size_t restart = 0;        /**< Krylov vectors kept before a restart. */
                std::size_t block_size = 0;     /**< Order of each diagonal block. */
                std::size_t groups = 0;         /**< Work-groups whose sums it holds room for. */
                std::size_t basis = 0;          /**< restart + 1 basis vectors. */
                std::size_t hessenberg = 0;     /**< (restart + 1) * restart, row-major. */
                std::size_t cosines = 0;        /**< Cosine of each Givens rotation. */
                std::size_t sines = 0;          /**< Sine of each Givens rotation. */
                std::size_t projection = 0;     /**< Rotated beta e1. */
                std::size_t coefficients = 0;   /**< Least-squares solution of one cycle. */
                std::size_t residual = 0;       /**< b - A x at the start of a cycle. */
                std::size_t work = 0;           /**< Product and correction scratch. */
                std::size_t preconditioned = 0; /**< M^-1 of a basis vector or the correction. */
                std::size_t factors = 0;        /**< LU factors of each diagonal block. */
                std::size_t first_pass = 0;     /**< Each group's first projection sums. */
                std::size_t second_pass = 0;    /**< Each group's second projection sums. */
                std::size_t summed = 0;         /**< Each group's copy of a pass's sums. */
                std::size_t norms = 0;          /**< Each group's squares, in two halves. */
                std::size_t scalars = 0;        /**< T elements in all; pivots, stop follow. */
        };
    } // namespace Kernels
} // namespace SushiBLAS
