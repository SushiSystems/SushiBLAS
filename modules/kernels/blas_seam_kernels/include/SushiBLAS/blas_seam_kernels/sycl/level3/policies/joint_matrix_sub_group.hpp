/**************************************************************************/
/* joint_matrix_sub_group.hpp                                             */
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
 * @file joint_matrix_sub_group.hpp
 * @brief Declares the sub-group that multiplies staged HALF tiles with SYCL joint_matrix.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <cstddef>

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/matrix_fragment_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/joint_matrix_fragment.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Sums one sub-group's part of a block with joint_matrix products of 16
                 *        K-steps.
                 * @tparam BlockT A GemmMatrixBlock.
                 * @tparam Shape Has the extents `K_LANES`, `K_ROWS` and `K_COLS` of a product
                 *         and, for each operand X in a staged tile, `K_X_ORDER`, `K_X_STRIDE` and
                 *         `x_offset(edge, k)`.
                 */
                template<typename BlockT, typename Shape>
                class JointMatrixSubGroup
                {
                    public:
                        using Block = BlockT; /**< The block of C. */

                        /** @brief Where the sub-groups lie in the block. */
                        using Grid = MatrixSubGroupGrid<Block, Shape::K_LANES>;

                        /** @brief Sub-groups of the work-group. */
                        static constexpr int K_SUB_GROUPS = Grid::K_SUB_GROUPS;

                        /** @brief Whether finish writes the sums through a window. */
                        static constexpr bool K_WINDOWED = true;

                        /** @brief Products of one sub-group along M. */
                        static constexpr int K_ROWS = Grid::K_BLOCK_M / Shape::K_ROWS;

                        /** @brief Products of one sub-group along N. */
                        static constexpr int K_COLS = Grid::K_BLOCK_N / Shape::K_COLS;

                        /** @brief Holds one row-major fragment of C on its way to the store. */
                        struct Window
                        {
                            float values[Shape::K_ROWS * Shape::K_COLS]; /**< The sums. */
                        };

                        /** @brief Holds one lane's part of the sub-group's fragments. */
                        struct Accumulators
                        {
                            /** @brief The sums. */
                            SumFragment<Shape::K_ROWS, Shape::K_COLS> fragments[K_ROWS][K_COLS];
                        };

                        /** @brief Reads where @p item's sub-group lies in the block. */
                        SUSHIBLAS_ALWAYS_INLINE explicit JointMatrixSubGroup(
                            const sycl::nd_item<3>& item) noexcept
                            : group_(item.get_sub_group()),
                              id_(static_cast<int>(group_.get_group_linear_id())),
                              lane_(static_cast<int>(group_.get_local_linear_id()))
                        {

                        }

                        /** @brief Sets every sum to zero. */
                        SUSHIBLAS_ALWAYS_INLINE void clear(Accumulators& sums) const
                        {
                            #pragma unroll
                            for (int i = 0; i < K_ROWS; ++i)
                                #pragma unroll
                                for (int j = 0; j < K_COLS; ++j)
                                    joint_matrix_fill(group_, sums.fragments[i][j], 0.0f);
                        }

                        /**
                         * @brief Adds the products of K-steps 16 * @p half to 16 * @p half + 15 of
                         *        the staged tiles.
                         */
                        SUSHIBLAS_ALWAYS_INLINE void multiply(const sycl::half* a,
                                                              const sycl::half* b, int half,
                                                              Accumulators& sums) const
                        {
                            constexpr int K_DEPTH = Block::K_FRAGMENT;
                            HalfFragment<MatrixUse::b, K_DEPTH, Shape::K_COLS, Shape::K_B_ORDER>
                                second[K_COLS];
                            #pragma unroll
                            for (int j = 0; j < K_COLS; ++j)
                                joint_matrix_load(
                                    group_, second[j],
                                    local_matrix_ptr(b + Shape::b_offset(col_of(j),
                                                                         half * K_DEPTH)),
                                    static_cast<std::size_t>(Shape::K_B_STRIDE));

                            #pragma unroll
                            for (int i = 0; i < K_ROWS; ++i)
                            {
                                HalfFragment<MatrixUse::a, Shape::K_ROWS, K_DEPTH, Shape::K_A_ORDER>
                                    first;
                                joint_matrix_load(
                                    group_, first,
                                    local_matrix_ptr(a + Shape::a_offset(row_of(i),
                                                                         half * K_DEPTH)),
                                    static_cast<std::size_t>(Shape::K_A_STRIDE));
                                #pragma unroll
                                for (int j = 0; j < K_COLS; ++j)
                                    joint_matrix_mad(group_, sums.fragments[i][j], first, second[j],
                                                     sums.fragments[i][j]);
                            }
                        }

                        /** @brief Hands @p emit the sums, one fragment at a time by the window. */
                        template<typename Emit>
                        SUSHIBLAS_ALWAYS_INLINE void finish(Window* windows,
                                                            const Accumulators& sums,
                                                            const Emit& emit) const
                        {
                            // Constant fragment indices keep every sum in registers.
                            #pragma unroll
                            for (int i = 0; i < K_ROWS; ++i)
                                #pragma unroll
                                for (int j = 0; j < K_COLS; ++j)
                                    emit_fragment<Shape::K_ROWS, Shape::K_COLS, Shape::K_LANES>(
                                        group_, lane_, sums.fragments[i][j], windows[id_].values,
                                        row_of(i), col_of(j), emit);
                        }

                    private:
                        /** @brief Returns the first row of product row @p i inside the block. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE int row_of(int i) const noexcept
                        {
                            return Grid::row_of(id_) + i * Shape::K_ROWS;
                        }

                        /** @brief Returns the first column of product column @p j. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE int col_of(int j) const noexcept
                        {
                            return Grid::col_of(id_) + j * Shape::K_COLS;
                        }

                        /// @brief The sub-group.
                        sycl::sub_group group_;

                        /// @brief The sub-group's id in the work-group.
                        int id_;

                        /// @brief The work-item's id in the sub-group.
                        int lane_;
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
