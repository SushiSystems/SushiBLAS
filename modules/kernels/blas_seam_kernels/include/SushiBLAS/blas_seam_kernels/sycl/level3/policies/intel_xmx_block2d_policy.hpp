/**************************************************************************/
/* intel_xmx_block2d_policy.hpp                                           */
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
 * @file intel_xmx_block2d_policy.hpp
 * @brief Declares the HALF policy of Xe-HPC and Xe2: DPAS at 16 lanes from 2-D block loads.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/INTEL_XE_KERNELS.md
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_joint_matrix_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_fragment_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_tile_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/device_pass.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/joint_matrix_fragment.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_block_emitter.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_block_task.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_policy.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /** @brief Describes the 8 x 16 product of 16 K-steps of a 16-lane sub-group. */
                struct IntelXmxBlock2dShape
                {
                    static constexpr int K_LANES = 16; /**< Work-items of the sub-group. */
                    static constexpr int K_ROWS = 8;   /**< Rows of one product. */
                    static constexpr int K_COLS = 16;  /**< Columns of one product. */
                };

                /**
                 * @brief Sums one block of C from checked 2-D block loads, with no stage or barrier.
                 * @tparam BlockT A GemmMatrixBlock.
                 * @tparam Shape Has the extents `K_LANES`, `K_ROWS` and `K_COLS` of a product.
                 * @tparam Swapped Whether op(B) is the depth-contiguous operand: the group then
                 *         sums the transposed block, whose rows are the columns of C.
                 * @pre block_2d_product_fits holds for the product.
                 */
                template<typename BlockT, typename Shape, bool Swapped>
                class IntelXmxBlock2dGroup
                {
                    public:
                        using Block = BlockT; /**< The block of C. */

                        static constexpr int K_LANES = Shape::K_LANES; /**< Sub-group lanes. */
                        static constexpr int K_PRODUCT_M = Shape::K_ROWS; /**< Product rows. */
                        static constexpr int K_PRODUCT_N = Shape::K_COLS; /**< Product columns. */
                        static constexpr int K_PRODUCT_K = Block::K_FRAGMENT; /**< K-steps. */
                        static constexpr int K_TILES_AHEAD = 2; /**< K tiles a prefetch leads by. */

                        /** @brief Where the sub-groups lie in the block the group sums. */
                        using Grid = MatrixSubGroupGrid<
                            GemmMatrixBlock<Swapped ? Block::K_BLOCK_N : Block::K_BLOCK_M,
                                            Swapped ? Block::K_BLOCK_M : Block::K_BLOCK_N>,
                            K_LANES>;

                        /** @brief Products of one sub-group along the rows it sums. */
                        static constexpr int K_ROWS = Grid::K_BLOCK_M / K_PRODUCT_M;

                        /** @brief Products of one sub-group along the columns it sums. */
                        static constexpr int K_COLS = Grid::K_BLOCK_N / K_PRODUCT_N;

                        /** @brief Holds the window each sub-group stores its fragments through. */
                        struct alignas(Block::K_ALIGNMENT) Local
                        {
                            /** @brief One row-major fragment for each sub-group. */
                            float windows[Grid::K_SUB_GROUPS][K_PRODUCT_M * K_PRODUCT_N];
                        };

                        /** @brief Holds one lane's part of the sub-group's fragments. */
                        struct Registers
                        {
                            /** @brief The sums. */
                            SumFragment<K_PRODUCT_M, K_PRODUCT_N> sums[K_ROWS][K_COLS];
                        };

                        /** @brief Binds @p item's sub-group to its part of a block. */
                        SUSHIBLAS_ALWAYS_INLINE IntelXmxBlock2dGroup(
                            const sycl::nd_item<3>& item, Local& local,
                            const MatrixBlockTask& task) noexcept
                            : group_(item.get_sub_group()), local_(local),
                              first_(Swapped ? task.b : task.a), second_(Swapped ? task.a : task.b),
                              depth_end_(task.depth.end),
                              id_(static_cast<int>(group_.get_group_linear_id())),
                              lane_(static_cast<int>(group_.get_local_linear_id()))
                        {

                        }

                        /** @brief Clears the sums. */
                        SUSHIBLAS_ALWAYS_INLINE void open(Registers& held) const
                        {
                            #pragma unroll
                            for (int i = 0; i < K_ROWS; ++i)
                                #pragma unroll
                                for (int j = 0; j < K_COLS; ++j)
                                    joint_matrix_fill(group_, held.sums[i][j], 0.0f);
                        }

                        /** @brief Prefetches the fragments two K tiles on that lie inside. */
                        SUSHIBLAS_ALWAYS_INLINE void fetch_ahead(int64_t k0, Registers&) const
                        {
                            const int64_t ahead = k0 + K_TILES_AHEAD * Block::K_TILE_K;
                            #pragma unroll
                            for (int step = 0; step < Block::K_TILE_K; step += K_PRODUCT_K)
                            {
                                const int64_t k = ahead + step;
                                if (k + K_PRODUCT_K > depth_end_)
                                    break;
                                #pragma unroll
                                for (int i = 0; i < K_ROWS; ++i)
                                    if (row_of(i) + K_PRODUCT_M <= first_.edge_end)
                                        prefetch<K_PRODUCT_M>(first_.at(row_of(i), k),
                                                              first_.access.row);
                                #pragma unroll
                                for (int j = 0; j < K_COLS; ++j)
                                    if (col_of(j) + K_PRODUCT_N <= second_.edge_end)
                                        prefetch<K_PRODUCT_K>(second_.at(col_of(j), k),
                                                              second_.access.col);
                            }
                        }

                        /** @brief Adds the products of the K tile at @p k0, 16 K-steps a time. */
                        SUSHIBLAS_ALWAYS_INLINE void multiply(int64_t k0, Registers& held) const
                        {
                            multiply_fragment(k0, held);
                            if (k0 + K_PRODUCT_K < depth_end_)
                                multiply_fragment(k0 + K_PRODUCT_K, held);
                        }

                        /** @brief Does nothing: no stage turns. */
                        SUSHIBLAS_ALWAYS_INLINE void advance(int64_t, Registers&) const noexcept
                        {

                        }

                        /** @brief Hands @p emit, a MatrixBlockEmitter, the sums of the block. */
                        template<typename Emit>
                        SUSHIBLAS_ALWAYS_INLINE void finish(Registers& held, const Emit& emit) const
                        {
                            if constexpr (Swapped)
                                emit_sums(held, TransposedEmitter<Emit>{emit});
                            else
                                emit_sums(held, emit);
                        }

                    private:
                        /** @brief Returns the operand's edge element of product row @p i. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE int64_t row_of(int i) const noexcept
                        {
                            return first_.edge0 + Grid::row_of(id_) + i * K_PRODUCT_M;
                        }

                        /** @brief Returns the operand's edge element of product column @p j. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE int64_t col_of(int j) const noexcept
                        {
                            return second_.edge0 + Grid::col_of(id_) + j * K_PRODUCT_N;
                        }

                        /** @brief Prefetches Rows x 16 halves at @p first to L1. */
                        template<int Rows>
                        SUSHIBLAS_ALWAYS_INLINE void prefetch(const sycl::half* first,
                                                              int64_t stride) const
                        {
                            namespace Experimental = sycl::ext::oneapi::experimental;
                            Experimental::matrix::joint_matrix_prefetch<Rows, K_PRODUCT_K>(
                                group_, first, static_cast<std::size_t>(stride),
                                MatrixLayout::row_major,
                                Experimental::properties{Experimental::prefetch_hint_L1});
                        }

                        /**
                         * @brief Loads the row-major fragment at (row, col) of a rows x cols
                         *        matrix, zeros past its edges.
                         */
                        template<typename Fragment>
                        SUSHIBLAS_ALWAYS_INLINE void load(Fragment& fragment,
                                                          const sycl::half* data, int64_t stride,
                                                          int64_t rows, int64_t cols, int64_t row,
                                                          int64_t col) const
                        {
                            sycl::ext::intel::experimental::matrix::joint_matrix_load_checked(
                                group_, fragment,
                                sycl::address_space_cast<
                                    sycl::access::address_space::global_space,
                                    sycl::access::decorated::no>(data),
                                static_cast<std::size_t>(stride), static_cast<std::size_t>(rows),
                                static_cast<std::size_t>(cols), static_cast<std::size_t>(row),
                                static_cast<std::size_t>(col));
                        }

                        /** @brief Adds the products of the 16 K-steps from @p k on. */
                        SUSHIBLAS_ALWAYS_INLINE void multiply_fragment(int64_t k,
                                                                       Registers& held) const
                        {
                            HalfFragment<MatrixUse::b, K_PRODUCT_K, K_PRODUCT_N,
                                         MatrixLayout::row_major>
                                second[K_COLS];
                            #pragma unroll
                            for (int j = 0; j < K_COLS; ++j)
                                load(second[j], second_.data, second_.access.col, depth_end_,
                                     second_.edge_end, k, col_of(j));

                            #pragma unroll
                            for (int i = 0; i < K_ROWS; ++i)
                            {
                                HalfFragment<MatrixUse::a, K_PRODUCT_M, K_PRODUCT_K,
                                             MatrixLayout::row_major>
                                    first;
                                load(first, first_.data, first_.access.row, first_.edge_end,
                                     depth_end_, row_of(i), k);
                                #pragma unroll
                                for (int j = 0; j < K_COLS; ++j)
                                    joint_matrix_mad(group_, held.sums[i][j], first, second[j],
                                                     held.sums[i][j]);
                            }
                        }

                        /** @brief Hands every fragment to @p emit by the sub-group's window. */
                        template<typename Emit>
                        SUSHIBLAS_ALWAYS_INLINE void emit_sums(const Registers& held,
                                                               const Emit& emit) const
                        {
                            #pragma unroll
                            for (int i = 0; i < K_ROWS; ++i)
                                #pragma unroll
                                for (int j = 0; j < K_COLS; ++j)
                                    emit_fragment<K_PRODUCT_M, K_PRODUCT_N, K_LANES>(
                                        group_, lane_, held.sums[i][j], local_.windows[id_],
                                        Grid::row_of(id_) + i * K_PRODUCT_M,
                                        Grid::col_of(id_) + j * K_PRODUCT_N, emit);
                        }

                        /// @brief The sub-group.
                        sycl::sub_group group_;

                        /// @brief The group's local memory.
                        Local& local_;

                        /// @brief The depth-contiguous operand, read as rows of the block it sums.
                        const MatrixOperand& first_;

                        /// @brief The edge-contiguous operand, read as its columns.
                        const MatrixOperand& second_;

                        /// @brief The K-step after the last one to sum.
                        int64_t depth_end_;

                        /// @brief The sub-group's id in the work-group.
                        int id_;

                        /// @brief The work-item's id in the sub-group.
                        int lane_;
                };

                /**
                 * @brief Sums a block from checked 2-D block loads with DPAS at 16 lanes; operands
                 *        of two storage orders get an empty body, since block_2d_product_fits
                 *        refuses them.
                 */
                template<typename Block, TileOrder OrderA, TileOrder OrderB>
                struct MatrixPolicy<MatrixPolicies::IntelXmxBlock2d, Block, OrderA, OrderB>
                    : FixedLaneProperties<IntelXmxBlock2dShape::K_LANES>
                {
                    /** @brief The work-group. */
                    using Group =
                        IntelXmxBlock2dGroup<Block, IntelXmxBlock2dShape,
                                             OrderB == TileOrder::DepthContiguous>;

                    /** @brief Whether the pass compiles the body. */
                    static constexpr bool K_COMPILED = K_PASS_IS_SPIRV && OrderA != OrderB;
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
