/**************************************************************************/
/* tensor_float_kernel.hpp                                                */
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
 * @file tensor_float_kernel.hpp
 * @brief Defines TensorFloatKernel, the fast FLOAT32 kernel summed by the matrix units.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <cstddef>

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/matrix_fragment_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/device_pass.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/joint_matrix_fragment.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /** @brief Names the kernel, defined where K_COMPILES_TENSOR_FLOAT holds. */
                template<typename Kernel>
                struct TensorFloatKernel;

#if defined(SYCL_EXT_ONEAPI_MATRIX)
                /** @brief Names one fragment of an operand with elements rounded to 11 bits. */
                template<MatrixUse Use, int Rows, int Cols, MatrixLayout Layout>
                using TensorFloatFragment = sycl::ext::oneapi::experimental::matrix::joint_matrix<
                    sycl::sub_group, sycl::ext::oneapi::experimental::matrix::precision::tf32, Use,
                    static_cast<std::size_t>(Rows), static_cast<std::size_t>(Cols), Layout>;

                /** @brief Holds the extents of the FLOAT32 product of an NVIDIA warp. */
                struct NvptxTensorFloatShape
                {
                    static constexpr int K_LANES = 32; /**< Work-items of the sub-group. */
                    static constexpr int K_EDGE = 16;  /**< Rows and columns of one product. */
                    static constexpr int K_DEPTH = 8;  /**< K-steps of one product. */
                };

                /**
                 * @brief Holds a sub-group's sums of a block and adds staged tiles to them.
                 * @tparam Kernel A TiledKernel of the fast FLOAT32 kernel.
                 * @tparam Product A NvptxTensorFloatShape.
                 */
                template<typename Kernel, typename Product>
                class TensorFloatSums
                {
                    public:
                        /** @brief Work-items of a sub-group. */
                        static constexpr int K_LANES = Product::K_LANES;

                        /** @brief Rows and columns of a product. */
                        static constexpr int K_EDGE = Product::K_EDGE;

                        /** @brief K-steps of a product. */
                        static constexpr int K_DEPTH = Product::K_DEPTH;

                        /** @brief Names where the sub-groups lie in the block. */
                        using Grid = MatrixSubGroupGrid<typename Kernel::Tile, K_LANES>;

                        /** @brief Products of one sub-group along M. */
                        static constexpr int K_ROWS = Grid::K_BLOCK_M / K_EDGE;

                        /** @brief Products of one sub-group along N. */
                        static constexpr int K_COLS = Grid::K_BLOCK_N / K_EDGE;

                        static_assert(Kernel::K_TK % K_DEPTH == 0, "a tile holds whole products");
                        static_assert(Grid::K_SUB_GROUPS * K_EDGE * K_EDGE <=
                                          2 * 4 * Kernel::K_SA_FRAGS,
                                      "the stages of A hold a window for each sub-group");

                        /** @brief Clears the sums of @p item's sub-group. */
                        SUSHIBLAS_ALWAYS_INLINE TensorFloatSums(const Kernel& kernel,
                                                                const sycl::nd_item<3>& item)
                            : kernel_(kernel), group_(item.get_sub_group()),
                              id_(static_cast<int>(group_.get_group_linear_id())),
                              lane_(static_cast<int>(group_.get_local_linear_id()))
                        {
                            #pragma unroll
                            for (int i = 0; i < K_ROWS; ++i)
                                #pragma unroll
                                for (int j = 0; j < K_COLS; ++j)
                                    joint_matrix_fill(group_, sums_[i][j], 0.0f);
                        }

                        /** @brief Adds the tile of @p stage, K-steps in ascending order. */
                        SUSHIBLAS_ALWAYS_INLINE void add(int stage)
                        {
                            const float* const a = tile(kernel_.tile_a, stage * Kernel::K_SA_FRAGS);
                            const float* const b = tile(kernel_.tile_b, stage * Kernel::K_SB_FRAGS);
                            #pragma unroll
                            for (int k = 0; k < Kernel::K_TK; k += K_DEPTH)
                                add_products(a + k * K_A_LINE, b + k * K_B_LINE);
                        }

                        /**
                         * @brief Hands @p emit, a MatrixBlockEmitter, the sums through windows that
                         *        overlay the stages of A.
                         * @pre No sub-group of the work-group reads a stage any more.
                         */
                        template<typename Emit>
                        SUSHIBLAS_ALWAYS_INLINE void finish(const Emit& emit) const
                        {
                            float* const window = tile(kernel_.tile_a, 0) + id_ * K_EDGE * K_EDGE;
                            #pragma unroll
                            for (int i = 0; i < K_ROWS; ++i)
                                #pragma unroll
                                for (int j = 0; j < K_COLS; ++j)
                                    emit_fragment<K_EDGE, K_EDGE, K_LANES>(
                                        group_, lane_, sums_[i][j], window, row_of(i), col_of(j),
                                        emit);
                        }

                    private:
                        /** @brief Holds the floats between two K-steps of a staged A. */
                        static constexpr int K_A_LINE = Kernel::LayoutA::K_STEP * 4;

                        /** @brief Holds the floats between two K-steps of a staged B. */
                        static constexpr int K_B_LINE = Kernel::LayoutB::K_STEP * 4;

                        /** @brief Returns the float at fragment @p fragment of a stage. */
                        template<typename Stage>
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static float* tile(
                            const Stage& stage, int fragment) noexcept
                        {
                            return reinterpret_cast<float*>(
                                &stage[static_cast<std::size_t>(fragment)]);
                        }

                        /** @brief Rounds every element of a fragment to its nearest 11 bits. */
                        template<typename Fragment>
                        SUSHIBLAS_ALWAYS_INLINE void round(Fragment& fragment) const
                        {
                            joint_matrix_apply(group_, fragment, [](float& x)
                            {
                                x = sycl::ext::oneapi::experimental::matrix::round_to_tf32(x);
                            });
                        }

                        /** @brief Adds the products of the K_DEPTH K-steps at @p a and @p b. */
                        SUSHIBLAS_ALWAYS_INLINE void add_products(const float* a, const float* b)
                        {
                            TensorFloatFragment<MatrixUse::b, K_DEPTH, K_EDGE,
                                                MatrixLayout::row_major> second[K_COLS];
                            #pragma unroll
                            for (int j = 0; j < K_COLS; ++j)
                            {
                                joint_matrix_load(group_, second[j],
                                                  local_matrix_ptr(b + col_of(j)),
                                                  static_cast<std::size_t>(K_B_LINE));
                                round(second[j]);
                            }

                            #pragma unroll
                            for (int i = 0; i < K_ROWS; ++i)
                            {
                                TensorFloatFragment<MatrixUse::a, K_EDGE, K_DEPTH,
                                                    MatrixLayout::col_major> first;
                                joint_matrix_load(group_, first, local_matrix_ptr(a + row_of(i)),
                                                  static_cast<std::size_t>(K_A_LINE));
                                round(first);
                                #pragma unroll
                                for (int j = 0; j < K_COLS; ++j)
                                    joint_matrix_mad(group_, sums_[i][j], first, second[j],
                                                     sums_[i][j]);
                            }
                        }

                        /** @brief Returns the first row of product row @p i inside the block. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE int row_of(int i) const noexcept
                        {
                            return Grid::row_of(id_) + i * K_EDGE;
                        }

                        /** @brief Returns the first column of product column @p j. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE int col_of(int j) const noexcept
                        {
                            return Grid::col_of(id_) + j * K_EDGE;
                        }

                        /// @brief The kernel that stages the tiles.
                        const Kernel& kernel_;

                        /// @brief The sub-group.
                        sycl::sub_group group_;

                        /// @brief The sub-group's id in the work-group.
                        int id_;

                        /// @brief The work-item's id in the sub-group.
                        int lane_;

                        /// @brief The lane's part of the sub-group's sums.
                        SumFragment<K_EDGE, K_EDGE> sums_[K_ROWS][K_COLS];
                };

                /**
                 * @brief Runs the stages and the store of a tiled FLOAT32 kernel and sums its tiles
                 *        on the matrix units; a pass older than sm_80 gets an empty body.
                 * @tparam Kernel A TiledKernel of the fast FLOAT32 kernel.
                 */
                template<typename Kernel>
                struct TensorFloatKernel
                {
                    /** @brief Names the sums of one sub-group. */
                    using Sums = TensorFloatSums<Kernel, NvptxTensorFloatShape>;

                    Kernel kernel; /**< The product, its operands and its stages. */

                    /** @brief Computes the block of C this work-group owns. */
                    SUSHIBLAS_ALWAYS_INLINE void operator()(sycl::nd_item<3> item) const
                    {
                        if constexpr (K_PASS_CUDA_ARCH >= 800)
                        {
                            const typename Kernel::Block block = kernel.block_of(item);
                            if (!kernel.store.wants(block.row0, Kernel::K_BM, block.col0,
                                                    Kernel::K_BN))
                                return;

                            Sums sums(kernel, item);
                            kernel.stage_tiles(
                                item.get_group(), static_cast<int>(item.get_local_linear_id()),
                                block.owner.batch, block.row0, block.col0, block.depth.begin,
                                block.depth.end, StagedTileSum{sums});
                            sycl::group_barrier(item.get_group());
                            sums.finish(typename Kernel::Emitter{kernel.store,
                                                                 kernel.target_of(block),
                                                                 block.row0, block.col0, kernel.m,
                                                                 kernel.n});
                        }
                        else
                        {
                            static_cast<void>(item);
                        }
                    }

                    private:
                        /** @brief Adds each tile stage_tiles brings to the sub-group's sums. */
                        struct StagedTileSum
                        {
                            Sums& sums; /**< The sums. */

                            /** @brief Adds the tile of @p stage. */
                            SUSHIBLAS_ALWAYS_INLINE void operator()(int stage) const
                            {
                                sums.add(stage);
                            }
                        };
                };
#endif
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
