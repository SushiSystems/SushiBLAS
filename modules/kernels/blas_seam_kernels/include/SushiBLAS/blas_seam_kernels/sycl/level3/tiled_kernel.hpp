/**************************************************************************/
/* tiled_kernel.hpp                                                       */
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
 * @file tiled_kernel.hpp
 * @brief Declares the double-buffered SIMT kernel that sums 16 x 16 item tiles of a product.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_sub_group_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tiled_operand_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_block_bricks.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/device_pass.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_block_emitter.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/nvptx_cp_async.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/tiled_operand.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Sums a block of C in each 16 x 16 work-group: two ping-pong K tiles in
                 *        local memory, a stage for each operand and one inner product.
                 * @tparam Shape A 16 x 16 GemmTileShape of the prefetched pipeline.
                 * @tparam StagingA Names op(A) and, in each pass, its stage; @tparam StagingB B's.
                 * @tparam Product FmaInnerProduct or Dot2InnerProduct.
                 */
                template<typename Shape, typename StagingA, typename StagingB, typename Product,
                         int KUnroll, typename Out, typename Store>
                struct TiledKernel
                {
                    using Tile = Shape;                  /**< The geometry of a work-group. */
                    using Emitter = MatrixBlockEmitter<Out, Store>; /**< Takes a block's sums. */
                    using Unit = typename Product::Unit; /**< Four bytes of a tile. */
                    using Vec4 = sycl::vec<Unit, 4>;     /**< One fragment of a tile. */
                    using OperandA = typename StagingA::Operand; /**< op(A). */
                    using OperandB = typename StagingB::Operand; /**< op(B) transposed. */
                    static constexpr int K_BM = Shape::K_BLOCK_M;   /**< Block rows. */
                    static constexpr int K_BN = Shape::K_BLOCK_N;   /**< Block columns. */
                    static constexpr int K_TK = Shape::K_TILE_K;    /**< K-steps of a tile. */
                    static constexpr int K_WG_R = Shape::K_WG_ROWS; /**< Work-group rows. */
                    static constexpr int K_WG_C = Shape::K_WG_COLS; /**< Work-group columns. */
                    static constexpr int K_WG = Shape::K_WG_ITEMS;  /**< Work-group items. */
                    static constexpr int K_IR = Shape::K_ITEM_ROWS; /**< Item rows, 4 or 8. */
                    static constexpr int K_IC = Shape::K_ITEM_COLS; /**< Item columns, 4 or 8. */

                    /** @brief Depth units of a tile. */
                    static constexpr int K_UNITS = K_TK / Product::K_STEPS;

                    /** @brief Names where the units of op(A) lie. */
                    using LayoutA = TiledOperandLayout<K_BM, K_UNITS, Shape::K_TILE_A_LD, K_WG>;

                    /** @brief Names where the units of op(B) lie. */
                    using LayoutB = TiledOperandLayout<K_BN, K_UNITS, Shape::K_TILE_B_LD, K_WG>;

                    using StageA = typename StagingA::template Stage<LayoutA>; /**< Stages A. */
                    using StageB = typename StagingB::template Stage<LayoutB>; /**< Stages B. */
                    static constexpr int K_SA_FRAGS = LayoutA::K_FRAGMENTS; /**< Vec4s of A. */
                    static constexpr int K_SB_FRAGS = LayoutB::K_FRAGMENTS; /**< Vec4s of B. */

                    static_assert(K_WG_R == 16 && K_WG_C == 16, "the lane maps cover 16 x 16");
                    static_assert(K_TK % Product::K_STEPS == 0, "a K tile holds whole units");
                    static_assert(std::is_same<typename StageA::Fragment, Vec4>::value &&
                                      std::is_same<typename StageB::Fragment, Vec4>::value,
                                  "both stages hold the units the inner product reads");

                    int64_t m;          /**< Rows of C. */
                    int64_t n;          /**< Columns of C. */
                    int64_t k;          /**< Depth of the product. */
                    OperandA a;         /**< op(A), read as (row, k). */
                    OperandB b;         /**< op(B), read as (column, k). */
                    Out* c;             /**< First element of C. */
                    int64_t str_c;      /**< Batch stride of C. */
                    Store store;        /**< Takes each finished sum of C. */
                    DepthSlices slices; /**< The K-slices summed into separate partials. */
                    sycl::local_accessor<Vec4, 1> tile_a; /**< Two ping-pong stages of A. */
                    sycl::local_accessor<Vec4, 1> tile_b; /**< Two ping-pong stages of B. */

                    /** @brief Returns the block row of the item @p tid in this pass. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static int item_row(int tid) noexcept
                    {
                        return LaneMap<K_PASS_TILE_LANES>::row_of(tid);
                    }

                    /** @brief Returns the block column of the item @p tid in this pass. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static int item_col(int tid) noexcept
                    {
                        return LaneMap<K_PASS_TILE_LANES>::col_of(tid);
                    }

                    /** @brief Holds the block of C a work-group owns and the K-steps it sums. */
                    struct Block
                    {
                        Indexing::SliceGroup owner; /**< The batch entry and the depth slice. */
                        Indexing::DepthRange depth; /**< The K-steps of the slice. */
                        int64_t row0;               /**< The first row. */
                        int64_t col0;               /**< The first column. */
                    };

                    /** @brief Returns the block @p item's work-group owns. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE Block block_of(
                        const sycl::nd_item<3>& item) const noexcept
                    {
                        const Indexing::SliceGroup owner = Indexing::slice_group(
                            static_cast<int64_t>(item.get_group(0)), slices.count);
                        const int64_t n_grps = static_cast<int64_t>(item.get_group_range(2));
                        const Indexing::BlockCoord at = Indexing::swizzled_block(
                            static_cast<int64_t>(item.get_group(1)) * n_grps +
                                static_cast<int64_t>(item.get_group(2)),
                            static_cast<int64_t>(item.get_group_range(1)), n_grps);
                        return Block{owner,
                                     Indexing::slice_depth_range(owner.slice, slices.depth, k),
                                     at.row * K_BM, at.col * K_BN};
                    }

                    /** @brief Returns the first element of the matrix a block's sums go to. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE Out* target_of(const Block& block) const
                        noexcept
                    {
                        return c + block.owner.batch * str_c + block.owner.slice * slices.c_stride;
                    }

                    /**
                     * @brief Clears @p acc and sums into it K-steps [k_begin, k_end) of the block
                     *        at (row0, col0) of entry @p batch, staging at @p group's barriers.
                     */
                    template<typename Group>
                    SUSHIBLAS_ALWAYS_INLINE void accumulate(
                        const Group& group, int tid, int local_row, int local_col, int64_t batch,
                        int64_t row0, int64_t col0, int64_t k_begin, int64_t k_end,
                        float (&acc)[K_IR][K_IC]) const
                    {
                        SUSHIBLAS_INLINE_CALL clear_block<true>(acc);
                        stage_tiles(group, tid, batch, row0, col0, k_begin, k_end,
                                    ItemSum{*this, local_row, local_col, acc});
                    }

                    /**
                     * @brief Stages K-steps [k_begin, k_end) of the block at (row0, col0) of entry
                     *        @p batch a tile at a time and calls @p sum with the stage of each.
                     * @tparam Sum Has a forced-inline `operator()(int stage)`.
                     */
                    template<typename Group, typename Sum>
                    SUSHIBLAS_ALWAYS_INLINE void stage_tiles(
                        const Group& group, int tid, int64_t batch, int64_t row0, int64_t col0,
                        int64_t k_begin, int64_t k_end, const Sum& sum) const
                    {
                        const StageA stage_a{a.block(batch, row0, m, k_end)};
                        const StageB stage_b{b.block(batch, col0, n, k_end)};

                        Vec4 held_a[LayoutA::K_LOADS];
                        Vec4 held_b[LayoutB::K_LOADS];

                        if (k_begin < k_end)
                        {
                            stage_a.load(tile_a, 0, k_begin, tid, held_a);
                            stage_b.load(tile_b, 0, k_begin, tid, held_b);
                            stage_a.store(tile_a, 0, tid, held_a);
                            stage_b.store(tile_b, 0, tid, held_b);
                            if constexpr (K_COPIES)
                            {
                                cp_async_commit();
                                cp_async_wait<0>();
                            }
                            sycl::group_barrier(group);
                        }

                        int stage = 0;
                        for (int64_t k0 = k_begin; k0 < k_end; k0 += K_TK)
                        {
                            const int64_t next_k0 = k0 + K_TK;
                            const bool has_next = (next_k0 < k_end);
                            const int next_stage = stage ^ 1;
                            if (has_next)
                            {
                                if constexpr (!K_DEFER_A)
                                    stage_a.load(tile_a, next_stage, next_k0, tid, held_a);
                                if constexpr (!K_DEFER_B)
                                    stage_b.load(tile_b, next_stage, next_k0, tid, held_b);
                                if constexpr (K_COPIES && !K_DEFER_A && !K_DEFER_B)
                                    cp_async_commit();
                            }

                            sum(stage);

                            if (has_next)
                            {
                                if constexpr (!K_DEFER_A)
                                    stage_a.store(tile_a, next_stage, tid, held_a);
                                if constexpr (!K_DEFER_B)
                                    stage_b.store(tile_b, next_stage, tid, held_b);
                                if constexpr (K_DEFER_A)
                                {
                                    stage_a.load(tile_a, next_stage, next_k0, tid, held_a);
                                    stage_a.store(tile_a, next_stage, tid, held_a);
                                }
                                if constexpr (K_DEFER_B)
                                {
                                    stage_b.load(tile_b, next_stage, next_k0, tid, held_b);
                                    stage_b.store(tile_b, next_stage, tid, held_b);
                                }
                                if constexpr (K_COPIES && (K_DEFER_A || K_DEFER_B))
                                    cp_async_commit();
                                if constexpr (K_COPIES)
                                    cp_async_wait<0>();
                                sycl::group_barrier(group);
                                stage = next_stage;
                            }
                        }
                    }

                    /** @brief Stores @p acc, the sums of the block at (row0, col0), into @p C. */
                    SUSHIBLAS_ALWAYS_INLINE void store_tile(Out* __restrict__ C, int64_t row0,
                                                            int64_t col0, int local_row,
                                                            int local_col,
                                                            const float (&acc)[K_IR][K_IC]) const
                    {
                        #pragma unroll
                        for (int ii = 0; ii < K_IR; ++ii)
                        {
                            const int64_t gr = row0 + Indexing::fragment_coord(local_row, ii, 4,
                                                                               K_WG_R);
                            if (gr >= m)
                                continue;
                            #pragma unroll
                            for (int jj = 0; jj < K_IC; ++jj)
                            {
                                const int64_t gc = col0 + Indexing::fragment_coord(local_col, jj, 4,
                                                                                   K_WG_C);
                                if (gc >= n)
                                    continue;
                                store(C, gr, gc, acc[ii][jj]);
                            }
                        }
                    }

                    /**
                     * @brief Computes one block of C, the sub-groups laid out for Lanes items.
                     * @tparam Lanes 16, 32 or 64; another width costs bank conflicts alone.
                     */
                    template<int Lanes>
                    SUSHIBLAS_ALWAYS_INLINE void run(sycl::nd_item<3> item) const
                    {
                        if constexpr (Product::K_COMPILED)
                        {
                            const Block block = block_of(item);
                            if (!store.wants(block.row0, K_BM, block.col0, K_BN))
                                return;

                            const int tid = static_cast<int>(item.get_local_id(1)) * K_WG_C +
                                            static_cast<int>(item.get_local_id(2));
                            const int local_row = LaneMap<Lanes>::row_of(tid);
                            const int local_col = LaneMap<Lanes>::col_of(tid);

                            float acc[K_IR][K_IC];
                            accumulate(item.get_group(), tid, local_row, local_col,
                                       block.owner.batch, block.row0, block.col0,
                                       block.depth.begin, block.depth.end, acc);
                            store_tile(target_of(block), block.row0, block.col0, local_row,
                                       local_col, acc);
                        }
                        else
                        {
                            static_cast<void>(item);
                        }
                    }

                    /** @brief Computes one block of C, laid out for the width of this pass. */
                    SUSHIBLAS_ALWAYS_INLINE void operator()(sycl::nd_item<3> item) const
                    {
                        run<K_PASS_TILE_LANES>(item);
                    }

                    private:
                        /** @brief Adds a staged tile to the sums one work-item holds. */
                        struct ItemSum
                        {
                            const TiledKernel& kernel; /**< The kernel that staged the tile. */
                            int local_row;             /**< The block row of the item. */
                            int local_col;             /**< The block column of the item. */
                            float (&acc)[K_IR][K_IC];  /**< The sums. */

                            /** @brief Adds the tile of @p stage. */
                            SUSHIBLAS_ALWAYS_INLINE void operator()(int stage) const noexcept
                            {
                                kernel.sum_tile(stage, local_row, local_col, acc);
                            }
                        };

                        /** @brief Names how sub-groups of Lanes items cover the work-group. */
                        template<int Lanes>
                        using LaneMap = SubGroupTileLayout<Lanes, K_WG_R, K_WG_C>;

                        /** @brief Whether A is copied asynchronously. */
                        static constexpr bool K_COPIES_A =
                            StageA::K_TRANSFER == StageTransfer::AsyncCopy;

                        /** @brief Whether B is copied asynchronously. */
                        static constexpr bool K_COPIES_B =
                            StageB::K_TRANSFER == StageTransfer::AsyncCopy;

                        /** @brief Whether a copy is in flight between two barriers. */
                        static constexpr bool K_COPIES = K_COPIES_A || K_COPIES_B;

                        /** @brief Whether the load of A writes local memory itself. */
                        static constexpr bool K_BLOCKS_A =
                            StageA::K_TRANSFER == StageTransfer::Blocking;

                        /** @brief Whether the load of B writes local memory itself. */
                        static constexpr bool K_BLOCKS_B =
                            StageB::K_TRANSFER == StageTransfer::Blocking;

                        /** @brief Whether an item holds 8 x 4 sums or more. */
                        static constexpr bool K_WIDE_ITEM = K_IR * K_IC > 16;

                        /** @brief Whether A is loaded after the sums, which frees registers. */
                        static constexpr bool K_DEFER_A =
                            (!K_COPIES || K_BLOCKS_A) && K_WIDE_ITEM;

                        /** @brief Whether B is loaded after the sums, which frees registers. */
                        static constexpr bool K_DEFER_B =
                            (K_BLOCKS_B || (K_BLOCKS_A && !K_COPIES_B)) && K_WIDE_ITEM;

                        /** @brief Whether the units of the next K-step are read a step early. */
                        static constexpr bool K_READS_AHEAD =
                            !K_WIDE_ITEM || (K_COPIES_A && K_COPIES_B);

                        /** @brief K-steps unrolled: as many as asked for and the pass can hold. */
                        static constexpr int K_PASS_UNROLL =
                            KUnroll < K_PASS_MOST_UNROLL ? KUnroll : K_PASS_MOST_UNROLL;

                        /** @brief Loads the N units item @p local reads at depth @p unit. */
                        template<typename Layout, int WgEdge, int N>
                        SUSHIBLAS_ALWAYS_INLINE static void load_line(
                            const sycl::local_accessor<Vec4, 1>& tile, int base, int unit,
                            int local, Unit (&reg)[N]) noexcept
                        {
                            const Vec4 v0 = tile[static_cast<std::size_t>(
                                base + Layout::fragment_of(local * 4, unit))];
                            reg[0] = v0[0];
                            reg[1] = v0[1];
                            reg[2] = v0[2];
                            reg[3] = v0[3];
                            if constexpr (N == 8)
                            {
                                const Vec4 v1 = tile[static_cast<std::size_t>(
                                    base + Layout::fragment_of(WgEdge * 4 + local * 4, unit))];
                                reg[4] = v1[0];
                                reg[5] = v1[1];
                                reg[6] = v1[2];
                                reg[7] = v1[3];
                            }
                        }

                        /** @brief Loads the units of A and B an item reads at depth @p unit. */
                        SUSHIBLAS_ALWAYS_INLINE void load_units(int stage, int unit, int local_row,
                                                                int local_col,
                                                                Unit (&reg_a)[K_IR],
                                                                Unit (&reg_b)[K_IC]) const noexcept
                        {
                            load_line<LayoutA, K_WG_R>(tile_a, stage * K_SA_FRAGS, unit, local_row,
                                                       reg_a);
                            load_line<LayoutB, K_WG_C>(tile_b, stage * K_SB_FRAGS, unit, local_col,
                                                       reg_b);
                        }

                        /** @brief Adds depth @p unit of a staged tile to @p acc. */
                        SUSHIBLAS_ALWAYS_INLINE void sum_unit(int stage, int unit, int local_row,
                                                              int local_col,
                                                              float (&acc)[K_IR][K_IC]) const
                            noexcept
                        {
                            Unit reg_a[K_IR];
                            Unit reg_b[K_IC];
                            load_units(stage, unit, local_row, local_col, reg_a, reg_b);
                            Product::add(acc, reg_a, reg_b);
                        }

                        /** @brief Adds a staged tile to @p acc, K-steps in ascending order. */
                        SUSHIBLAS_ALWAYS_INLINE void sum_tile(int stage, int local_row,
                                                              int local_col,
                                                              float (&acc)[K_IR][K_IC]) const
                            noexcept
                        {
                            if constexpr (K_READS_AHEAD && K_PASS_UNROLL >= K_UNITS)
                            {
                                Unit ra[2][K_IR];
                                Unit rb[2][K_IC];
                                load_units(stage, 0, local_row, local_col, ra[0], rb[0]);
                                #pragma unroll
                                for (int kk = 0; kk < K_UNITS; ++kk)
                                {
                                    if (kk + 1 < K_UNITS)
                                        load_units(stage, kk + 1, local_row, local_col,
                                                   ra[(kk + 1) & 1], rb[(kk + 1) & 1]);
                                    Product::add(acc, ra[kk & 1], rb[kk & 1]);
                                }
                            }
                            else if constexpr (K_PASS_UNROLL >= K_UNITS)
                            {
                                #pragma unroll
                                for (int kk = 0; kk < K_UNITS; ++kk)
                                    sum_unit(stage, kk, local_row, local_col, acc);
                            }
                            else if constexpr (K_PASS_UNROLL == 2)
                            {
                                #pragma unroll 2
                                for (int kk = 0; kk < K_UNITS; ++kk)
                                    sum_unit(stage, kk, local_row, local_col, acc);
                            }
                            else
                            {
                                for (int kk = 0; kk < K_UNITS; ++kk)
                                    sum_unit(stage, kk, local_row, local_col, acc);
                            }
                        }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
