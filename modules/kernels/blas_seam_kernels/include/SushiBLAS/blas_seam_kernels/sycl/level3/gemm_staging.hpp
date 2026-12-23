/**************************************************************************/
/* gemm_staging.hpp                                                       */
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
/*                                                                        */
/* Tiling ported from portBLAS, Copyright (C) Codeplay Software Limited   */
/* Apache-2.0, see NOTICE.md                                              */
/**************************************************************************/

/**
 * @file gemm_staging.hpp
 * @brief Declares how the GEMM kernels load operand elements and stage them into local tiles.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/blas_seam_kernels/extent_index.hpp>
#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_operand_traits.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_shape.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Returns one operand element, or zero for coordinates outside the matrix.
                 * @tparam Access Brick with `T at(const T*, int64_t, int64_t) const`, such as
                 *         OperandAccess or SymmetricAccess.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename Access>
                [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE inline T load_operand(
                    const T* p, int64_t row, int64_t col,
                    int64_t rows, int64_t cols,
                    const Access& s) noexcept
                {
                    if (row >= rows || col >= cols)
                        return T(0);
                    return s.at(p, row, col);
                }

                /// @brief Returns whether neighbouring columns of op(X) are neighbouring elements.
                template<typename Access>
                [[nodiscard]] inline constexpr bool has_contiguous_rows(const Access& access) noexcept
                {
                    return GemmOperandTraits<Access>::rows_contiguous(access);
                }

                /// @brief Returns whether neighbouring rows of op(X) are neighbouring elements.
                template<typename Access>
                [[nodiscard]] inline constexpr bool has_contiguous_columns(
                    const Access& access) noexcept
                {
                    return GemmOperandTraits<Access>::columns_contiguous(access);
                }

                /**
                 * @brief Returns element (row0 + r, col0 + c) of a block inside the matrix.
                 * @param narrow Every offset inside the block fits in 32 bits, which then carry it.
                 * @pre The whole block lies inside the matrix.
                 */
                template<typename T, typename Access>
                [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE inline T load_interior(
                    const T* p, int64_t row0, int64_t col0, int r,
                    int c, const Access& s, bool narrow) noexcept
                {
                    return GemmOperandTraits<Access>::load_interior(p, row0, col0, r, c, s, narrow);
                }

                /// @brief Holds the lanes of one 128-bit load of T; 1 marks a type read by element.
                template<typename T>
                struct StagedLanes
                {
                    /** @brief Elements one load reads. */
                    static constexpr int K_VALUE = GemmStagedLanes<T>::K_VALUE;
                };


                /**
                 * @brief Holds how fetch_block reads one operand, decided on the host.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                struct StagePlan
                {
                    bool columns_contiguous = false; /**< Neighbouring rows are adjacent. */
                    bool narrow = false;             /**< Offsets inside a block fit 32 bits. */
                    bool vector = false;             /**< Whole blocks take 128-bit loads. */
                };

                /// @brief Returns the StagePlan of an operand staged in Rows x Cols blocks.
                template<int Rows, int Cols, typename T, typename Access>
                [[nodiscard]] inline StagePlan stage_plan(const T* p, const Access& s,
                                                          int64_t stride_batch) noexcept
                {
                    using Traits = GemmOperandTraits<Access>;
                    return StagePlan{Traits::columns_contiguous(s),
                                     Traits::block_fits_int32(s, Rows, Cols),
                                     Traits::stages_by_vector(p, s, stride_batch)};
                }

                /**
                 * @brief Reads and writes the elements of a local tile whose rows are split into
                 *        fragments of F neighbouring elements, read by one load each.
                 * @tparam F A power of two; 1 stores plain elements.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, int F>
                struct LocalFragment
                {
                    /** @brief The element type of the local accessor that holds the tile. */
                    using Element = std::conditional_t<(F > 1), sycl::vec<T, F>, T>;

                    /** @brief Writes value at element offset of the tile. */
                    template<typename Tile>
                    SUSHIBLAS_ALWAYS_INLINE static void store(const Tile& tile, int offset,
                                                              T value) noexcept
                    {
                        if constexpr (F > 1)
                            tile[offset / F][offset % F] = value;
                        else
                            tile[offset] = value;
                    }

                    /**
                     * @brief Writes the F elements at values as the fragment at element offset.
                     * @pre offset is a multiple of F.
                     */
                    template<typename Tile>
                    SUSHIBLAS_ALWAYS_INLINE static void store_run(const Tile& tile, int offset,
                                                                  const T* values) noexcept
                    {
                        if constexpr (F > 1)
                        {
                            Element lanes;
                            #pragma unroll
                            for (int l = 0; l < F; ++l)
                                lanes[l] = values[l];
                            tile[offset / F] = lanes;
                        }
                        else
                        {
                            tile[offset] = values[0];
                        }
                    }

                    /**
                     * @brief Copies the F elements at element offset of the tile into out.
                     * @pre offset is a multiple of F.
                     */
                    template<typename Tile>
                    SUSHIBLAS_ALWAYS_INLINE static void load(const Tile& tile, int offset,
                                                             T* out) noexcept
                    {
                        if constexpr (F > 1)
                        {
                            const Element lanes = tile[offset / F];
                            #pragma unroll
                            for (int l = 0; l < F; ++l)
                                out[l] = lanes[l];
                        }
                        else
                        {
                            out[0] = tile[offset];
                        }
                    }
                };

                /**
                 * @brief Writes element (r, c) of a staged block into a local tile of leading
                 *        dimension Ld, row by row, or column by column when Transposed.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, int F, int Ld, bool Transposed, typename Tile>
                struct TileWriter
                {
                    /** @brief The local tile written. */
                    Tile tile;

                    /** @brief Element offset of the active stage inside @ref tile (multiple of F). */
                    int stage_offset = 0;

                    /** @brief Returns the tile offset of element (r, c) of the block. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static int offset_of(int r, int c) noexcept
                    {
                        return Transposed ? static_cast<int>(Indexing::row_major_offset(c, Ld, r))
                                          : static_cast<int>(Indexing::row_major_offset(r, Ld, c));
                    }

                    /** @brief Writes value as element (r, c) of the staged block. */
                    SUSHIBLAS_ALWAYS_INLINE void operator()(int r, int c, T value) const noexcept
                    {
                        LocalFragment<T, F>::store(tile, stage_offset + offset_of(r, c), value);
                    }

                    /**
                     * @brief Writes Lanes neighbouring elements of the block from (r, c), down a
                     *        column when along_rows, else along a row.
                     * @pre The run starts on a multiple of Lanes along its axis.
                     */
                    template<int Lanes>
                    SUSHIBLAS_ALWAYS_INLINE void run(int r, int c, bool along_rows,
                                                     const T* values) const noexcept
                    {
                        static_assert(Lanes % F == 0, "a run splits into whole fragments");

                        // A run along the axis the tile stores contiguously is whole fragments.
                        if (along_rows == Transposed)
                        {
                            const int offset = stage_offset + offset_of(r, c);
                            #pragma unroll
                            for (int f = 0; f < Lanes; f += F)
                                LocalFragment<T, F>::store_run(tile, offset + f, values + f);
                            return;
                        }

                        #pragma unroll
                        for (int l = 0; l < Lanes; ++l)
                        {
                            if (along_rows)
                                (*this)(r + l, c, values[l]);
                            else
                                (*this)(r, c + l, values[l]);
                        }
                    }
                };

                /**
                 * @brief Holds one work-item's share of a Rows x Cols block, read from global
                 *        memory and not yet written to the local tile.
                 * @tparam Items Work-items of the group that share the block.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, int Rows, int Cols, int Items>
                struct StagedShare
                {
                    /** @brief Elements of the block one work-item holds. */
                    static constexpr int K_ELEMENTS = Rows * Cols / Items;

                    /**
                     * @brief Elements one 128-bit load reads; 1 for a type read by element, or
                     *        when the block or the share does not split into whole loads.
                     */
                    static constexpr int K_LANES =
                        (K_ELEMENTS % StagedLanes<T>::K_VALUE == 0 &&
                         Rows % StagedLanes<T>::K_VALUE == 0 &&
                         Cols % StagedLanes<T>::K_VALUE == 0)
                            ? StagedLanes<T>::K_VALUE
                            : 1;

                    /** @brief Loads of K_LANES elements that read the share. */
                    static constexpr int K_LOADS = K_ELEMENTS / K_LANES;

                    static_assert(Rows * Cols % Items == 0 && K_ELEMENTS % K_LANES == 0,
                                  "every work-item holds the same whole loads of a block");

                    T values[K_ELEMENTS];   /**< Load i fills values[i * K_LANES] onwards. */
                    bool by_vector = false; /**< Whether the share was read by 128-bit loads. */
                };

                /**
                 * @brief Reads a work-item's share of the Rows x Cols block of op(X) at
                 *        (row0, col0) from global memory.
                 * @tparam Fetch A fetch of gemm_tile_fetch.hpp; its load_lanes reads one 128-bit load.
                 * @param linear The work-item's linear id in a group of Items work-items.
                 * @param rows The extent of op(X) down its rows, as cols is across its columns.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename Fetch, int Rows, int Cols, int Items, typename T, typename Access>
                SUSHIBLAS_ALWAYS_INLINE inline void fetch_block(
                    StagedShare<T, Rows, Cols, Items>& share, int linear,
                    const T* p, int64_t row0, int64_t col0, int64_t rows,
                    int64_t cols, const Access& s,
                    const StagePlan& plan) noexcept
                {
                    using Share = StagedShare<T, Rows, Cols, Items>;

                    // Whether the block is whole is the same for every work-item of the group.
                    const bool full = Indexing::block_is_whole(row0, col0, Rows, Cols, rows, cols);
                    share.by_vector = false;

                    if constexpr (Share::K_LANES > 1 && GemmOperandTraits<Access>::K_VECTOR_FETCH)
                    {
                        static_assert(Rows % Share::K_LANES == 0 && Cols % Share::K_LANES == 0,
                                      "a staged block must split into whole 128-bit loads");
                        const bool vector_axis_whole = plan.columns_contiguous
                                                           ? (row0 + Rows <= rows)
                                                           : (col0 + Cols <= cols);
                        if (vector_axis_whole && plan.vector)
                        {
                            share.by_vector = true;
                            const T* origin = p + s.index(row0, col0);

                            // One load takes K_LANES rows of a column, or K_LANES columns of a row.
                            #pragma unroll
                            for (int i = 0; i < Share::K_LOADS; ++i)
                            {
                                const Indexing::GridCoord at = Indexing::stage_vector_coord(
                                    linear + i * Items, Rows, Cols, Share::K_LANES,
                                    plan.columns_contiguous);
                                const bool line_in_bounds = full ||
                                    (plan.columns_contiguous ? (col0 + at.col < cols)
                                                             : (row0 + at.row < rows));
                                if (line_in_bounds)
                                {
                                    Fetch::template load_lanes<Share::K_LANES>(
                                        origin + GemmOperandTraits<Access>::block_offset(
                                                     s, static_cast<int>(at.row),
                                                     static_cast<int>(at.col), plan.narrow),
                                        share.values + i * Share::K_LANES);
                                }
                                else
                                {
                                    #pragma unroll
                                    for (int l = 0; l < Share::K_LANES; ++l)
                                        share.values[i * Share::K_LANES + l] = T(0);
                                }
                            }
                            return;
                        }
                    }

                    if constexpr (Share::K_ELEMENTS <= 8)
                    {
                        #pragma unroll
                        for (int i = 0; i < Share::K_ELEMENTS; ++i)
                        {
                            const Indexing::GridCoord at = Indexing::stage_coord(
                                linear + i * Items, Rows, Cols, plan.columns_contiguous);
                            const int r = static_cast<int>(at.row);
                            const int c = static_cast<int>(at.col);
                            share.values[i] = full
                                ? load_interior(p, row0, col0, r, c, s, plan.narrow)
                                : load_operand(p, row0 + r, col0 + c, rows, cols, s);
                        }
                    }
                    else
                    {
                        for (int i = 0; i < Share::K_ELEMENTS; ++i)
                        {
                            const Indexing::GridCoord at = Indexing::stage_coord(
                                linear + i * Items, Rows, Cols, plan.columns_contiguous);
                            const int r = static_cast<int>(at.row);
                            const int c = static_cast<int>(at.col);
                            share.values[i] = full
                                ? load_interior(p, row0, col0, r, c, s, plan.narrow)
                                : load_operand(p, row0 + r, col0 + c, rows, cols, s);
                        }
                    }
                }

                /**
                 * @brief Writes a share fetch_block read into the local tile, each element where
                 *        its place in the block puts it.
                 * @param write Writes element (r, c) of the block, or a run of them, into the tile.
                 * @pre share was filled by fetch_block with the same linear id and plan.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<int Rows, int Cols, int Items, typename T, typename Writer>
                SUSHIBLAS_ALWAYS_INLINE inline void deposit_block(
                    const Writer& write,
                    const StagedShare<T, Rows, Cols, Items>& share,
                    int linear, const StagePlan& plan) noexcept
                {
                    using Share = StagedShare<T, Rows, Cols, Items>;

                    if constexpr (Share::K_LANES > 1)
                    {
                        if (share.by_vector)
                        {
                            #pragma unroll
                            for (int i = 0; i < Share::K_LOADS; ++i)
                            {
                                const Indexing::GridCoord at = Indexing::stage_vector_coord(
                                    linear + i * Items, Rows, Cols, Share::K_LANES,
                                    plan.columns_contiguous);
                                write.template run<Share::K_LANES>(
                                    static_cast<int>(at.row), static_cast<int>(at.col),
                                    plan.columns_contiguous,
                                    share.values + i * Share::K_LANES);
                            }
                            return;
                        }
                    }

                    if constexpr (Share::K_ELEMENTS <= 8)
                    {
                        #pragma unroll
                        for (int i = 0; i < Share::K_ELEMENTS; ++i)
                        {
                            const Indexing::GridCoord at = Indexing::stage_coord(
                                linear + i * Items, Rows, Cols, plan.columns_contiguous);
                            write(static_cast<int>(at.row), static_cast<int>(at.col),
                                  share.values[i]);
                        }
                    }
                    else
                    {
                        for (int i = 0; i < Share::K_ELEMENTS; ++i)
                        {
                            const Indexing::GridCoord at = Indexing::stage_coord(
                                linear + i * Items, Rows, Cols, plan.columns_contiguous);
                            write(static_cast<int>(at.row), static_cast<int>(at.col),
                                  share.values[i]);
                        }
                    }
                }

            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
