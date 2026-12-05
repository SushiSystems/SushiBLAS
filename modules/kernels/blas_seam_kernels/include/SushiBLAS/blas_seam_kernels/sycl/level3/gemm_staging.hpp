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

#include <SushiBLAS/blas_seam_kernels/extent_index.hpp>
#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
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
                [[nodiscard]] inline T load_operand(const T* p, int64_t row, int64_t col,
                                                    int64_t rows, int64_t cols,
                                                    const Access& s) noexcept
                {
                    if (row >= rows || col >= cols)
                        return T(0);
                    return s.at(p, row, col);
                }

                /// @brief Returns whether neighbouring columns of op(X) are neighbouring elements.
                [[nodiscard]] inline constexpr bool has_contiguous_rows(
                    const OperandAccess& access) noexcept
                {
                    return access.col == 1;
                }

                /// @brief Returns false: a row read through another brick is not known contiguous.
                template<typename Access>
                [[nodiscard]] inline constexpr bool has_contiguous_rows(const Access&) noexcept
                {
                    return false;
                }

                /// @brief Returns whether neighbouring rows of op(X) are neighbouring elements.
                [[nodiscard]] inline constexpr bool has_contiguous_columns(
                    const OperandAccess& access) noexcept
                {
                    return access.row == 1;
                }

                /// @brief Returns false: a column read through another brick is not known contiguous.
                template<typename Access>
                [[nodiscard]] inline constexpr bool has_contiguous_columns(const Access&) noexcept
                {
                    return false;
                }

                /**
                 * @brief Returns element (row0 + r, col0 + c) of an inside block through at().
                 * @pre The whole block lies inside the matrix.
                 */
                template<typename T, typename Access>
                [[nodiscard]] inline T load_interior(const T* p, int64_t row0, int64_t col0, int r,
                                                     int c, const Access& s, bool) noexcept
                {
                    return s.at(p, row0 + r, col0 + c);
                }

                /**
                 * @brief Returns element (row0 + r, col0 + c) of a block inside the matrix.
                 * @param narrow Every offset inside the block fits in 32 bits, which then carry it.
                 * @pre The whole block lies inside the matrix.
                 */
                template<typename T>
                [[nodiscard]] inline T load_interior(const T* p, int64_t row0, int64_t col0, int r,
                                                     int c, const OperandAccess& s,
                                                     bool narrow) noexcept
                {
                    const T* origin = p + s.index(row0, col0);
                    if (!narrow)
                        return conjugate_if(s.conjugated, origin[s.index(r, c)]);
                    return conjugate_if(s.conjugated,
                                        origin[Indexing::narrow_offset(r, c, s.row, s.col)]);
                }

                /// @brief Returns whether every offset inside a rows x cols block fits in 32 bits.
                [[nodiscard]] inline constexpr bool block_fits_int32(const OperandAccess& s,
                                                                     int rows, int cols) noexcept
                {
                    return Indexing::block_fits_int32(s.row, s.col, rows, cols);
                }

                /// @brief Holds the lanes of one 128-bit load of T; 1 marks a type read by element.
                template<typename T>
                struct StagedLanes
                {
                    /** @brief Elements one load reads. */
                    static constexpr int K_VALUE = GemmVectorLanes<T>::K_VALUE;
                };

                /**
                 * @brief Returns whether whole tiles of an operand can be staged by 128-bit loads.
                 * @param stride_batch Elements between the operands of two batch entries.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T>
                [[nodiscard]] inline bool stages_by_vector(const T* p, const OperandAccess& s,
                                                           int64_t stride_batch) noexcept
                {
                    constexpr int64_t K_LANES = StagedLanes<T>::K_VALUE;
                    constexpr std::uintptr_t K_LOAD_BYTES = 16;
                    if (K_LANES == 1 || s.conjugated)
                        return false;

                    const int64_t lead = Indexing::lead_stride(s.row, s.col);
                    return Indexing::strides_are_aligned(lead, K_LANES, stride_batch, K_LANES) &&
                           reinterpret_cast<std::uintptr_t>(p) % K_LOAD_BYTES == 0;
                }

                /// @brief Returns false: a brick other than OperandAccess is staged by element.
                template<typename T, typename Access>
                [[nodiscard]] inline bool stages_by_vector(const T*, const Access&,
                                                           int64_t) noexcept
                {
                    return false;
                }

                /**
                 * @brief Returns the StagedLanes<T> elements that start at p, in one load.
                 * @pre p is 16-byte aligned and points into global memory.
                 */
                template<typename T>
                [[nodiscard]] inline sycl::vec<T, StagedLanes<T>::K_VALUE> load_lanes(
                    const T* p) noexcept
                {
                    using sycl::access::address_space;
                    sycl::vec<T, StagedLanes<T>::K_VALUE> lanes;
                    lanes.load(0, sycl::address_space_cast<address_space::global_space,
                                                           sycl::access::decorated::no>(p));
                    return lanes;
                }

                /// @brief Returns false: a brick other than OperandAccess has no offsets to narrow.
                template<typename Access>
                [[nodiscard]] inline constexpr bool block_fits_int32(const Access&, int,
                                                                     int) noexcept
                {
                    return false;
                }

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
                    return StagePlan{has_contiguous_columns(s), block_fits_int32(s, Rows, Cols),
                                     stages_by_vector(p, s, stride_batch)};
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
                    static void store(const Tile& tile, int offset, T value) noexcept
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
                    static void store_run(const Tile& tile, int offset, const T* values) noexcept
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
                    static void load(const Tile& tile, int offset, T* out) noexcept
                    {
                        if constexpr (F > 1)
                        {
                            const Element lanes = tile[offset / F];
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

                    /** @brief Returns the tile offset of element (r, c) of the block. */
                    [[nodiscard]] static int offset_of(int r, int c) noexcept
                    {
                        return Transposed ? static_cast<int>(Indexing::row_major_offset(c, Ld, r))
                                          : static_cast<int>(Indexing::row_major_offset(r, Ld, c));
                    }

                    /** @brief Writes value as element (r, c) of the staged block. */
                    void operator()(int r, int c, T value) const noexcept
                    {
                        LocalFragment<T, F>::store(tile, offset_of(r, c), value);
                    }

                    /**
                     * @brief Writes Lanes neighbouring elements of the block from (r, c), down a
                     *        column when along_rows, else along a row.
                     * @pre The run starts on a multiple of Lanes along its axis.
                     */
                    template<int Lanes>
                    void run(int r, int c, bool along_rows, const T* values) const noexcept
                    {
                        static_assert(Lanes % F == 0, "a run splits into whole fragments");

                        // A run along the axis the tile stores contiguously is whole fragments.
                        if (along_rows == Transposed)
                        {
                            const int offset = offset_of(r, c);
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
                    /** @brief Elements one 128-bit load reads; 1 for a type read by element. */
                    static constexpr int K_LANES = StagedLanes<T>::K_VALUE;

                    /** @brief Elements of the block one work-item holds. */
                    static constexpr int K_ELEMENTS = Rows * Cols / Items;

                    /** @brief Loads of K_LANES elements that read the share. */
                    static constexpr int K_LOADS = K_ELEMENTS / K_LANES;

                    static_assert(Rows * Cols % Items == 0 && K_ELEMENTS % K_LANES == 0,
                                  "every work-item holds the same whole loads of a block");

                    T values[K_ELEMENTS];   /**< Load i fills values[i * K_LANES] onwards. */
                    bool by_vector = false; /**< Whether the share was read by 128-bit loads. */
                };

                /**
                 * @brief Returns the offset of (r, c) inside a block of an OperandAccess operand.
                 * @param narrow Every offset inside the block fits in 32 bits, which then carry it.
                 */
                [[nodiscard]] inline int64_t block_offset(const OperandAccess& s, int r, int c,
                                                          bool narrow) noexcept
                {
                    if (narrow)
                        return Indexing::narrow_offset(r, c, s.row, s.col);
                    return s.index(r, c);
                }

                /**
                 * @brief Reads a work-item's share of the Rows x Cols block of op(X) at
                 *        (row0, col0) from global memory.
                 * @param linear The work-item's linear id in a group of Items work-items.
                 * @param rows The extent of op(X) down its rows, as cols is across its columns.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<int Rows, int Cols, int Items, typename T, typename Access>
                inline void fetch_block(StagedShare<T, Rows, Cols, Items>& share, int linear,
                                        const T* p, int64_t row0, int64_t col0, int64_t rows,
                                        int64_t cols, const Access& s,
                                        const StagePlan& plan) noexcept
                {
                    using Share = StagedShare<T, Rows, Cols, Items>;

                    // Whether the block is whole is the same for every work-item of the group.
                    const bool full = Indexing::block_is_whole(row0, col0, Rows, Cols, rows, cols);
                    share.by_vector = false;

                    if constexpr (Share::K_LANES > 1 && std::is_same<Access, OperandAccess>::value)
                    {
                        static_assert(Rows % Share::K_LANES == 0 && Cols % Share::K_LANES == 0,
                                      "a staged block must split into whole 128-bit loads");
                        if (full && plan.vector)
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
                                const auto loaded = load_lanes(
                                    origin + block_offset(s, static_cast<int>(at.row),
                                                          static_cast<int>(at.col), plan.narrow));
                                #pragma unroll
                                for (int l = 0; l < Share::K_LANES; ++l)
                                    share.values[i * Share::K_LANES + l] = loaded[l];
                            }
                            return;
                        }
                    }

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

                /**
                 * @brief Writes a share fetch_block read into the local tile, each element where
                 *        its place in the block puts it.
                 * @param write Writes element (r, c) of the block, or a run of them, into the tile.
                 * @pre share was filled by fetch_block with the same linear id and plan.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<int Rows, int Cols, int Items, typename T, typename Writer>
                inline void deposit_block(const Writer& write,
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

                    #pragma unroll
                    for (int i = 0; i < Share::K_ELEMENTS; ++i)
                    {
                        const Indexing::GridCoord at = Indexing::stage_coord(
                            linear + i * Items, Rows, Cols, plan.columns_contiguous);
                        write(static_cast<int>(at.row), static_cast<int>(at.col), share.values[i]);
                    }
                }

            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
