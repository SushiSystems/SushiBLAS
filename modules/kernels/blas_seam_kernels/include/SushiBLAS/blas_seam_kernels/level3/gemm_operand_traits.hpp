/**************************************************************************/
/* gemm_operand_traits.hpp                                                */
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
 * @file gemm_operand_traits.hpp
 * @brief Declares GemmOperandTraits, what the GEMM kernels may assume of an operand's access brick.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <SushiBLAS/blas_seam_kernels/extent_index.hpp>
#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_shape.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Describes an access brick the GEMM kernels know nothing of: read by element
         *        through `T at(const T*, int64_t, int64_t) const`, never by vector or fragment.
         * @tparam Access The brick; a new operand kind adds a specialisation and edits nothing.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        template<typename Access>
        struct GemmOperandTraits
        {
            /** @brief Whether whole blocks may be read by 128-bit loads from an origin and offsets. */
            static constexpr bool K_VECTOR_FETCH = false;

            /** @brief Whether the matrix units may load fragments of the operand. */
            static constexpr bool K_MATRIX_FRAGMENTS = false;

            /** @brief Returns whether neighbouring columns of op(X) are neighbouring elements. */
            [[nodiscard]] static constexpr bool rows_contiguous(const Access&) noexcept
            {
                return false;
            }

            /** @brief Returns whether neighbouring rows of op(X) are neighbouring elements. */
            [[nodiscard]] static constexpr bool columns_contiguous(const Access&) noexcept
            {
                return false;
            }

            /** @brief Returns 0: a brick read through at() has no leading dimension. */
            [[nodiscard]] static constexpr int64_t lead(const Access&) noexcept
            {
                return 0;
            }

            /** @brief Returns whether every offset inside a rows x cols block fits in 32 bits. */
            [[nodiscard]] static constexpr bool block_fits_int32(const Access&, int, int) noexcept
            {
                return false;
            }

            /** @brief Returns whether whole tiles of the operand can be staged by 128-bit loads. */
            template<typename T>
            [[nodiscard]] static bool stages_by_vector(const T*, const Access&, int64_t) noexcept
            {
                return false;
            }

            /** @brief Returns 1: an operand read through at() is staged an element a load. */
            template<typename T>
            [[nodiscard]] static int vector_stage_width(const T*, const Access&, int64_t,
                                                        int64_t) noexcept
            {
                return 1;
            }

            /**
             * @brief Returns element (row0 + r, col0 + c) of a block inside the matrix, through at().
             * @pre The whole block lies inside the matrix.
             */
            template<typename T>
            [[nodiscard]] static T load_interior(const T* p, int64_t row0, int64_t col0, int r,
                                                 int c, const Access& s, bool) noexcept
            {
                return s.at(p, row0 + r, col0 + c);
            }
        };

        /**
         * @brief Describes a strided operand: offsets are known, so blocks narrow to 32 bits,
         *        read by vector and load as matrix-unit fragments.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        template<>
        struct GemmOperandTraits<OperandAccess>
        {
            /** @brief Whether whole blocks may be read by 128-bit loads from an origin and offsets. */
            static constexpr bool K_VECTOR_FETCH = true;

            /** @brief Whether the matrix units may load fragments of the operand. */
            static constexpr bool K_MATRIX_FRAGMENTS = true;

            /** @brief Returns whether neighbouring columns of op(X) are neighbouring elements. */
            [[nodiscard]] static constexpr bool rows_contiguous(const OperandAccess& s) noexcept
            {
                return s.col == 1;
            }

            /** @brief Returns whether neighbouring rows of op(X) are neighbouring elements. */
            [[nodiscard]] static constexpr bool columns_contiguous(const OperandAccess& s) noexcept
            {
                return s.row == 1;
            }

            /** @brief Returns the elements between two lines, or 0 when neither axis steps by one. */
            [[nodiscard]] static constexpr int64_t lead(const OperandAccess& s) noexcept
            {
                return Indexing::lead_stride(s.row, s.col);
            }

            /** @brief Returns whether every offset inside a rows x cols block fits in 32 bits. */
            [[nodiscard]] static constexpr bool block_fits_int32(const OperandAccess& s, int rows,
                                                                 int cols) noexcept
            {
                return Indexing::block_fits_int32(s.row, s.col, rows, cols);
            }

            /**
             * @brief Returns whether whole tiles can be staged by 128-bit loads: lanes, no
             *        conjugation, aligned strides and a 16-byte aligned base.
             * @param stride_batch Elements between the operands of two batch entries.
             */
            template<typename T>
            [[nodiscard]] static bool stages_by_vector(const T* p, const OperandAccess& s,
                                                       int64_t stride_batch) noexcept
            {
                constexpr int64_t K_LANES = GemmStagedLanes<T>::K_VALUE;
                constexpr std::uintptr_t K_LOAD_BYTES = 16;
                if (K_LANES == 1 || s.conjugated)
                    return false;

                const int64_t lead = Indexing::lead_stride(s.row, s.col);
                return Indexing::strides_are_aligned(lead, K_LANES, stride_batch, K_LANES) &&
                       reinterpret_cast<std::uintptr_t>(p) % K_LOAD_BYTES == 0;
            }

            /**
             * @brief Returns the elements one staging load of the fast FLOAT32 kernel reads: 4,
             *        2 or 1, the widest that aligns the base, the leading dimension and the batch
             *        stride and divides @p extent, so a load lies wholly inside or past the edge.
             * @param extent Elements of op(X) along the axis whose neighbours are adjacent.
             */
            template<typename T>
            [[nodiscard]] static int vector_stage_width(const T* p, const OperandAccess& s,
                                                        int64_t stride_batch,
                                                        int64_t extent) noexcept
            {
                if (s.conjugated)
                    return 1;
                const int64_t lead = Indexing::lead_stride(s.row, s.col);
                const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(p);
                for (int width = 4; width > 1; width /= 2)
                {
                    const bool aligned =
                        Indexing::strides_are_aligned(lead, width, stride_batch, width) &&
                        base % (sizeof(T) * static_cast<std::size_t>(width)) == 0;
                    if (aligned && extent % width == 0)
                        return width;
                }
                return 1;
            }

            /**
             * @brief Returns the offset of (r, c) inside a block.
             * @param narrow Every offset inside the block fits in 32 bits, which then carry it.
             */
            [[nodiscard]] static int64_t block_offset(const OperandAccess& s, int r, int c,
                                                      bool narrow) noexcept
            {
                if (narrow)
                    return Indexing::narrow_offset(r, c, s.row, s.col);
                return s.index(r, c);
            }

            /**
             * @brief Returns element (row0 + r, col0 + c) of a block inside the matrix.
             * @param narrow Every offset inside the block fits in 32 bits, which then carry it.
             * @pre The whole block lies inside the matrix.
             */
            template<typename T>
            [[nodiscard]] static T load_interior(const T* p, int64_t row0, int64_t col0, int r,
                                                 int c, const OperandAccess& s,
                                                 bool narrow) noexcept
            {
                const T* origin = p + s.index(row0, col0);
                if (!narrow)
                    return conjugate_if(s.conjugated, origin[s.index(r, c)]);
                return conjugate_if(s.conjugated,
                                    origin[Indexing::narrow_offset(r, c, s.row, s.col)]);
            }
        };
    } // namespace Kernels
} // namespace SushiBLAS
