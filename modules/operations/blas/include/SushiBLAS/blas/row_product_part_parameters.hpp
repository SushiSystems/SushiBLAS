/**************************************************************************/
/* row_product_part_parameters.hpp                                        */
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
 * @file row_product_part_parameters.hpp
 * @brief Declares RowProductPart, the shapes each row product packs, and how a part carries them in a split's parameters.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/part_binding.hpp>
#include <SushiBLAS/engine/part_parameters.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        /// @brief Bits of each extent, leading dimension, band width and increment a part carries.
        inline constexpr unsigned K_ROW_PART_EXTENT_BITS = 32;

        /// @brief Bits of the slot of each operand a part carries.
        inline constexpr unsigned K_ROW_PART_SLOT_BITS = 8;

        /// @brief Bits of the element offset of each operand a part carries.
        inline constexpr unsigned K_ROW_PART_OFFSET_BITS = 32;

        /**
         * @brief Holds what every row product y = alpha * op(A) * x + beta * y states: its extents,
         *        increments, layout, transpose and where its operands sit.
         * @see modules/operations/blas/README.md
         */
        struct RowProductGeometry
        {
            int64_t m = 0;                                    /**< Rows of A. */
            int64_t n = 0;                                    /**< Columns of A. */
            int64_t lda = 0;                                  /**< Leading dimension of A as stored. */
            int64_t incx = 1;                                 /**< Distance between entries of x. */
            int64_t incy = 1;                                 /**< Distance between entries of y. */
            Core::Layout layout = Core::Layout::RowMajor;     /**< How A is stored. */
            Core::Transpose trans = Core::Transpose::NoTrans; /**< How A is read. */
            OperandBinding a;                                 /**< Where A sits in the bound operands. */
            OperandBinding x;                                 /**< Where x sits in the bound operands. */
            OperandBinding y;                                 /**< Where y sits in the bound operands. */
        };

        /**
         * @brief Is the shape of a dense A beyond the geometry: nothing.
         * @see modules/operations/blas/README.md
         */
        struct DenseRowShape
        {
            /** @brief Packs nothing. */
            void pack([[maybe_unused]] PartParameterWriter& writer) const noexcept
            {

            }

            /** @brief Returns the shape pack wrote. */
            [[nodiscard]] static DenseRowShape unpack([[maybe_unused]] PartParameterReader& reader) noexcept
            {
                return DenseRowShape{};
            }
        };

        /**
         * @brief Is the shape of a band A beyond the geometry: its sub- and superdiagonals.
         * @see modules/operations/blas/README.md
         */
        struct BandRowShape
        {
            int64_t lower = 0; /**< Subdiagonals of A. */
            int64_t upper = 0; /**< Superdiagonals of A. */

            /** @brief Appends both widths. */
            void pack(PartParameterWriter& writer) const noexcept
            {
                writer.put_count(lower, K_ROW_PART_EXTENT_BITS).put_count(upper, K_ROW_PART_EXTENT_BITS);
            }

            /** @brief Returns the shape pack wrote. */
            [[nodiscard]] static BandRowShape unpack(PartParameterReader& reader) noexcept
            {
                BandRowShape shape;
                shape.lower = reader.take_count(K_ROW_PART_EXTENT_BITS);
                shape.upper = reader.take_count(K_ROW_PART_EXTENT_BITS);
                return shape;
            }
        };

        /**
         * @brief Is the shape of a mirrored A, dense or packed, beyond the geometry: its stored triangle.
         * @see modules/operations/blas/README.md
         */
        struct MirroredRowShape
        {
            Core::Uplo uplo = Core::Uplo::Upper; /**< The stored triangle of A. */

            /** @brief Appends the triangle. */
            void pack(PartParameterWriter& writer) const noexcept
            {
                writer.put(static_cast<std::uint8_t>(uplo), 8);
            }

            /** @brief Returns the shape pack wrote. */
            [[nodiscard]] static MirroredRowShape unpack(PartParameterReader& reader) noexcept
            {
                MirroredRowShape shape;
                shape.uplo = static_cast<Core::Uplo>(reader.take(8));
                return shape;
            }
        };

        /**
         * @brief Is the shape of a mirrored band A beyond the geometry: its stored triangle and
         *        its off-diagonals.
         * @see modules/operations/blas/README.md
         */
        struct MirroredBandRowShape
        {
            Core::Uplo uplo = Core::Uplo::Upper; /**< The stored triangle of A. */
            int64_t k = 0;                       /**< Off-diagonals on each side of A. */

            /** @brief Appends the triangle and the off-diagonals. */
            void pack(PartParameterWriter& writer) const noexcept
            {
                writer.put(static_cast<std::uint8_t>(uplo), 8).put_count(k, K_ROW_PART_EXTENT_BITS);
            }

            /** @brief Returns the shape pack wrote. */
            [[nodiscard]] static MirroredBandRowShape unpack(PartParameterReader& reader) noexcept
            {
                MirroredBandRowShape shape;
                shape.uplo = static_cast<Core::Uplo>(reader.take(8));
                shape.k = reader.take_count(K_ROW_PART_EXTENT_BITS);
                return shape;
            }
        };

        /**
         * @brief Holds everything one part of a split row product reads beside its range.
         * @tparam T The element type of A, x and y.
         * @tparam Shape What the product's brick reads beyond the geometry, with pack and unpack.
         * @see modules/operations/blas/README.md
         */
        template<typename T, typename Shape>
        struct RowProductPart
        {
            RowProductGeometry geometry; /**< The extents, flags and operands. */
            Shape shape;                 /**< The brick's own fields. */
            T alpha{};                   /**< The scale of the product. */
            T beta{};                    /**< The scale of the old y. */
        };

        /**
         * @brief Returns the parameters of a part of a row product, or nothing when it does not
         *        fit them: a field of 2^32 or more or below zero, an operand past slot 255 or
         *        between two elements, or more bits than the runtime's cap on a split's words.
         * @see modules/operations/blas/README.md
         */
        template<typename T, typename Shape>
        [[nodiscard]] std::optional<std::vector<std::uint64_t>>
        row_product_part_parameters(const RowProductPart<T, Shape>& part)
        {
            const RowProductGeometry& g = part.geometry;
            PartParameterWriter writer;
            writer.put(g.layout == Core::Layout::RowMajor ? 1 : 0, 1)
                .put(static_cast<std::uint8_t>(g.trans), 8)
                .put_count(g.m, K_ROW_PART_EXTENT_BITS)
                .put_count(g.n, K_ROW_PART_EXTENT_BITS)
                .put_count(g.lda, K_ROW_PART_EXTENT_BITS)
                .put_count(g.incx, K_ROW_PART_EXTENT_BITS)
                .put_count(g.incy, K_ROW_PART_EXTENT_BITS);
            part.shape.pack(writer);
            for (const OperandBinding* binding : {&g.a, &g.x, &g.y})
                put_element_binding<T>(writer, *binding, K_ROW_PART_SLOT_BITS, K_ROW_PART_OFFSET_BITS);
            writer.put_bytes(part.alpha).put_bytes(part.beta);
            if (!writer.fits())
                return std::nullopt;
            return writer.words();
        }

        /**
         * @brief Returns the part row_product_part_parameters packed.
         * @pre parameters came from row_product_part_parameters<T, Shape>.
         * @see modules/operations/blas/README.md
         */
        template<typename T, typename Shape>
        [[nodiscard]] RowProductPart<T, Shape>
        read_row_product_part(SushiRuntime::span<const std::uint64_t> parameters)
        {
            PartParameterReader reader(parameters);
            RowProductPart<T, Shape> part;
            RowProductGeometry& g = part.geometry;
            g.layout = reader.take(1) != 0 ? Core::Layout::RowMajor : Core::Layout::ColumnMajor;
            g.trans = static_cast<Core::Transpose>(reader.take(8));
            g.m = reader.take_count(K_ROW_PART_EXTENT_BITS);
            g.n = reader.take_count(K_ROW_PART_EXTENT_BITS);
            g.lda = reader.take_count(K_ROW_PART_EXTENT_BITS);
            g.incx = reader.take_count(K_ROW_PART_EXTENT_BITS);
            g.incy = reader.take_count(K_ROW_PART_EXTENT_BITS);
            part.shape = Shape::unpack(reader);
            for (OperandBinding* binding : {&g.a, &g.x, &g.y})
                *binding = take_element_binding<T>(reader, K_ROW_PART_SLOT_BITS, K_ROW_PART_OFFSET_BITS);
            part.alpha = reader.take_bytes<T>();
            part.beta = reader.take_bytes<T>();
            return part;
        }
    } // namespace Dispatch
} // namespace SushiBLAS
