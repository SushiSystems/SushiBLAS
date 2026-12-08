/**************************************************************************/
/* rank_update_part_parameters.hpp                                        */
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
 * @file rank_update_part_parameters.hpp
 * @brief Declares RankUpdatePart, the shapes each rank update packs, and how a part carries them in a split's parameters.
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

#include <SushiBLAS/blas/row_product_part_parameters.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        /**
         * @brief Holds what every rank update A += term states: the extents of A, the
         *        increments, the layout and where its operands sit.
         * @see modules/operations/blas/README.md
         */
        struct RankUpdateGeometry
        {
            int64_t m = 0;                                /**< Rows of A. */
            int64_t n = 0;                                /**< Columns of A. */
            int64_t lda = 0;                              /**< Leading dimension of A as stored. */
            int64_t incx = 1;                             /**< Distance between entries of x. */
            int64_t incy = 1;                             /**< Distance between entries of y. */
            Core::Layout layout = Core::Layout::RowMajor; /**< How A is stored. */
            OperandBinding a;                             /**< Where A sits in the bound operands. */
            OperandBinding x;                             /**< Where x sits in the bound operands. */
            OperandBinding y;                             /**< Where y sits; x again for SYR and HER. */
        };

        /**
         * @brief Is the shape of a rank update over every cell of A beyond the geometry: nothing.
         * @see modules/operations/blas/README.md
         */
        struct GeneralUpdateShape
        {
            /** @brief Packs nothing. */
            void pack([[maybe_unused]] PartParameterWriter& writer) const noexcept
            {

            }

            /** @brief Returns the shape pack wrote. */
            [[nodiscard]] static GeneralUpdateShape unpack([[maybe_unused]] PartParameterReader& reader) noexcept
            {
                return GeneralUpdateShape{};
            }
        };

        /**
         * @brief Is the shape of a rank update over one triangle of A beyond the geometry: the triangle.
         * @see modules/operations/blas/README.md
         */
        struct TriangleUpdateShape
        {
            Core::Uplo uplo = Core::Uplo::Lower; /**< The triangle updated. */

            /** @brief Appends the triangle. */
            void pack(PartParameterWriter& writer) const noexcept
            {
                writer.put(static_cast<std::uint8_t>(uplo), 8);
            }

            /** @brief Returns the shape pack wrote. */
            [[nodiscard]] static TriangleUpdateShape unpack(PartParameterReader& reader) noexcept
            {
                TriangleUpdateShape shape;
                shape.uplo = static_cast<Core::Uplo>(reader.take(8));
                return shape;
            }
        };

        /**
         * @brief Holds everything one part of a split rank update reads beside its range.
         * @tparam T The element type of A, x and y.
         * @tparam Scalar The type of alpha: T, or the real component type of T for HER.
         * @tparam Shape What the update's cells read beyond the geometry, with pack and unpack.
         * @see modules/operations/blas/README.md
         */
        template<typename T, typename Scalar, typename Shape>
        struct RankUpdatePart
        {
            RankUpdateGeometry geometry; /**< The extents, flags and operands. */
            Shape shape;                 /**< The cells' own fields. */
            Scalar alpha{};              /**< The scale of the term. */
        };

        /**
         * @brief Returns the parameters of a part of a rank update, or nothing when it does not
         *        fit them: a field of 2^32 or more or below zero, an operand past slot 255 or
         *        between two elements, or more bits than the runtime's cap on a split's words.
         * @see modules/operations/blas/README.md
         */
        template<typename T, typename Scalar, typename Shape>
        [[nodiscard]] std::optional<std::vector<std::uint64_t>>
        rank_update_part_parameters(const RankUpdatePart<T, Scalar, Shape>& part)
        {
            const RankUpdateGeometry& g = part.geometry;
            PartParameterWriter writer;
            writer.put(g.layout == Core::Layout::RowMajor ? 1 : 0, 1)
                .put_count(g.m, K_ROW_PART_EXTENT_BITS)
                .put_count(g.n, K_ROW_PART_EXTENT_BITS)
                .put_count(g.lda, K_ROW_PART_EXTENT_BITS)
                .put_count(g.incx, K_ROW_PART_EXTENT_BITS)
                .put_count(g.incy, K_ROW_PART_EXTENT_BITS);
            part.shape.pack(writer);
            for (const OperandBinding* binding : {&g.a, &g.x, &g.y})
                put_element_binding<T>(writer, *binding, K_ROW_PART_SLOT_BITS, K_ROW_PART_OFFSET_BITS);
            writer.put_bytes(part.alpha);
            if (!writer.fits())
                return std::nullopt;
            return writer.words();
        }

        /**
         * @brief Returns the part rank_update_part_parameters packed.
         * @pre parameters came from rank_update_part_parameters<T, Scalar, Shape>.
         * @see modules/operations/blas/README.md
         */
        template<typename T, typename Scalar, typename Shape>
        [[nodiscard]] RankUpdatePart<T, Scalar, Shape>
        read_rank_update_part(SushiRuntime::span<const std::uint64_t> parameters)
        {
            PartParameterReader reader(parameters);
            RankUpdatePart<T, Scalar, Shape> part;
            RankUpdateGeometry& g = part.geometry;
            g.layout = reader.take(1) != 0 ? Core::Layout::RowMajor : Core::Layout::ColumnMajor;
            g.m = reader.take_count(K_ROW_PART_EXTENT_BITS);
            g.n = reader.take_count(K_ROW_PART_EXTENT_BITS);
            g.lda = reader.take_count(K_ROW_PART_EXTENT_BITS);
            g.incx = reader.take_count(K_ROW_PART_EXTENT_BITS);
            g.incy = reader.take_count(K_ROW_PART_EXTENT_BITS);
            part.shape = Shape::unpack(reader);
            for (OperandBinding* binding : {&g.a, &g.x, &g.y})
                *binding = take_element_binding<T>(reader, K_ROW_PART_SLOT_BITS, K_ROW_PART_OFFSET_BITS);
            part.alpha = reader.take_bytes<Scalar>();
            return part;
        }
    } // namespace Dispatch
} // namespace SushiBLAS
