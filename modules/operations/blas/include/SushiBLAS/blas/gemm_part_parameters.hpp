/**************************************************************************/
/* gemm_part_parameters.hpp                                               */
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
 * @file gemm_part_parameters.hpp
 * @brief Declares GemmPart, what one part of a split GEMM reads, and its packing into a split's parameters.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/part_binding.hpp>
#include <SushiBLAS/engine/part_parameters.hpp>

#include <SushiBLAS/blas/gemm_bindings.hpp>
#include <SushiBLAS/blas/gemm_epilogue_binding.hpp>
#include <SushiBLAS/blas/shape_check.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        /// @brief Bits of each extent and leading dimension a part carries.
        inline constexpr unsigned K_GEMM_PART_EXTENT_BITS = 32;

        /// @brief Bits of the slot of each operand a part carries.
        inline constexpr unsigned K_GEMM_PART_SLOT_BITS = 8;

        /// @brief Bits of the element offset of each operand a part carries.
        inline constexpr unsigned K_GEMM_PART_OFFSET_BITS = 32;

        /**
         * @brief Holds everything one part of a split GEMM reads beside its range and its operands.
         * @tparam T The element type of A, B and C.
         * @tparam Epilogue A trivially copyable bare functor, or a BoundGemmEpilogue over one.
         * @see modules/operations/blas/README.md
         */
        template<typename T, typename Epilogue>
        struct GemmPart
        {
            int64_t m = 0;                                      /**< Rows of C. */
            int64_t n = 0;                                      /**< Columns of C. */
            int64_t k = 0;                                      /**< The depth. */
            int64_t lda = 0;                                    /**< Leading dimension of A. */
            int64_t ldb = 0;                                    /**< Leading dimension of B. */
            int64_t ldc = 0;                                    /**< Leading dimension of C. */
            Core::Layout layout = Core::Layout::RowMajor;       /**< The layout of C. */
            Core::Transpose trans_a = Core::Transpose::NoTrans; /**< How A is read. */
            Core::Transpose trans_b = Core::Transpose::NoTrans; /**< How B is read. */
            GemmBindings bindings;                              /**< Where A, B and C sit in the bound operands. */
            T alpha{};                                          /**< The scale of the product. */
            T beta{};                                           /**< The scale of the old C. */
            Epilogue epilogue;                                  /**< The functor applied to each element of C. */
            int64_t batch = 1;                                  /**< Matrices in the batch. */
            int64_t stride_a = 0;                               /**< Elements between two matrices of A. */
            int64_t stride_b = 0;                               /**< Elements between two matrices of B. */
            int64_t stride_c = 0;                               /**< Elements between two matrices of C. */
        };

        namespace Detail
        {
            /** @brief Returns the two bits that name a Transpose. */
            [[nodiscard]] constexpr std::uint64_t transpose_bits(Core::Transpose value) noexcept
            {
                return static_cast<std::uint64_t>(static_cast<std::uint8_t>(value) -
                                                  static_cast<std::uint8_t>(Core::Transpose::NoTrans));
            }

            /** @brief Returns the Transpose two bits name. */
            [[nodiscard]] constexpr Core::Transpose transpose_of(std::uint64_t bits) noexcept
            {
                return static_cast<Core::Transpose>(static_cast<std::uint8_t>(Core::Transpose::NoTrans) + bits);
            }

            /** @brief Appends the slot and the element offset of one operand. */
            template<typename T>
            void put_binding(PartParameterWriter& writer, const OperandBinding& binding)
            {
                put_element_binding<T>(writer, binding, K_GEMM_PART_SLOT_BITS, K_GEMM_PART_OFFSET_BITS);
            }

            /** @brief Reads the slot and the element offset of one operand. */
            template<typename T>
            [[nodiscard]] OperandBinding take_binding(PartParameterReader& reader)
            {
                return take_element_binding<T>(reader, K_GEMM_PART_SLOT_BITS, K_GEMM_PART_OFFSET_BITS);
            }

            /** @brief Holds whether a part carries the bytes of Epilogue; an empty one it can build is not carried. */
            template<typename Epilogue>
            inline constexpr bool K_EPILOGUE_IS_CARRIED =
                !(std::is_empty_v<Epilogue> && std::is_default_constructible_v<Epilogue>);

            /** @brief Packs and reads a bare epilogue: its bytes, or nothing for an empty one. */
            template<typename T, typename Epilogue>
            struct EpiloguePacking
            {
                /** @brief Appends the epilogue. */
                static void put(PartParameterWriter& writer, const Epilogue& epilogue)
                {
                    if constexpr (K_EPILOGUE_IS_CARRIED<Epilogue>)
                        writer.put_bytes(epilogue);
                }

                /** @brief Reads the epilogue put() appended. */
                [[nodiscard]] static Epilogue take(PartParameterReader& reader)
                {
                    if constexpr (K_EPILOGUE_IS_CARRIED<Epilogue>)
                        return reader.take_bytes<Epilogue>();
                    else
                        return Epilogue{};
                }
            };

            /** @brief Packs and reads a bound epilogue: the slot and element offset of each tensor, then the functor. */
            template<typename T, typename Functor, typename... Accesses>
            struct EpiloguePacking<T, BoundGemmEpilogue<Functor, Accesses...>>
            {
                /** @brief Appends each binding, then the functor. */
                static void put(PartParameterWriter& writer, const BoundGemmEpilogue<Functor, Accesses...>& epilogue)
                {
                    for (const OperandBinding& binding : epilogue.bindings())
                        put_binding<T>(writer, binding);
                    EpiloguePacking<T, Functor>::put(writer, epilogue.functor());
                }

                /** @brief Reads the epilogue put() appended. */
                [[nodiscard]] static BoundGemmEpilogue<Functor, Accesses...> take(PartParameterReader& reader)
                {
                    std::array<OperandBinding, sizeof...(Accesses)> bindings{};
                    for (OperandBinding& binding : bindings)
                        binding = take_binding<T>(reader);
                    return BoundGemmEpilogue<Functor, Accesses...>(EpiloguePacking<T, Functor>::take(reader), bindings);
                }
            };
        } // namespace Detail

        /**
         * @brief Returns the parameters of a part of gemm, or nothing when the GEMM does not fit
         *        in them: a batch, a batch stride, an extent or a leading dimension of 2^32 or
         *        more, an operand past slot 255 or 2^32 elements, or a part wider than the
         *        split's words.
         * @see modules/operations/blas/README.md
         */
        template<typename T, typename Epilogue>
        [[nodiscard]] std::optional<std::vector<std::uint64_t>>
        gemm_part_parameters(const GemmPart<T, Epilogue>& gemm)
        {
            static_assert(std::is_trivially_copyable_v<Epilogue>,
                          "Only a trivially copyable epilogue is carried in a split's parameters.");
            PartParameterWriter writer;
            writer.put_count(gemm.m, K_GEMM_PART_EXTENT_BITS)
                .put_count(gemm.n, K_GEMM_PART_EXTENT_BITS)
                .put_count(gemm.k, K_GEMM_PART_EXTENT_BITS)
                .put_count(gemm.lda, K_GEMM_PART_EXTENT_BITS)
                .put_count(gemm.ldb, K_GEMM_PART_EXTENT_BITS)
                .put_count(gemm.ldc, K_GEMM_PART_EXTENT_BITS)
                .put(gemm.layout == Core::Layout::RowMajor ? 1 : 0, 1)
                .put(Detail::transpose_bits(gemm.trans_a), 2)
                .put(Detail::transpose_bits(gemm.trans_b), 2);
            Detail::put_binding<T>(writer, gemm.bindings.a);
            Detail::put_binding<T>(writer, gemm.bindings.b);
            Detail::put_binding<T>(writer, gemm.bindings.c);
            writer.put_bytes(gemm.alpha).put_bytes(gemm.beta);
            Detail::EpiloguePacking<T, Epilogue>::put(writer, gemm.epilogue);
            writer.put(gemm.batch != 1 ? 1 : 0, 1);
            if (gemm.batch != 1)
                writer.put_count(gemm.batch, K_GEMM_PART_EXTENT_BITS)
                    .put_count(gemm.stride_a, K_GEMM_PART_EXTENT_BITS)
                    .put_count(gemm.stride_b, K_GEMM_PART_EXTENT_BITS)
                    .put_count(gemm.stride_c, K_GEMM_PART_EXTENT_BITS);
            if (!writer.fits())
                return std::nullopt;
            return writer.words();
        }

        /**
         * @brief Returns the part gemm_part_parameters packed.
         * @pre parameters came from gemm_part_parameters<T, Epilogue>.
         * @see modules/operations/blas/README.md
         */
        template<typename T, typename Epilogue>
        [[nodiscard]] GemmPart<T, Epilogue>
        read_gemm_part(SushiRuntime::span<const std::uint64_t> parameters)
        {
            PartParameterReader reader(parameters);
            const int64_t m = reader.take_count(K_GEMM_PART_EXTENT_BITS);
            const int64_t n = reader.take_count(K_GEMM_PART_EXTENT_BITS);
            const int64_t k = reader.take_count(K_GEMM_PART_EXTENT_BITS);
            const int64_t lda = reader.take_count(K_GEMM_PART_EXTENT_BITS);
            const int64_t ldb = reader.take_count(K_GEMM_PART_EXTENT_BITS);
            const int64_t ldc = reader.take_count(K_GEMM_PART_EXTENT_BITS);
            const Core::Layout layout = reader.take(1) != 0 ? Core::Layout::RowMajor : Core::Layout::ColumnMajor;
            const Core::Transpose trans_a = Detail::transpose_of(reader.take(2));
            const Core::Transpose trans_b = Detail::transpose_of(reader.take(2));
            GemmBindings bindings;
            bindings.a = Detail::take_binding<T>(reader);
            bindings.b = Detail::take_binding<T>(reader);
            bindings.c = Detail::take_binding<T>(reader);
            const T alpha = reader.take_bytes<T>();
            const T beta = reader.take_bytes<T>();
            const Epilogue epilogue = Detail::EpiloguePacking<T, Epilogue>::take(reader);
            GemmPart<T, Epilogue> part{m, n, k, lda, ldb, ldc, layout, trans_a, trans_b,
                                       bindings, alpha, beta, epilogue};
            if (reader.take(1) != 0)
            {
                part.batch = reader.take_count(K_GEMM_PART_EXTENT_BITS);
                part.stride_a = reader.take_count(K_GEMM_PART_EXTENT_BITS);
                part.stride_b = reader.take_count(K_GEMM_PART_EXTENT_BITS);
                part.stride_c = reader.take_count(K_GEMM_PART_EXTENT_BITS);
            }
            return part;
        }
    } // namespace Dispatch
} // namespace SushiBLAS
