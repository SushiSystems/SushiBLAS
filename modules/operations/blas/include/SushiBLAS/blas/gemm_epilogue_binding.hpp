/**************************************************************************/
/* gemm_epilogue_binding.hpp                                              */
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
 * @file gemm_epilogue_binding.hpp
 * @brief Declares the bound and the resolved GEMM epilogue, which hand a functor the addresses of
 *        the operands it declared on the device the task runs on.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <tuple>
#include <cstddef>
#include <cstdint>
#include <utility>

#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/channel_bias_epilogue.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        namespace Detail
        {
            /** @brief Names an epilogue operand the functor reads, handed as `const T*`. */
            struct EpilogueRead
            {

            };

            /** @brief Names an epilogue operand the functor writes, handed as `T*`. */
            struct EpilogueWrite
            {

            };

            /** @brief Names the pointer an epilogue operand hands a functor whose elements are T. */
            template<typename Access, typename T>
            struct EpiloguePointer;

            /** @brief Hands a read operand as `const T*`. */
            template<typename T>
            struct EpiloguePointer<EpilogueRead, T>
            {
                /** @brief The pointer type. */
                using type = const T*;
            };

            /** @brief Hands a written operand as `T*`. */
            template<typename T>
            struct EpiloguePointer<EpilogueWrite, T>
            {
                /** @brief The pointer type. */
                using type = T*;
            };
        } // namespace Detail

        /**
         * @brief Holds an epilogue functor and the address of each operand it declared on the
         *        device the task runs on; this is what a GEMM kernel captures.
         * @tparam Epilogue Callable `(T value, int64_t row, int64_t col, pointers...) -> T`, one
         *         pointer per declared operand in declaration order.
         * @tparam Accesses One Detail::EpilogueRead or Detail::EpilogueWrite per operand.
         * @see modules/operations/blas/README.md
         */
        template<typename Epilogue, typename... Accesses>
        class ResolvedGemmEpilogue final
        {
            public:
                /** @brief Stores the functor and the address of each declared operand. */
                ResolvedGemmEpilogue(Epilogue epilogue,
                                     const std::array<void*, sizeof...(Accesses)>& addresses)
                    : epilogue_(std::move(epilogue)), addresses_(addresses)
                {

                }

                /** @brief Calls the functor on one element of C, then one pointer per operand. */
                template<typename T>
                auto operator()(T value, std::int64_t row, std::int64_t col) const
                {
                    return call(value, row, col, std::index_sequence_for<Accesses...>{});
                }

            private:
                /** @brief Names the pointer type of operand K for element type T. */
                template<std::size_t K, typename T>
                using Pointer = typename Detail::EpiloguePointer<
                    std::tuple_element_t<K, std::tuple<Accesses...>>, T>::type;

                /** @brief Expands the operand pointers after the element and its position. */
                template<typename T, std::size_t... K>
                auto call(T value, std::int64_t row, std::int64_t col,
                          std::index_sequence<K...>) const
                {
                    return epilogue_(value, row, col, static_cast<Pointer<K, T>>(addresses_[K])...);
                }

                /// @brief The epilogue functor.
                Epilogue epilogue_;

                /// @brief The address of each declared operand, in declaration order.
                std::array<void*, sizeof...(Accesses)> addresses_;
        };

        /**
         * @brief Holds an epilogue functor and the binding of each operand it declared; this is
         *        what a GEMM task holds until the run hands it the operands it bound.
         * @see modules/operations/blas/README.md
         */
        template<typename Epilogue, typename... Accesses>
        class BoundGemmEpilogue final
        {
            public:
                /** @brief Stores the functor and the binding of each declared operand. */
                BoundGemmEpilogue(Epilogue epilogue,
                                  const std::array<OperandBinding, sizeof...(Accesses)>& bindings)
                    : epilogue_(std::move(epilogue)), bindings_(bindings)
                {

                }

                /**
                 * @brief Returns the functor with the address of each operand in operands.
                 * @throws std::runtime_error when operands refuses a slot.
                 */
                [[nodiscard]] ResolvedGemmEpilogue<Epilogue, Accesses...> resolve(
                    const SushiRuntime::BoundOperands& operands) const
                {
                    std::array<void*, sizeof...(Accesses)> addresses{};
                    for (std::size_t k = 0; k < sizeof...(Accesses); ++k)
                        addresses[k] = operand_address<std::byte>(operands, bindings_[k]);
                    return ResolvedGemmEpilogue<Epilogue, Accesses...>(epilogue_, addresses);
                }

                /** @brief Returns the functor. */
                [[nodiscard]] const Epilogue& functor() const noexcept
                {
                    return epilogue_;
                }

                /** @brief Returns the slot and offset of each declared operand, in declaration order. */
                [[nodiscard]] const std::array<OperandBinding, sizeof...(Accesses)>& bindings() const noexcept
                {
                    return bindings_;
                }

            private:
                /// @brief The epilogue functor.
                Epilogue epilogue_;

                /// @brief The slot and offset of each declared operand, in declaration order.
                std::array<OperandBinding, sizeof...(Accesses)> bindings_;
        };

        /**
         * @brief Specializes BoundGemmEpilogue for a bare epilogue with no declared operands,
         *        resolving directly to the unwrapped functor so precompiled kernels apply.
         * @tparam Epilogue Callable `(T value, int64_t row, int64_t col) -> T`.
         * @see modules/operations/blas/README.md
         */
        template<typename Epilogue>
        class BoundGemmEpilogue<Epilogue> final
        {
            public:
                /** @brief Stores the bare epilogue functor and its empty binding array. */
                BoundGemmEpilogue(Epilogue epilogue,
                                  const std::array<OperandBinding, 0>& bindings)
                    : epilogue_(std::move(epilogue)), bindings_(bindings)
                {

                }

                /** @brief Returns the unwrapped epilogue functor with no operand indirection. */
                [[nodiscard]] const Epilogue& resolve(
                    const SushiRuntime::BoundOperands&) const noexcept
                {
                    return epilogue_;
                }

                /** @brief Returns the functor. */
                [[nodiscard]] const Epilogue& functor() const noexcept
                {
                    return epilogue_;
                }

                /** @brief Returns the empty binding array. */
                [[nodiscard]] const std::array<OperandBinding, 0>& bindings() const noexcept
                {
                    return bindings_;
                }

            private:
                /// @brief The bare epilogue functor.
                Epilogue epilogue_;

                /// @brief Empty binding storage so bindings() returns a reference.
                std::array<OperandBinding, 0> bindings_;
        };

        /**
         * @brief Specializes BoundGemmEpilogue for BoundChannelBiasEpilogue with one read operand,
         *        resolving directly to Kernels::ChannelBiasEpilogue so precompiled kernels apply.
         * @see modules/operations/blas/README.md
         */
        template<>
        class BoundGemmEpilogue<Kernels::BoundChannelBiasEpilogue, Detail::EpilogueRead> final
        {
            public:
                /** @brief Stores the channel-bias strides and the binding of its bias tensor. */
                BoundGemmEpilogue(Kernels::BoundChannelBiasEpilogue epilogue,
                                  const std::array<OperandBinding, 1>& bindings)
                    : epilogue_(epilogue), bindings_(bindings)
                {

                }

                /**
                 * @brief Returns a ChannelBiasEpilogue pointing at the bound bias operand.
                 * @throws std::runtime_error when operands refuses the slot.
                 */
                [[nodiscard]] Kernels::ChannelBiasEpilogue resolve(
                    const SushiRuntime::BoundOperands& operands) const
                {
                    return Kernels::ChannelBiasEpilogue{
                        operand_address<std::byte>(operands, bindings_[0]),
                        epilogue_.row_stride,
                        epilogue_.col_stride};
                }

                /** @brief Returns the functor. */
                [[nodiscard]] const Kernels::BoundChannelBiasEpilogue& functor() const noexcept
                {
                    return epilogue_;
                }

                /** @brief Returns the slot and offset of the bias operand. */
                [[nodiscard]] const std::array<OperandBinding, 1>& bindings() const noexcept
                {
                    return bindings_;
                }

            private:
                /// @brief The channel-bias stride configuration.
                Kernels::BoundChannelBiasEpilogue epilogue_;

                /// @brief The slot and offset of the bound bias tensor.
                std::array<OperandBinding, 1> bindings_;
        };

        /**
         * @brief Returns an epilogue that holds no binding unchanged, for a kernel that applies it.
         * @see modules/operations/blas/README.md
         */
        template<typename Epilogue>
        [[nodiscard]] inline const Epilogue& resolve_gemm_epilogue(
            const Epilogue& epilogue, const SushiRuntime::BoundOperands&) noexcept
        {
            return epilogue;
        }

        /**
         * @brief Returns a bound epilogue with the address of each operand in operands.
         * @throws std::runtime_error when operands refuses a slot.
         */
        template<typename Epilogue, typename... Accesses>
        [[nodiscard]] inline auto resolve_gemm_epilogue(
            const BoundGemmEpilogue<Epilogue, Accesses...>& epilogue,
            const SushiRuntime::BoundOperands& operands)
            -> decltype(epilogue.resolve(operands))
        {
            return epilogue.resolve(operands);
        }
    } // namespace Dispatch
} // namespace SushiBLAS
