/**************************************************************************/
/* read_binding.hpp                                                       */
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
 * @file read_binding.hpp
 * @brief Declares the binding that declares the tensors an element functor reads and hands them to it as typed pointers.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <tuple>
#include <string>
#include <complex>
#include <optional>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <type_traits>

#include <sycl/sycl.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>

#include <SushiBLAS/functor_map/scalar_binding.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        /**
         * @brief Names a tensor a functor reads as an array of the operation's own element type.
         * @see modules/operations/MATH_README.md
         */
        struct ElementRead
        {
            /** @brief The tensor read; it must outlive the bind_reads call. */
            const Tensor& tensor;
        };

        /**
         * @brief Names a tensor a functor reads as an array of U, whatever the operation's element type.
         * @tparam U One of the eight element types.
         * @see modules/operations/MATH_README.md
         */
        template<typename U>
        struct TypedRead
        {
            /** @brief The tensor read; it must outlive the bind_reads call. */
            const Tensor& tensor;
        };

        /**
         * @brief Holds an element functor and the tensors it writes; write_binding.hpp defines it.
         * @see modules/operations/MATH_README.md
         */
        template<typename Inner, typename... Writes>
        class WriteBound;

        namespace Detail
        {
            /** @brief Returns the dtype whose element type is U. */
            template<typename U>
            [[nodiscard]] constexpr Core::DataType dtype_named_by() noexcept
            {
                if constexpr (std::is_same_v<U, sycl::half>)
                    return Core::DataType::Half;
                else if constexpr (std::is_same_v<U, float>)
                    return Core::DataType::Float32;
                else if constexpr (std::is_same_v<U, double>)
                    return Core::DataType::Float64;
                else if constexpr (std::is_same_v<U, std::complex<float>>)
                    return Core::DataType::Complex32;
                else if constexpr (std::is_same_v<U, std::complex<double>>)
                    return Core::DataType::Complex64;
                else if constexpr (std::is_same_v<U, std::int32_t>)
                    return Core::DataType::Int32;
                else if constexpr (std::is_same_v<U, std::uint32_t>)
                    return Core::DataType::UInt32;
                else
                {
                    static_assert(std::is_same_v<U, std::int64_t>,
                                  "A typed read names one of the eight element types.");
                    return Core::DataType::Int64;
                }
            }

            /** @brief Names the pointer a declared read hands a functor whose elements are T. */
            template<typename Read, typename T>
            struct ReadPointer;

            /** @brief Hands an element read as `const T*`. */
            template<typename T>
            struct ReadPointer<ElementRead, T>
            {
                /** @brief The pointer type. */
                using type = const T*;
            };

            /** @brief Hands a typed read as `const U*`. */
            template<typename U, typename T>
            struct ReadPointer<TypedRead<U>, T>
            {
                /** @brief The pointer type. */
                using type = const U*;
            };

            /** @brief Returns the dtype an element read's tensor must hold: the operation's own. */
            [[nodiscard]] constexpr Core::DataType read_dtype(const ElementRead*,
                                                              Core::DataType element) noexcept
            {
                return element;
            }

            /** @brief Returns the dtype a typed read's tensor must hold: the one U names. */
            template<typename U>
            [[nodiscard]] constexpr Core::DataType read_dtype(const TypedRead<U>*,
                                                              Core::DataType) noexcept
            {
                return dtype_named_by<U>();
            }

            /** @brief Reports false: a typed read does not name the operation's element type. */
            template<typename Read>
            struct IsElementRead : std::false_type
            {

            };

            /** @brief Reports true: an element read names the operation's element type. */
            template<>
            struct IsElementRead<ElementRead> : std::true_type
            {

            };

            /**
             * @brief Checks each tensor of a bundle as an operand named "<kind> <k>".
             * @param tensor_at Callable `(std::size_t k) -> const Tensor&` for k below N.
             * @throws std::invalid_argument for a tensor that is empty, has no storage, holds
             *         another dtype than expected, or is not contiguous.
             * @throws UnsupportedExecution for a tensor whose device cannot compute in its dtype.
             */
            template<std::size_t N, typename TensorAt>
            inline void require_bound_tensors(const char* kind, const TensorAt& tensor_at,
                                              const std::array<Core::DataType, N>& expected,
                                              const char* name)
            {
                for (std::size_t k = 0; k < N; ++k)
                {
                    const Tensor& tensor = tensor_at(k);
                    const std::string operand = std::string(kind) + " " + std::to_string(k);
                    require_min_elements(tensor, 1, name, operand.c_str());
                    require_storage(tensor, name, operand.c_str());
                    require_dtype(tensor, expected[k], name, operand.c_str());
                    require_device_dtype(tensor, name, operand.c_str());
                    require_contiguous(tensor, name, operand.c_str());
                }
            }

            /**
             * @brief Refuses a bundle tensor, named "<kind> <k>", whose region overlaps one of
             *        regions unless allowed admits the pair.
             * @param tensor_at Callable `(std::size_t k) -> const Tensor&` for k below N.
             * @param allowed Callable `(const BufferRegion& own, const BufferRegion& other) -> bool`.
             * @throws std::invalid_argument with problem as its message.
             */
            template<std::size_t N, typename TensorAt, typename Regions, typename Allowed>
            inline void require_bound_disjoint(const char* kind, const TensorAt& tensor_at,
                                               const Regions& regions, const Allowed& allowed,
                                               const char* problem, const char* name)
            {
                for (std::size_t k = 0; k < N; ++k)
                {
                    const std::string operand = std::string(kind) + " " + std::to_string(k);
                    const SushiRuntime::BufferRegion region = tensor_at(k).region();
                    for (const SushiRuntime::BufferRegion& other : regions)
                        require_operand(!region.overlaps(other) || allowed(region, other), name,
                                        operand.c_str(), "{}", problem);
                }
            }
        } // namespace Detail

        /**
         * @brief Declares that a functor reads tensor as an array of the operation's element type.
         * @see modules/operations/MATH_README.md
         */
        [[nodiscard]] inline ElementRead read_as_element(const Tensor& tensor) noexcept
        {
            return ElementRead{tensor};
        }

        /**
         * @brief Declares that a functor reads tensor as an array of U.
         * @see modules/operations/MATH_README.md
         */
        template<typename U>
        [[nodiscard]] inline TypedRead<U> read_as(const Tensor& tensor) noexcept
        {
            return TypedRead<U>{tensor};
        }

        /**
         * @brief Holds an element functor and the typed addresses of its declared reads; this is
         *        what a kernel captures.
         * @tparam Fn Callable `(elements..., read pointers...)`, already narrowed for T.
         * @see modules/operations/MATH_README.md
         */
        template<typename Fn, typename T, typename... Reads>
        class ReadingOp final
        {
            public:
                /** @brief Stores the functor and the base address of each declared read. */
                ReadingOp(Fn fn, const std::array<const void*, sizeof...(Reads)>& addresses)
                    : fn_(std::move(fn)), addresses_(addresses)
                {

                }

                /** @brief Calls the functor with the elements, then one pointer per read in bound order. */
                template<typename... Elements>
                decltype(auto) operator()(Elements&&... elements) const
                {
                    return call(std::index_sequence_for<Reads...>{},
                                std::forward<Elements>(elements)...);
                }

            private:
                /** @brief Names the pointer type of read K. */
                template<std::size_t K>
                using Pointer = typename Detail::ReadPointer<
                    std::tuple_element_t<K, std::tuple<Reads...>>, T>::type;

                /** @brief Expands the read pointers after the elements. */
                template<std::size_t... K, typename... Elements>
                decltype(auto) call(std::index_sequence<K...>, Elements&&... elements) const
                {
                    return fn_(std::forward<Elements>(elements)...,
                               static_cast<Pointer<K>>(addresses_[K])...);
                }

                /// @brief The element functor.
                Fn fn_;

                /// @brief The base address of each declared read, in bound order.
                std::array<const void*, sizeof...(Reads)> addresses_;
        };

        /**
         * @brief Holds an element functor and the addresses of its declared reads before the
         *        element type is known; this is what a task closure holds.
         * @see modules/operations/MATH_README.md
         */
        template<typename Fn, typename... Reads>
        class AddressedOp final
        {
            public:
                /** @brief Stores the functor and the base address of each declared read. */
                AddressedOp(Fn fn, const std::array<const void*, sizeof...(Reads)>& addresses)
                    : fn_(std::move(fn)), addresses_(addresses)
                {

                }

                /**
                 * @brief Returns the kernel functor for element type T, its scalars narrowed first.
                 * @tparam T The element type of the with_element_type arm.
                 */
                template<typename T>
                [[nodiscard]] auto typed(ElementTag<T> tag) const
                {
                    using Narrowed = std::decay_t<decltype(Detail::narrow_for(tag, fn_))>;
                    return ReadingOp<Narrowed, T, Reads...>(Detail::narrow_for(tag, fn_),
                                                            addresses_);
                }

            private:
                /// @brief The element functor, or a bind_scalars bundle of one.
                Fn fn_;

                /// @brief The base address of each declared read, in bound order.
                std::array<const void*, sizeof...(Reads)> addresses_;
        };

        namespace Detail
        {
            /** @brief Reports false: a type that is not a bound op holds no binding to resolve. */
            template<typename Op>
            struct IsBoundOp : std::false_type
            {

            };

            /**
             * @brief Returns op with every binding it holds resolved to an address in operands.
             * @return op unchanged when it holds no binding.
             * @throws std::runtime_error when operands refuses a slot, as operand_address() states.
             */
            template<typename Op>
            [[nodiscard]] inline auto resolve_op(const Op& op,
                                                 const SushiRuntime::BoundOperands& operands)
            {
                if constexpr (IsBoundOp<Op>::value)
                    return op.resolve(operands);
                else
                    return op;
            }
        } // namespace Detail

        /**
         * @brief Holds an element functor and the bindings of its declared reads; this is what a
         *        task closure holds, until the run hands it the operands it bound.
         * @tparam Fn A functor, a bind_scalars bundle, or a WriteBoundOp around one.
         * @see modules/operations/MATH_README.md
         */
        template<typename Fn, typename... Reads>
        class ReadBoundOp final
        {
            public:
                /** @brief Stores the functor and the binding of each declared read. */
                ReadBoundOp(Fn fn, const std::array<OperandBinding, sizeof...(Reads)>& bindings)
                    : fn_(std::move(fn)), bindings_(bindings)
                {

                }

                /**
                 * @brief Returns the functor with the address of each read in operands.
                 * @throws std::runtime_error when operands refuses a slot.
                 */
                [[nodiscard]] auto resolve(const SushiRuntime::BoundOperands& operands) const
                {
                    auto inner = Detail::resolve_op(fn_, operands);
                    std::array<const void*, sizeof...(Reads)> addresses{};
                    for (std::size_t k = 0; k < sizeof...(Reads); ++k)
                        addresses[k] = operand_address<const std::byte>(operands, bindings_[k]);
                    return AddressedOp<decltype(inner), Reads...>(std::move(inner), addresses);
                }

            private:
                /// @brief The element functor, or a bundle around one.
                Fn fn_;

                /// @brief The slot and offset of each declared read, in bound order.
                std::array<OperandBinding, sizeof...(Reads)> bindings_;
        };

        namespace Detail
        {
            /** @brief Reports true: a read bound op holds bindings to resolve. */
            template<typename Fn, typename... Reads>
            struct IsBoundOp<ReadBoundOp<Fn, Reads...>> : std::true_type
            {

            };
        } // namespace Detail

        /**
         * @brief Holds an element functor with the tensors it reads at execution time; it never
         *        leaves the record call.
         * @see modules/operations/MATH_README.md
         */
        template<typename Fn, typename... Reads>
        class ReadBound final
        {
            public:
                /** @brief Stores the functor and one view of each declared tensor. */
                explicit ReadBound(Fn fn, const Reads&... reads)
                    : fn_(std::move(fn)), tensors_{reads.tensor...}
                {

                }

                /**
                 * @brief Checks every declared read as an operand of one operation.
                 * @param element The dtype of the operation's elements.
                 * @throws std::invalid_argument for a read that is empty, has no storage, holds
                 *         another dtype than it was declared with, or is not contiguous.
                 * @throws UnsupportedExecution for a read whose device cannot compute in its dtype.
                 */
                void require(Core::DataType element, const char* name) const
                {
                    const std::array<Core::DataType, sizeof...(Reads)> expected{
                        Detail::read_dtype(static_cast<const Reads*>(nullptr), element)...};
                    Detail::require_bound_tensors("read", tensor_at(), expected, name);
                }

                /**
                 * @brief Declares and binds every read in operands, after the operation declared
                 *        its own tensors.
                 * @return The binding of each read, in bound order.
                 * @throws std::invalid_argument for a read that overlaps a region the task writes.
                 */
                [[nodiscard]] std::array<OperandBinding, sizeof...(Reads)>
                declare_into(OperandSet& operands, const char* name) const
                {
                    Detail::require_bound_disjoint<sizeof...(Reads)>(
                        "read", tensor_at(), operands.write_regions(),
                        [](const SushiRuntime::BufferRegion&, const SushiRuntime::BufferRegion&)
                        {
                            return false;
                        },
                        "overlaps a tensor the operation writes", name);

                    std::array<OperandBinding, sizeof...(Reads)> bindings{};
                    for (std::size_t k = 0; k < sizeof...(Reads); ++k)
                    {
                        operands.reads(tensors_[k]);
                        bindings[k] = operands.bind(tensors_[k]);
                    }
                    return bindings;
                }

                /** @brief Returns the dtype of the first read declared as an element read, if any. */
                [[nodiscard]] std::optional<Core::DataType> element_dtype() const noexcept
                {
                    constexpr std::array<bool, sizeof...(Reads)> is_element{
                        Detail::IsElementRead<Reads>::value...};

                    for (std::size_t k = 0; k < sizeof...(Reads); ++k)
                    {
                        if (is_element[k])
                            return tensors_[k].dtype;
                    }

                    return std::nullopt;
                }

                /** @brief Returns the functor as the bundle holds it, for a binding that wraps it. */
                [[nodiscard]] const Fn& functor() const noexcept
                {
                    return fn_;
                }

                /**
                 * @brief Returns wrapped with the reads' bindings, in place of the functor.
                 * @tparam Wrapped The held functor, or a WriteBoundOp that calls it.
                 * @param bindings What declare_into returned.
                 */
                template<typename Wrapped>
                [[nodiscard]] ReadBoundOp<Wrapped, Reads...> bound_around(
                    Wrapped wrapped,
                    const std::array<OperandBinding, sizeof...(Reads)>& bindings) const
                {
                    return ReadBoundOp<Wrapped, Reads...>(std::move(wrapped), bindings);
                }

            private:
                /** @brief Returns a callable that hands the declared tensor at a position. */
                [[nodiscard]] auto tensor_at() const noexcept
                {
                    return [this](std::size_t k) -> const Tensor& { return tensors_[k]; };
                }

                /// @brief The element functor, or a bind_scalars bundle of one.
                Fn fn_;

                /// @brief One view of each declared tensor, in bound order.
                std::array<Tensor, sizeof...(Reads)> tensors_;
        };

        /**
         * @brief Binds the tensors an element functor reads at execution time, for a seam to declare.
         * @param fn Callable `(elements..., read pointers...)`; it takes one pointer per read after
         *        the elements, and may be a bind_scalars bundle, whose scalars then come last.
         * @param reads One read_as_element or read_as<U> per tensor, in the order fn takes them.
         * @see modules/operations/MATH_README.md
         */
        template<typename Fn, typename... Reads>
        [[nodiscard]] inline ReadBound<Fn, Reads...> bind_reads(Fn fn, const Reads&... reads)
        {
            static_assert(sizeof...(Reads) >= 1, "bind_reads needs at least one declared read.");

            return ReadBound<Fn, Reads...>(std::move(fn), reads...);
        }

        namespace Detail
        {
            /** @brief Checks nothing, because a bare functor declares no reads. */
            template<typename Op>
            inline void require_declared_reads(const Op&, Core::DataType, const char*) noexcept
            {

            }

            /** @brief Checks the reads a bundle declares; see ReadBound::require. */
            template<typename Fn, typename... Reads>
            inline void require_declared_reads(const ReadBound<Fn, Reads...>& bound,
                                               Core::DataType element, const char* name)
            {
                bound.require(element, name);
            }

            /** @brief Returns no dtype: a bare functor declares no element read. */
            template<typename Op>
            [[nodiscard]] inline std::optional<Core::DataType> element_dtype_of(const Op&) noexcept
            {
                return std::nullopt;
            }

            /** @brief Returns the dtype of the first element read a bundle declares, if any. */
            template<typename Fn, typename... Reads>
            [[nodiscard]] inline std::optional<Core::DataType> element_dtype_of(
                const ReadBound<Fn, Reads...>& bound) noexcept
            {
                return bound.element_dtype();
            }

            /** @brief Returns the kernel functor of an op without declared reads; see narrow_for. */
            template<typename T, typename Op>
            [[nodiscard]] inline decltype(auto) kernel_op(ElementTag<T> tag, const Op& op)
            {
                return narrow_for(tag, op);
            }

            /** @brief Returns the kernel functor of an op with declared reads, typed for T. */
            template<typename T, typename Fn, typename... Reads>
            [[nodiscard]] inline auto kernel_op(ElementTag<T> tag,
                                                const AddressedOp<Fn, Reads...>& op)
            {
                return op.typed(tag);
            }

            /** @brief Reports whether a type is a bind_writes bundle. */
            template<typename Op>
            struct IsWriteBound : std::false_type
            {

            };

            /** @brief Reports true for a bind_writes bundle. */
            template<typename Inner, typename... Writes>
            struct IsWriteBound<WriteBound<Inner, Writes...>> : std::true_type
            {

            };

            /** @brief Checks the reads a write bundle wraps; defined in write_binding.hpp. */
            template<typename Inner, typename... Writes>
            inline void require_declared_reads(const WriteBound<Inner, Writes...>& bound,
                                               Core::DataType element, const char* name);

            /** @brief Returns a write bundle's element dtype; defined in write_binding.hpp. */
            template<typename Inner, typename... Writes>
            [[nodiscard]] inline std::optional<Core::DataType> element_dtype_of(
                const WriteBound<Inner, Writes...>& bound) noexcept;
        } // namespace Detail
    } // namespace Dispatch
} // namespace SushiBLAS
