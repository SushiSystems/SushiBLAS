/**************************************************************************/
/* leaf_fold_part.hpp                                                     */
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
 * @file leaf_fold_part.hpp
 * @brief Declares the part and fold kernels of a shared whole-vector fold and the split that names them.
 * @author Mustafa Garip
 */


#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>
#include <SushiRuntime/machine/node_split.hpp>
#include <SushiRuntime/machine/split_part.hpp>

#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/part_kernel.hpp>
#include <SushiBLAS/engine/part_parameters.hpp>
#include <SushiBLAS/operands/leaf_fold_bindings.hpp>
#include <SushiBLAS/reduction/leaf_fold.hpp>
#include <SushiBLAS/reduction/leaf_fold_kernels.hpp>
#include <SushiBLAS/reduction/leaf_fold_split.hpp>
#include <SushiBLAS/reduction/leaf_term_reads.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        namespace Detail
        {
            /**
             * @brief Holds what a part and the fold of a shared fold read beside their range.
             * @tparam Inputs A LeafFoldInputs.
             * @tparam Term Trivially copyable; `reader<W>(const Reduce::LeafInputReads<E...>&)` returns `(std::size_t i) -> W`.
             * @tparam Finalize Trivially copyable; `(W value, std::size_t n)`.
             */
            template<typename Inputs, typename Term, typename Finalize>
            struct LeafFoldPart
            {
                std::uint64_t n;   /**< The term count. */
                Inputs where;      /**< Where the operands sit. */
                Term term;         /**< How a term is read. */
                Finalize finalize; /**< What the fold applies to its value. */
            };

            /** @brief Appends the slot and the byte offset of one binding. */
            inline void put_leaf_binding(PartParameterWriter& writer, const OperandBinding& binding)
            {
                writer.put(binding.slot, K_LEAF_PART_SLOT_BITS)
                    .put(binding.byte_offset, K_LEAF_PART_WIDE_BITS);
            }

            /** @brief Reads the slot and the byte offset of one binding. */
            [[nodiscard]] inline OperandBinding take_leaf_binding(PartParameterReader& reader)
            {
                OperandBinding binding;
                binding.slot = static_cast<std::size_t>(reader.take(K_LEAF_PART_SLOT_BITS));
                binding.byte_offset = static_cast<std::size_t>(reader.take(K_LEAF_PART_WIDE_BITS));
                return binding;
            }

            /**
             * @brief Returns the parameters of a shared fold, or nothing when they do not fit.
             * @pre Every input splits().
             */
            template<typename... Inputs, typename Term, typename Finalize>
            [[nodiscard]] std::optional<std::vector<std::uint64_t>>
            leaf_fold_parameters(const LeafFoldPart<LeafFoldInputs<Inputs...>, Term, Finalize>& part)
            {
                PartParameterWriter writer;
                writer.put(part.n, K_LEAF_PART_WIDE_BITS);
                std::apply([&](const Inputs&... input) { (input.put(writer), ...); }, part.where.in);
                put_leaf_binding(writer, part.where.slots);
                put_leaf_binding(writer, part.where.out);
                writer.put_bytes(part.term).put_bytes(part.finalize);
                if (!writer.fits())
                    return std::nullopt;
                return writer.words();
            }

            /** @brief Reads back the part leaf_fold_parameters packed; defined for a LeafFoldInputs. */
            template<typename Inputs, typename Term, typename Finalize>
            struct LeafFoldPartReader;

            /** @brief Reads the part of a shared fold over Inputs. */
            template<typename... Inputs, typename Term, typename Finalize>
            struct LeafFoldPartReader<LeafFoldInputs<Inputs...>, Term, Finalize>
            {
                /** @brief Returns the part parameters packs. */
                [[nodiscard]] static LeafFoldPart<LeafFoldInputs<Inputs...>, Term, Finalize>
                read(SushiRuntime::span<const std::uint64_t> parameters)
                {
                    PartParameterReader reader(parameters);
                    const std::uint64_t n = reader.take(K_LEAF_PART_WIDE_BITS);
                    // A braced list evaluates left to right, so the inputs are read in the order put wrote them.
                    LeafFoldInputs<Inputs...> where{std::tuple<Inputs...>{Inputs::take(reader)...}, {}, {}};
                    where.slots = take_leaf_binding(reader);
                    where.out = take_leaf_binding(reader);
                    const Term term = reader.take_bytes<Term>();
                    return LeafFoldPart<LeafFoldInputs<Inputs...>, Term, Finalize>{n, where, term,
                                                                                   reader.take_bytes<Finalize>()};
                }
            };

            /**
             * @brief Returns the part leaf_fold_parameters packed.
             * @pre parameters came from leaf_fold_parameters of the same Inputs, Term and Finalize.
             */
            template<typename Inputs, typename Term, typename Finalize>
            [[nodiscard]] LeafFoldPart<Inputs, Term, Finalize>
            read_leaf_fold_part(SushiRuntime::span<const std::uint64_t> parameters)
            {
                return LeafFoldPartReader<Inputs, Term, Finalize>::read(parameters);
            }

            /** @brief Returns the reads of the inputs where names, through table. */
            template<typename... Inputs>
            [[nodiscard]] Reduce::LeafInputReads<typename Inputs::Element...>
            leaf_reads(const SushiRuntime::BoundOperands& table, const LeafFoldInputs<Inputs...>& where)
            {
                return std::apply([&](const Inputs&... input)
                                  {
                                      return Reduce::LeafInputReads<typename Inputs::Element...>{
                                          std::tuple<Reduce::StridedRead<typename Inputs::Element>...>{
                                              input.reader(table)...}};
                                  },
                                  where.in);
            }

            /**
             * @brief Runs one part of a shared fold: writes the slot of each leaf of its range.
             * @see modules/engine/operands/README.md
             */
            template<template<typename> class Accum, typename W, typename Inputs, typename Term, typename Finalize>
            struct LeafFoldPartKernel
            {
                /** @brief Submits the part after dependencies and returns its event unwaited. */
                static sycl::event run(const SushiRuntime::SplitPart& range,
                                       SushiRuntime::span<const std::uint64_t> parameters,
                                       sycl::queue& queue,
                                       SushiRuntime::span<const sycl::event> dependencies,
                                       SushiRuntime::BoundOperands table)
                {
                    const LeafFoldPart<Inputs, Term, Finalize> part = read_leaf_fold_part<Inputs, Term, Finalize>(parameters);
                    const auto reads = leaf_reads(table, part.where);
                    W* slots = operand_address<W>(table, part.where.slots);
                    const std::vector<sycl::event> deps(dependencies.begin(), dependencies.end());
                    return Reduce::submit_leaf_results<Accum, W>(
                        queue, Reduce::LeafRange{static_cast<std::size_t>(range.begin),
                                                 static_cast<std::size_t>(range.end)},
                        static_cast<std::size_t>(part.n), part.term.template reader<W>(reads), slots, deps);
                }
            };

            /**
             * @brief Runs the fold of a shared fold: folds every slot in ascending order into the result.
             * @see modules/engine/operands/README.md
             */
            template<template<typename> class Accum, typename W, typename Out, typename Inputs, typename Term,
                     typename Finalize>
            struct LeafFoldJoinKernel
            {
                /** @brief Submits the fold after dependencies and returns its event unwaited. */
                static sycl::event run(const SushiRuntime::SplitPart&,
                                       SushiRuntime::span<const std::uint64_t> parameters,
                                       sycl::queue& queue,
                                       SushiRuntime::span<const sycl::event> dependencies,
                                       SushiRuntime::BoundOperands table)
                {
                    const LeafFoldPart<Inputs, Term, Finalize> part = read_leaf_fold_part<Inputs, Term, Finalize>(parameters);
                    const W* slots = operand_address<const W>(table, part.where.slots);
                    Out* out = operand_address<Out>(table, part.where.out);
                    const std::size_t n = static_cast<std::size_t>(part.n);
                    const std::vector<sycl::event> deps(dependencies.begin(), dependencies.end());
                    return Reduce::submit_leaf_join<Accum, W>(queue, slots, Reduce::leaf_count(n), n, out,
                                                              part.finalize, deps);
                }
            };

            /** @brief Returns whether the slots and the result are bound and every input splits(). */
            template<typename... Inputs>
            [[nodiscard]] bool leaf_bindings_split(const LeafFoldInputs<Inputs...>& where) noexcept
            {
                if (where.slots.slot == OperandBinding::K_ABSENT || where.out.slot == OperandBinding::K_ABSENT)
                    return false;
                return std::apply([](const Inputs&... input) { return (input.splits() && ...); }, where.in);
            }

            /**
             * @brief Reads a term of a fold whose N inputs all hold elements of T through a term
             *        written for Reduce::LeafReads<T, N>.
             */
            template<typename T, std::size_t N, typename Term>
            struct UniformLeafTerm
            {
                /// @brief The terms one element gives: the wrapped term's.
                static constexpr std::size_t K_TERMS_PER_ELEMENT = Reduce::leaf_terms_per_element<Term>::value;

                Term term; /**< The term written for Reduce::LeafReads<T, N>. */

                /** @brief Returns the wrapped term's reader of in, its reads gathered into Reduce::LeafReads<T, N>. */
                template<typename W, typename Reads>
                [[nodiscard]] auto reader(const Reads& in) const
                {
                    Reduce::LeafReads<T, N> uniform{};
                    std::apply([&](const auto&... read)
                               {
                                   std::size_t k = 0;
                                   ((uniform.at[k++] = read), ...);
                               },
                               in.at);
                    return term.template reader<W>(uniform);
                }
            };

            /** @brief Names Input once for each index of a pack. */
            template<typename Input, std::size_t>
            using RepeatedLeafInput = Input;

            /** @brief Returns the inputs of where as N bands of elements of T. */
            template<typename T, std::size_t N, std::size_t... K>
            [[nodiscard]] LeafFoldInputs<RepeatedLeafInput<BandFoldInput<T>, K>...>
            uniform_bands(const LeafFoldBindings<N>& where, std::index_sequence<K...>)
            {
                return LeafFoldInputs<RepeatedLeafInput<BandFoldInput<T>, K>...>{
                    {BandFoldInput<T>{where.in[K]}...}, where.slots, where.out};
            }
        } // namespace Detail

        /**
         * @brief Returns the split of a shared fold of n terms read from inputs of their own element
         *        type and map, with the kernel of its parts and of its fold, or nothing when term or
         *        finalize do not ride in a split, an operand is unbound, an input does not split, or
         *        the parameters do not fit.
         * @param operation The reduction's operation; each kernel runs under it joined with its own name.
         * @see modules/engine/operands/README.md
         */
        template<template<typename> class Accum, typename W, typename Out, typename... Inputs, typename Term,
                 typename Finalize>
        [[nodiscard]] std::optional<StatedSplit>
        make_leaf_fold_split(SushiRuntime::OperationID operation, std::size_t n, const LeafFoldInputs<Inputs...>& where,
                             const Term& term, const Finalize& finalize)
        {
            if constexpr (!std::is_trivially_copyable_v<Term> || !std::is_trivially_copyable_v<Finalize>)
                return std::nullopt;
            else
            {
                constexpr std::size_t K_TERMS_PER_ELEMENT = Reduce::leaf_terms_per_element<Term>::value;
                if (n == 0 || n % K_TERMS_PER_ELEMENT != 0 || !Detail::leaf_bindings_split(where))
                    return std::nullopt;
                using Where = LeafFoldInputs<Inputs...>;
                std::optional<std::vector<std::uint64_t>> parameters = Detail::leaf_fold_parameters(
                    Detail::LeafFoldPart<Where, Term, Finalize>{static_cast<std::uint64_t>(n), where, term, finalize});
                if (!parameters)
                    return std::nullopt;

                using Part = Detail::LeafFoldPartKernel<Accum, W, Where, Term, Finalize>;
                using Join = Detail::LeafFoldJoinKernel<Accum, W, Out, Where, Term, Finalize>;
                const auto inputs = std::apply(
                    [](const Inputs&... input) { return std::make_tuple(input.split_input(K_TERMS_PER_ELEMENT)...); },
                    where.in);
                auto split = std::make_shared<SushiRuntime::NodeSplit>(Reduce::leaf_fold_split_of(
                    static_cast<std::uint64_t>(n), inputs, static_cast<std::uint32_t>(where.slots.slot), sizeof(W)));
                split->operation = part_operation<Part>(operation);
                split->join.fold = part_operation<Join>(operation);
                split->parameters = std::move(*parameters);
                return StatedSplit{std::move(split), &Part::run, &Join::run};
            }
        }

        /**
         * @brief Returns the split of a shared fold of n terms read from N bands of elements of T,
         *        as make_leaf_fold_split over N BandFoldInput of T does.
         * @see modules/engine/operands/README.md
         */
        template<template<typename> class Accum, typename T, typename W, typename Out, std::size_t N,
                 typename Term, typename Finalize>
        [[nodiscard]] std::optional<StatedSplit>
        make_leaf_fold_split(SushiRuntime::OperationID operation, std::size_t n, const LeafFoldBindings<N>& where,
                             const Term& term, const Finalize& finalize)
        {
            return make_leaf_fold_split<Accum, W, Out>(operation, n,
                                                       Detail::uniform_bands<T>(where, std::make_index_sequence<N>{}),
                                                       Detail::UniformLeafTerm<T, N, Term>{term}, finalize);
        }

        /**
         * @brief States the shared fold of a reduction that is its accumulator, its term and its
         *        finalize, for a recorder that holds no dispatcher of its own.
         * @tparam Accum The Reduce accumulator the fold runs in.
         * @see modules/engine/operands/README.md
         */
        template<template<typename> class Accum, typename Term, typename Finalize>
        struct LeafFoldDispatch
        {
            Term term;         /**< How a term is read. */
            Finalize finalize; /**< What the fold applies to its value. */

            /** @brief Returns make_leaf_fold_split of term and finalize over N bands of T. */
            template<typename T, typename W, typename Out, std::size_t N>
            [[nodiscard]] std::optional<StatedSplit> leaf_split(SushiRuntime::OperationID operation, std::size_t size,
                                                                const LeafFoldBindings<N>& where) const
            {
                return make_leaf_fold_split<Accum, T, W, Out>(operation, size, where, term, finalize);
            }

            /** @brief Returns make_leaf_fold_split of term and finalize over inputs of their own type and map. */
            template<typename W, typename Out, typename... Inputs>
            [[nodiscard]] std::optional<StatedSplit> leaf_split(SushiRuntime::OperationID operation, std::size_t size,
                                                                const LeafFoldInputs<Inputs...>& where) const
            {
                return make_leaf_fold_split<Accum, W, Out>(operation, size, where, term, finalize);
            }
        };
    } // namespace Dispatch
} // namespace SushiBLAS
