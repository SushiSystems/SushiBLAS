/**************************************************************************/
/* fill_part.hpp                                                          */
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
 * @file fill_part.hpp
 * @brief Declares FillPart, the part of a split random fill, and execute_fill, which records a fill and states its split.
 * @author Mustafa Garip
 * @see modules/operations/random/README.md
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <type_traits>
#include <vector>

#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>
#include <SushiRuntime/machine/node_split.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/traits.hpp>
#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/operand_part.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/launch/strided_map_split.hpp>
#include <SushiBLAS/random_kernels/reference/fill_shape.hpp>
#include <SushiBLAS/random_kernels/sycl/fill.hpp>
#include <SushiBLAS/random_kernels/sycl/philox_counter.hpp>

#include <SushiBLAS/random/dispatch.hpp>

#include "random_fill.hpp"

namespace SushiBLAS
{
    namespace Dispatch
    {
        /**
         * @brief Holds what a part of a fill reads beside its operand: the counter's seed and
         *        stream and the transform with its parameters.
         * @tparam Transform Trivially copyable and holding no pointer.
         */
        template<typename Transform>
        struct FillArgs
        {
            std::uint64_t seed;   /**< The seed of the counter. */
            std::uint64_t stream; /**< The stream offset of the counter. */
            Transform transform;  /**< The transform and its parameters. */
        };

        /**
         * @brief Is a part of a counter fill under Transform: the scalars [begin, begin + count) of
         *        the fill, written by the fill's own kernel from the block begin starts.
         * @tparam S The scalar the fill writes; a complex fill writes two per element.
         * @see modules/operations/random/README.md
         */
        template<typename S, typename Transform>
        struct FillPart
        {
            using Counter = Kernels::SYCL::Random::PhiloxCounter; /**< The counter of every split fill. */
            using Args = FillArgs<Transform>;                     /**< The seed, the stream and the transform. */
            static constexpr std::size_t K_OPERANDS = 1;          /**< The tensor filled. */

            /// @brief The scalars one block yields: the grain, so a cut never falls inside a block.
            static constexpr std::size_t K_VALUES_PER_BLOCK =
                Kernels::Reference::Random::K_VALUES_PER_BLOCK<Counter, Transform>;

            /** @brief Returns the split of scalars scalars written to out, grain one block. */
            [[nodiscard]] static SushiRuntime::NodeSplit split_of(std::uint64_t scalars, const Launch::ElementPlace& out)
            {
                SushiRuntime::NodeSplit split =
                    Launch::strided_map_split_of(scalars, sizeof(S), out, std::array<Launch::ElementPlace, 0>{});
                split.grain = K_VALUES_PER_BLOCK;
                return split;
            }

            /**
             * @brief Submits scalars [begin, begin + count) after deps and returns the event unwaited.
             * @pre begin is a multiple of K_VALUES_PER_BLOCK, as the grain makes it.
             */
            static sycl::event run(sycl::queue& queue, const OperandPart<Args, K_OPERANDS>& part, std::size_t begin,
                                   std::size_t count, const SushiRuntime::BoundOperands& table,
                                   const std::vector<sycl::event>& deps)
            {
                S* const out = operand_address<S>(table, part.operands[0]) + begin;
                return Kernels::SYCL::Random::submit_fill_from(
                    queue, deps, static_cast<std::uint64_t>(begin / K_VALUES_PER_BLOCK), count, out,
                    Counter(part.args.seed, part.args.stream), part.args.transform);
            }
        };

        /**
         * @brief States on description the split of a fill of scalars scalars of S at bound under
         *        transform, unless the fill is empty, its tensor is device-only or the part does
         *        not fit a split's parameters.
         * @see modules/operations/random/README.md
         */
        template<typename S, typename Transform>
        void state_fill_split(TaskDescription& description, const OperandSet& operands, Core::DataType dtype,
                              const OperandBinding& bound, std::uint64_t scalars, std::uint64_t seed,
                              std::uint64_t stream, const Transform& transform)
        {
            if (operands.has_device_only_operand() || scalars == 0)
                return;
            using Body = FillPart<S, Transform>;
            const OperandPart<typename Body::Args, Body::K_OPERANDS> part{
                dtype, {bound}, typename Body::Args{seed, stream, transform}};
            const Launch::ElementPlace out{static_cast<std::uint32_t>(bound.slot),
                                           static_cast<std::uint64_t>(bound.byte_offset)};
            const std::optional<StatedSplit> split =
                make_operand_split<Body>(description.operation, Body::split_of(scalars, out), part);
            if (split)
                description.state_split(*split);
        }

        namespace Detail
        {
            /** @brief Holds the scalar a fill of element type T writes: T, or its real part's type. */
            template<typename T, bool = Core::is_complex_v<T>>
            struct FillScalar
            {
                using type = T; /**< T itself. */
            };

            /** @brief Holds the real type of a complex T. */
            template<typename T>
            struct FillScalar<T, true>
            {
                using type = typename T::value_type; /**< The type of each of the two parts. */
            };

            /// @brief The scalars an element of T holds: two for a complex T, else one.
            template<typename T>
            inline constexpr std::int64_t K_SCALARS_PER_ELEMENT = Core::is_complex_v<T> ? 2 : 1;
        } // namespace Detail

        /**
         * @brief Records a counter fill of t through execute_random and states its split.
         * @param transform_of Called with a value of the element type T; returns the transform over
         *        T's scalar (the real type for a complex T) that both the whole run and its parts use.
         * @see modules/operations/random/README.md
         */
        template<Domain Dom, typename TransformOf>
        TaskHandle execute_fill(TaskRecorder& recorder, RNGStream& stream, Tensor& t, const char* name,
                                SushiRuntime::OperationID op_id, std::initializer_list<double> params,
                                TransformOf transform_of)
        {
            const Core::DataType dtype = t.dtype;
            const std::int64_t size = t.num_elements;

            return execute_random<Dom>(
                recorder, stream, t, name, op_id, params,
                [transform_of](auto scalar_type, const RandomFill& fill, std::uint64_t seed, std::uint64_t offset,
                               std::int64_t n, auto* pT) -> sycl::event
                {
                    using T = decltype(scalar_type);
                    using S = typename Detail::FillScalar<T>::type;

                    // A complex fill is one flat run of 2n real draws; see modules/operations/README.md.
                    return fill_blocks(fill, n * Detail::K_SCALARS_PER_ELEMENT<T>, reinterpret_cast<S*>(pT),
                                       Kernels::SYCL::Random::PhiloxCounter(seed, offset), transform_of(scalar_type));
                },
                [transform_of, dtype, size, name](TaskDescription& description, const OperandSet& operands,
                                                  const OperandBinding& bound, std::uint64_t seed, std::uint64_t offset)
                {
                    with_element_type<Dom>(dtype, "RNG operation", name, [&](auto tag)
                    {
                        using T = typename decltype(tag)::type;
                        if constexpr (!std::is_same_v<T, sycl::half>)
                        {
                            using S = typename Detail::FillScalar<T>::type;
                            state_fill_split<S>(description, operands, dtype, bound,
                                                static_cast<std::uint64_t>(size * Detail::K_SCALARS_PER_ELEMENT<T>),
                                                seed, offset, transform_of(T{}));
                        }
                    });
                });
        }
    } // namespace Dispatch
} // namespace SushiBLAS
