/**************************************************************************/
/* wide_term_read.hpp                                                     */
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
 * @file wide_term_read.hpp
 * @brief Declares the read of a shared fold's terms from contiguous inputs in wide loads.
 * @author Mustafa Garip
 * @see docs/design/KERNEL_THROUGHPUT/LEVEL1_REDUCTIONS.md
 */

#pragma once

#include <cstddef>
#include <utility>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>

namespace SushiBLAS
{
    namespace Reduce
    {
        namespace Detail
        {
            /** @brief Returns element(i, x_0[i], ..., x_{N-1}[i]). */
            template<typename T, std::size_t N, typename Element, std::size_t... K>
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE auto element_term(const Element& element,
                                                                    const T* const (&in)[N],
                                                                    std::size_t i,
                                                                    std::index_sequence<K...>)
            {
                return element(i, in[K][i]...);
            }

            /** @brief Returns element(i, ...) from component c of each input's loaded block. */
            template<typename T, int V, std::size_t N, typename Element, std::size_t... K>
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE auto
            block_term(const Element& element, const sycl::vec<T, V> (&blocks)[N], std::size_t i,
                       int c, std::index_sequence<K...>)
            {
                return element(i, static_cast<T>(blocks[K][c])...);
            }
        } // namespace Detail

        /**
         * @struct WideTermRead
         * @brief Reads term i of a shared fold as element(i, x_0[i], ..., x_{N-1}[i]) over N
         *        contiguous inputs, and folds a lane from wide loads of V elements.
         * @tparam Element Callable as element(i, x_0, ..., x_{N-1}) for element i.
         * @see docs/design/KERNEL_THROUGHPUT/LEVEL1_REDUCTIONS.md
         */
        template<typename T, std::size_t N, typename Element, int V = Launch::K_VECTOR_WIDTH<T>>
        struct WideTermRead
        {
            static_assert(V > 1, "A wide read needs a type that packs into a 128-bit load.");
            static_assert(K_LANE_ACCUMULATORS == 4, "WideTermRead feeds four accumulators.");

            /// @brief Marks a read that folds its own lane, which group_fold then calls.
            static constexpr bool K_FOLDS_LANES = true;

            const T* in[N]; /**< The inputs, each aligned for a wide load, read at increment 1. */
            Element element; /**< The term of one element. */

            /** @brief Returns term i, read one element of each input at a time. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE auto operator()(std::size_t i) const
            {
                return Detail::element_term<T, N>(element, in, i, std::make_index_sequence<N>{});
            }

            /**
             * @brief Folds the lane of @p walk: wide index v from walk.first by walk.step,
             *        component c of each load to accumulator c % 4, then its share of the ragged
             *        tail, element tail_start + walk.first by walk.step, to accumulator 0.
             * @pre walk.end counts elements; every input satisfies Launch::is_vector_aligned.
             */
            template<template<typename> class Accum, typename W>
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE W fold_lane(const LaneWalk& walk) const
            {
                Accum<W> acc[K_LANE_ACCUMULATORS];
                const std::size_t wide = walk.end / static_cast<std::size_t>(V);
                const std::size_t tail_start = wide * static_cast<std::size_t>(V);

                for (std::size_t v = walk.first; v < wide; v += walk.step)
                {
                    sycl::vec<T, V> blocks[N];
                    for (std::size_t k = 0; k < N; ++k)
                        blocks[k] = Launch::Detail::load_wide<T, V>(in[k], v);
#pragma unroll
                    for (int c = 0; c < V; ++c)
                    {
                        const std::size_t i =
                            v * static_cast<std::size_t>(V) + static_cast<std::size_t>(c);
                        SUSHIBLAS_INLINE_CALL Reduce::Detail::lane_step(
                            acc[c % static_cast<int>(K_LANE_ACCUMULATORS)],
                            static_cast<W>(Detail::block_term<T, V, N>(
                                element, blocks, i, c, std::make_index_sequence<N>{})));
                    }
                }

                for (std::size_t i = tail_start + walk.first; i < walk.end; i += walk.step)
                    SUSHIBLAS_INLINE_CALL Reduce::Detail::lane_step(acc[0],
                                                                    static_cast<W>((*this)(i)));

                return Accum<W>::combine(
                    Accum<W>::combine(Accum<W>::combine(acc[0].value(), acc[1].value()),
                                      acc[2].value()),
                    acc[3].value());
            }
        };

        /**
         * @brief Returns whether n elements of the inputs @p in fold through a WideTermRead on
         *        @p p: T packs into a wide load, the device takes one, and every input is aligned.
         * @pre Every input is read at increment 1.
         */
        template<typename T, typename... Inputs>
        [[nodiscard]] inline bool fits_wide_read(const Device::Profile& p, std::size_t n,
                                                 const Inputs*... in) noexcept
        {
            if constexpr (Launch::K_VECTOR_WIDTH<T> <= 1)
            {
                static_cast<void>(p);
                static_cast<void>(n);
                (static_cast<void>(in), ...);
                return false;
            }
            else
            {
                return Device::vector_width(p, sizeof(T)) > 1 && Launch::vector_aligned(in...) &&
                       n >= static_cast<std::size_t>(Launch::K_VECTOR_WIDTH<T>);
            }
        }

        /** @brief Returns the WideTermRead of element over the contiguous inputs @p in. */
        template<typename T, typename Element, typename... Inputs>
        [[nodiscard]] inline WideTermRead<T, sizeof...(Inputs), Element>
        wide_term_read(const Element& element, const Inputs*... in) noexcept
        {
            static_assert((std::is_same_v<T, Inputs> && ...), "Every input of a wide read is a T.");
            return WideTermRead<T, sizeof...(Inputs), Element>{{in...}, element};
        }
    } // namespace Reduce
} // namespace SushiBLAS
