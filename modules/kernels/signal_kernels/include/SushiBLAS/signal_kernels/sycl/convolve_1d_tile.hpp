/**************************************************************************/
/* convolve_1d_tile.hpp                                                   */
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
 * @file convolve_1d_tile.hpp
 * @brief Defines the convolution tile: taps and inputs staged locally, four outputs an item.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/SOLVERS_AND_SIGNAL.md
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>

#include <SushiBLAS/signal_kernels/convolve_index.hpp>
#include <SushiBLAS/signal_kernels/convolve_tile_plan.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Computes one tile of a row's outputs a work-group: each item keeps the
                 *        inputs of its neighbouring outputs in registers and slides them one
                 *        input a tap, adding the taps in ascending order as the sample kernel does.
                 * @see docs/design/PUBLIC_SEAM/SOLVERS_AND_SIGNAL.md
                 */
                template<typename T>
                class Convolve1dTile
                {
                    public:
                        /** @brief Holds a local array of elements. */
                        using LocalValues = sycl::local_accessor<T, 1>;

                        /** @brief Takes the shape, the operands and the local arrays of a tile. */
                        Convolve1dTile(std::int64_t signal_length, std::int64_t tap_count,
                                       std::int64_t tiles_per_row, const T* signal,
                                       const T* taps, T* out, LocalValues inputs,
                                       LocalValues local_taps)
                            : signal_length_(signal_length), tap_count_(tap_count),
                              out_length_(Indexing::convolve_out_length(signal_length,
                                                                        tap_count)),
                              tiles_per_row_(tiles_per_row), signal_(signal), taps_(taps),
                              out_(out), inputs_(inputs), local_taps_(local_taps)
                        {

                        }

                        /** @brief Writes the outputs of the item's tile. */
                        void operator()(sycl::nd_item<1> it) const
                        {
                            constexpr std::int64_t K_OUTPUTS = Indexing::K_CONVOLVE_TILE_OUTPUTS;
                            const auto group_id = static_cast<std::int64_t>(it.get_group(0));
                            const std::int64_t row = group_id / tiles_per_row_;
                            const std::int64_t tile = group_id - row * tiles_per_row_;
                            const std::int64_t first =
                                tile * Indexing::convolve_tile_outputs(it.get_local_range(0));
                            stage(it, row, first);
                            sycl::group_barrier(it.get_group());
                            const auto lid = static_cast<std::int64_t>(it.get_local_id(0));
                            const std::int64_t at = first + lid * K_OUTPUTS;
                            if (at >= out_length_)
                                return;
                            const std::int64_t count = std::min(K_OUTPUTS, out_length_ - at);
                            write(row, at, count, convolve(lid * K_OUTPUTS, count));
                        }

                    private:
                        /** @brief Holds the type the taps are added in. */
                        using W = Accumulator<T>;

                        /** @brief Holds the sums of one item's outputs. */
                        struct Sums
                        {
                            /** @brief The sum of each output, in output order. */
                            W values[Indexing::K_CONVOLVE_TILE_OUTPUTS];
                        };

                        /** @brief Stages the taps and @p row's tile inputs from @p first on. */
                        void stage(const sycl::nd_item<1>& it, std::int64_t row,
                                   std::int64_t first) const
                        {
                            const auto group = static_cast<std::int64_t>(it.get_local_range(0));
                            const auto lid = static_cast<std::int64_t>(it.get_local_id(0));
                            const std::int64_t inputs =
                                Indexing::convolve_tile_inputs(it.get_local_range(0), tap_count_);
                            const std::int64_t span = std::min(inputs, signal_length_ - first);
                            const T* row_signal = signal_ + row * signal_length_ + first;
                            for (std::int64_t i = lid; i < span; i += group)
                                inputs_[Indexing::convolve_tile_slot(i)] = row_signal[i];
                            for (std::int64_t k = lid; k < tap_count_; k += group)
                                local_taps_[k] = taps_[k];
                        }

                        /** @brief Returns the sums of @p count outputs from offset @p offset. */
                        Sums convolve(std::int64_t offset, std::int64_t count) const
                        {
                            constexpr std::uint32_t K_OUTPUTS =
                                static_cast<std::uint32_t>(Indexing::K_CONVOLVE_TILE_OUTPUTS);
                            const auto taps = static_cast<std::uint32_t>(tap_count_);
                            const auto first = static_cast<std::uint32_t>(offset);
                            Sums sums{};
                            T window[K_OUTPUTS];
                            #pragma unroll
                            for (std::uint32_t r = 0; r < K_OUTPUTS; ++r)
                            {
                                const std::uint32_t slot =
                                    Indexing::convolve_tile_slot(first + r + taps - 1);
                                window[r] = r < count ? inputs_[slot] : T(0);
                            }
                            // The first output's input for tap k + 1 is at first + K - 2 - k.
                            std::uint32_t next = first + taps - 1;
                            #pragma unroll K_OUTPUTS
                            for (std::uint32_t k = 0; k + 1 < taps; ++k)
                            {
                                add_tap(sums, window, W(local_taps_[k]));
                                #pragma unroll
                                for (std::uint32_t r = K_OUTPUTS - 1; r > 0; --r)
                                    window[r] = window[r - 1];
                                --next;
                                window[0] = inputs_[Indexing::convolve_tile_slot(next)];
                            }
                            add_tap(sums, window, W(local_taps_[taps - 1]));
                            return sums;
                        }

                        /** @brief Adds one tap's products of @p window to @p sums. */
                        static void add_tap(Sums& sums, const T* window, W tap)
                        {
                            #pragma unroll
                            for (std::int64_t r = 0; r < Indexing::K_CONVOLVE_TILE_OUTPUTS; ++r)
                                sums.values[r] += W(window[r]) * tap;
                        }

                        /** @brief Writes @p count of @p sums from output @p at of @p row on. */
                        void write(std::int64_t row, std::int64_t at, std::int64_t count,
                                   const Sums& sums) const
                        {
                            T* row_out = out_ + row * out_length_ + at;
                            #pragma unroll
                            for (std::int64_t r = 0; r < Indexing::K_CONVOLVE_TILE_OUTPUTS; ++r)
                            {
                                if (r < count)
                                    row_out[r] = static_cast<T>(sums.values[r]);
                            }
                        }

                        /// @brief The samples of one signal row, L.
                        std::int64_t signal_length_;
                        /// @brief The taps, K.
                        std::int64_t tap_count_;
                        /// @brief The outputs of one row, L - K + 1.
                        std::int64_t out_length_;
                        /// @brief The tiles that cover one row's outputs.
                        std::int64_t tiles_per_row_;
                        /// @brief The dense signal rows, back to back.
                        const T* signal_;
                        /// @brief The taps.
                        const T* taps_;
                        /// @brief The dense output rows, back to back.
                        T* out_;
                        /// @brief The tile's inputs, at convolve_tile_slot of their offset.
                        LocalValues inputs_;
                        /// @brief The taps, staged once a group.
                        LocalValues local_taps_;
                };
            } // namespace Detail

            /**
             * @brief Writes `out[n] = sum_k signal[n + K - 1 - k] * taps[k]` per sample, a tile of
             *        `group * K_CONVOLVE_TILE_OUTPUTS` outputs a work-group of @p group items.
             * @pre convolve_tile_local_bytes of @p group and @p tap_count fits @p q's device.
             * @see docs/design/PUBLIC_SEAM/SOLVERS_AND_SIGNAL.md
             */
            template<typename T>
            sycl::event convolve_1d_tiled(sycl::queue& q, std::int64_t rows,
                                          std::int64_t signal_length, std::int64_t tap_count,
                                          const T* signal, const T* taps, T* out,
                                          std::size_t group, const std::vector<sycl::event>& deps)
            {
                const std::int64_t out_length =
                    Indexing::convolve_out_length(signal_length, tap_count);
                const std::int64_t per_tile = Indexing::convolve_tile_outputs(group);
                const std::int64_t tiles_per_row = (out_length + per_tile - 1) / per_tile;
                const std::size_t groups = static_cast<std::size_t>(rows * tiles_per_row);
                return q.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    using Tile = Detail::Convolve1dTile<T>;
                    typename Tile::LocalValues inputs(
                        sycl::range<1>(static_cast<std::size_t>(
                            Indexing::convolve_tile_slots(group, tap_count))), h);
                    typename Tile::LocalValues local_taps(
                        sycl::range<1>(static_cast<std::size_t>(tap_count)), h);
                    const sycl::nd_range<1> range(sycl::range<1>(groups * group),
                                                  sycl::range<1>(group));
                    h.parallel_for(range, Tile(signal_length, tap_count, tiles_per_row, signal,
                                               taps, out, inputs, local_taps));
                });
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
