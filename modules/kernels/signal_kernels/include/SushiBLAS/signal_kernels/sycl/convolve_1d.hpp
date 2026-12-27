/**************************************************************************/
/* convolve_1d.hpp                                                        */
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

/**
 * @file convolve_1d.hpp
 * @brief Defines the SYCL kernel of the valid-mode one-dimensional convolution.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstdint>
#include <cstddef>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/launch/submit_nothing.hpp>

#include <SushiBLAS/signal_kernels/convolve_index.hpp>
#include <SushiBLAS/signal_kernels/convolve_tile_plan.hpp>
#include <SushiBLAS/signal_kernels/sycl/convolve_1d_tile.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Writes `out[n] = sum_k signal[n + K - 1 - k] * taps[k]`, a work-item a sample.
             * @param rows The dense rows, back to back in signal and out.
             * @param signal_length The samples in one signal row, L; at least tap_count.
             * @param tap_count The taps, K; at least 1.
             * @param out Holds `L - K + 1` samples per row; every one is written.
             * @see kernels/README.md
             */
            template<typename T>
            sycl::event convolve_1d_samples(sycl::queue& q, int64_t rows, int64_t signal_length,
                                            int64_t tap_count, const T* signal, const T* taps,
                                            T* out, const std::vector<sycl::event>& deps)
            {
                using W = Accumulator<T>;

                const int64_t out_length = Indexing::convolve_out_length(signal_length, tap_count);
                const int64_t total = rows * out_length;
                if (total <= 0)
                    return Launch::Detail::submit_nothing(q, deps);

                const std::size_t count = static_cast<std::size_t>(total);

                return q.submit([&](sycl::handler& handler)
                {
                    handler.depends_on(deps);
                    Launch::indexed(handler, q, count, [=](std::size_t flat)
                    {
                        const int64_t i = static_cast<int64_t>(flat);

                        // Neighbouring work-items take neighbouring samples, so reads coalesce.
                        const Indexing::ConvolveCoord at = Indexing::convolve_coord(i, out_length);
                        const int64_t row = at.row;
                        const int64_t n = at.n;
                        const T* row_signal = signal + row * signal_length;

                        // The taps are added in ascending k order on every device.
                        W total_value = W(0);
                        for (int64_t k = 0; k < tap_count; ++k)
                            total_value += W(row_signal[Indexing::convolve_source(n, tap_count, k)]) * W(taps[k]);

                        out[i] = static_cast<T>(total_value);
                    });
                });
            }

            /**
             * @brief Writes `out[n] = sum_k signal[n + K - 1 - k] * taps[k]` per sample, by tiles
             *        off a CPU where a tile fits local memory, else a work-item a sample.
             * @param signal_length The samples in one signal row, L; at least tap_count.
             * @param tap_count The taps, K; at least 1.
             * @param out Holds `L - K + 1` samples per row; every one is written.
             * @see docs/design/PUBLIC_SEAM/SOLVERS_AND_SIGNAL.md
             */
            template<typename T>
            sycl::event convolve_1d(sycl::queue& q, int64_t rows, int64_t signal_length,
                                    int64_t tap_count, const T* signal, const T* taps, T* out,
                                    const std::vector<sycl::event>& deps)
            {
                const Device::Profile& profile = Device::profile_for(q);
                const std::size_t group =
                    Launch::bounded_group_size(q, Indexing::K_CONVOLVE_TILE_GROUP);
                const int64_t outputs =
                    rows * Indexing::convolve_out_length(signal_length, tap_count);
                if (!profile.is_cpu && outputs > 0 &&
                    Indexing::convolve_tile_local_bytes(group, tap_count, sizeof(T)) <=
                        profile.local_mem_bytes)
                    return convolve_1d_tiled(q, rows, signal_length, tap_count, signal, taps, out,
                                             group, deps);
                return convolve_1d_samples(q, rows, signal_length, tap_count, signal, taps, out,
                                           deps);
            }
        }
    }
}
