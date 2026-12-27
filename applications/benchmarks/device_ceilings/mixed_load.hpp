/**************************************************************************/
/* mixed_load.hpp                                                         */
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
 * @file mixed_load.hpp
 * @brief Declares MixedLoad, work that keeps the cores and the memory of a device busy.
 * @author Mustafa Garip
 * @see applications/benchmarks/device_ceilings/README.md
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/benchmark_harness/device_array.hpp>
#include <SushiBLAS/benchmark_harness/steady_clock.hpp>

#include <copy_rate.hpp>
#include <multiply_add_chains.hpp>
#include <slowest_part.hpp>
#include <span_meter.hpp>
#include <working_set_walk.hpp>

namespace SushiBLAS
{
    namespace Ceilings
    {
        /**
         * @brief Runs FLOAT32 multiply-adds and then a copy larger than the caches. A device may
         *        keep its memory clock low under a load that leaves the memory alone.
         */
        class MixedLoad final
        {
            public:
                /** @brief Holds the seconds each of the two parts of a burst is sized for. */
                static constexpr double K_PART_SECONDS = 0.01;

                /**
                 * @brief Doubles the work of each part until it is long enough.
                 * @pre spans outlives the load.
                 * @throws std::bad_alloc when the device cannot hold the buffers.
                 */
                explicit MixedLoad(SpanMeter& spans)
                    : spans_(spans), items_(spans.compute_units() * 4096U),
                      rows_(rows_for(spans.queue().get_device())),
                      sink_(spans.queue(), items_, 0.0F),
                      first_(spans.queue(), rows_ * K_LOCAL, 1U),
                      second_(spans.queue(), rows_ * K_LOCAL, 1U)
                {
                    while (seconds_of([this] { compute(); }) < K_PART_SECONDS &&
                           rounds_ < K_MOST_ROUNDS)
                        rounds_ *= 2U;
                    while (seconds_of([this] { copy(); }) < K_PART_SECONDS &&
                           passes_ < K_MOST_PASSES)
                        passes_ *= 2U;
                }

                /**
                 * @brief Runs one burst and returns the seconds it takes when both parts are as far
                 *        behind their best as the slower one is now.
                 */
                double run()
                {
                    const double computing = seconds_of([this] { compute(); });
                    const double copying = seconds_of([this] { copy(); });
                    return 2.0 * K_PART_SECONDS * parts_.behind({computing, copying});
                }

            private:
                /// @brief Work-items of a group of the copy, and the words of one of its rows.
                static constexpr std::size_t K_LOCAL = 128;

                /// @brief The most bytes of both buffers.
                static constexpr std::uint64_t K_MOST_BYTES = std::uint64_t{256} << 20U;

                /// @brief The share of the device's memory the buffers may take.
                static constexpr std::uint64_t K_MEMORY_SHARE = 16;

                /// @brief The most rounds of the multiply-adds in a burst.
                static constexpr std::uint32_t K_MOST_ROUNDS = 1U << 20U;

                /// @brief The most passes of the copy in a burst.
                static constexpr std::uint64_t K_MOST_PASSES = 1U << 10U;

                /** @brief Returns the rows of each buffer on @p device; at least 1. */
                [[nodiscard]] static std::size_t rows_for(const sycl::device& device)
                {
                    const std::uint64_t bytes = std::min(
                        K_MOST_BYTES,
                        device.get_info<sycl::info::device::global_mem_size>() / K_MEMORY_SHARE);
                    return static_cast<std::size_t>(std::max<std::uint64_t>(
                        1U, bytes / 2U / (K_LOCAL * sizeof(std::uint32_t))));
                }

                /** @brief Returns the seconds @p work takes on the host clock. */
                template<typename Work>
                [[nodiscard]] static double seconds_of(const Work& work)
                {
                    const Bench::SteadyClock now;
                    const double begun = now();
                    work();
                    return now() - begun;
                }

                /** @brief Runs the multiply-adds, which touch no memory. */
                void compute()
                {
                    static_cast<void>(spans_.run_span(
                        [out = sink_.get(), items = items_, rounds = rounds_](
                            sycl::queue& queue, const std::vector<sycl::event>& deps)
                    {
                        return multiply_add_chains<ScalarChain<float>>(queue, out, items, rounds,
                                                                       deps);
                    }));
                }

                /** @brief Copies one buffer to the other and back. */
                void copy()
                {
                    const CopyLaunch launch{rows_, K_LOCAL, 1U, RowOrder::Contiguous};
                    static_cast<void>(spans_.run_span(
                        [from = first_.get(), to = second_.get(), launch, passes = passes_](
                            sycl::queue& queue, const std::vector<sycl::event>& deps)
                    {
                        return copy_by_launches(queue, from, to, launch, passes, deps);
                    }));
                }

                /// @brief Runs the kernels.
                SpanMeter& spans_;

                /// @brief Work-items of the multiply-adds.
                std::size_t items_;

                /// @brief Rows of each buffer of the copy.
                std::size_t rows_;

                /// @brief Takes one value a work-item, which keeps the multiply-adds alive.
                Bench::DeviceArray<float> sink_;

                /// @brief The one buffer of the copy.
                Bench::DeviceArray<std::uint32_t> first_;

                /// @brief The other buffer of the copy.
                Bench::DeviceArray<std::uint32_t> second_;

                /// @brief Rounds of each chain in a burst.
                std::uint32_t rounds_ = 256;

                /// @brief Passes of the copy in a burst.
                std::uint64_t passes_ = 1;

                /// @brief Compares the multiply-adds and the copy with their best times.
                SlowestPart<2> parts_;
        };
    } // namespace Ceilings
} // namespace SushiBLAS
