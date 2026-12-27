/**************************************************************************/
/* read_bandwidth_probe.hpp                                               */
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
 * @file read_bandwidth_probe.hpp
 * @brief Declares ReadBandwidthProbe, the read rate of a device at each working-set size.
 * @author Mustafa Garip
 * @see applications/benchmarks/device_ceilings/README.md
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/benchmark_harness/device_array.hpp>
#include <SushiBLAS/benchmark_harness/property_row.hpp>

#include <characteristic_probe.hpp>
#include <device_meter.hpp>
#include <rate_protocol.hpp>
#include <working_set_sizes.hpp>
#include <working_set_walk.hpp>

namespace SushiBLAS
{
    namespace Ceilings
    {
        namespace Detail
        {
            /** @brief Holds how a launch walks its working set, in runs of neighbouring blocks. */
            struct ReadLaunch
            {
                std::size_t groups;       /**< Work-groups; each walks the runs in its own order. */
                std::size_t local;        /**< Work-items of a group; a row has a word of each. */
                std::uint64_t runs;       /**< Runs of the working set, a power of two. */
                std::uint64_t run_blocks; /**< Blocks of a run, read in order. */
            };

            /** @brief Holds the bytes of a run: long enough for a prefetcher to follow. */
            inline constexpr std::uint64_t K_RUN_BYTES = 64U * 1024U;

            /** @brief Returns the exclusive or of a word's parts. */
            [[nodiscard]] inline std::uint32_t folded(std::uint32_t word) noexcept
            {
                return word;
            }

            /** @brief Returns the exclusive or of a word's parts. */
            [[nodiscard]] inline std::uint32_t folded(const sycl::uint4& word) noexcept
            {
                return word[0] ^ word[1] ^ word[2] ^ word[3];
            }

            /**
             * @brief Reads @p steps blocks a work-group, each block ROWS rows of the group's width.
             * @param sink One value a work-item, which keeps the reads alive.
             */
            template<typename Word, std::size_t ROWS>
            sycl::event read_blocks(sycl::queue& queue, const Word* set, std::uint32_t* sink,
                                    const ReadLaunch& launch, std::uint64_t steps,
                                    const std::vector<sycl::event>& deps)
            {
                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    const sycl::nd_range<1> range(launch.groups * launch.local, launch.local);
                    h.parallel_for(range, [=](sycl::nd_item<1> item)
                    {
                        const std::uint64_t group = item.get_group(0);
                        const std::size_t lane = item.get_local_id(0);
                        std::uint64_t run = first_run(group, launch.runs);
                        std::uint64_t block = 0;
                        std::array<Word, ROWS> sums{};
                        for (std::uint64_t i = 0; i < steps; ++i)
                        {
                            const Word* const words =
                                set + (run * launch.run_blocks + block) * launch.local * ROWS +
                                lane;
                            for (std::size_t row = 0; row < ROWS; ++row)
                                sums[row] ^= words[row * launch.local];
                            if (++block == launch.run_blocks)
                            {
                                block = 0;
                                run = next_run(run, group, launch.runs);
                            }
                        }
                        std::uint32_t sum = 0;
                        for (std::size_t row = 0; row < ROWS; ++row)
                            sum ^= folded(sums[row]);
                        sink[item.get_global_id(0)] = sum;
                    });
                });
            }
        } // namespace Detail

        /**
         * @brief Measures `read_bandwidth`, in bytes per second, at each working-set size.
         *
         * Every work-group reads the same set in an order of its own, so a set that fits a cache
         * is read from that cache by every compute unit, and a larger one is not read from the
         * lines another group just brought.
         * @see applications/benchmarks/device_ceilings/README.md
         */
        class ReadBandwidthProbe final : public CharacteristicProbe
        {
            public:
                [[nodiscard]] const char* name() const noexcept override
                {
                    return "read_bandwidth";
                }

                [[nodiscard]] std::vector<Bench::PropertyRow> measure(DeviceMeter& meter) override
                {
                    return visit_walk(meter.spans(), [&](const auto& walk)
                    {
                        return sweep(meter.spans(), walk);
                    });
                }

            private:
                /** @brief Times the kernel at each size. */
                template<typename WalkT>
                [[nodiscard]] std::vector<Bench::PropertyRow> sweep(SpanMeter& spans,
                                                                    const WalkT& walk) const
                {
                    using Word = typename WalkT::Word;
                    constexpr std::size_t K_ROWS = WalkT::K_ROWS;
                    sycl::queue& queue = spans.queue();
                    const std::uint64_t largest = largest_working_set(
                        queue.get_device(), spans.options().stream_mib * 1024U * 1024U);

                    const Bench::DeviceArray<Word> set(queue, largest / sizeof(Word), Word(1U));
                    const Bench::DeviceArray<std::uint32_t> sink(queue, walk.groups * walk.local,
                                                                 0U);
                    std::vector<Bench::PropertyRow> rows;
                    for (const std::uint64_t bytes : working_set_sizes(largest))
                    {
                        const std::uint64_t run_bytes = std::min(bytes, Detail::K_RUN_BYTES);
                        const Detail::ReadLaunch launch{walk.groups, walk.local, bytes / run_bytes,
                                                        run_bytes / walk.block_bytes()};
                        const auto run = [&](std::uint64_t steps)
                        {
                            return spans.run_span(
                                [words = set.get(), out = sink.get(), launch, steps](
                                    sycl::queue& q, const std::vector<sycl::event>& deps)
                            {
                                return Detail::read_blocks<Word, K_ROWS>(q, words, out, launch,
                                                                         steps, deps);
                            });
                        };
                        const double per_step =
                            static_cast<double>(walk.groups * walk.block_bytes());
                        const Measurement measured = measure_rate(spans.options(), spans.warmer(), run, per_step);
                        if (measured.runs == 0)
                            continue;
                        rows.push_back(rate_row(name(), "B/s", measured));
                        rows.back().size = bytes;
                    }
                    return rows;
                }
        };
    } // namespace Ceilings
} // namespace SushiBLAS
