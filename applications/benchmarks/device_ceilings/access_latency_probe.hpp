/**************************************************************************/
/* access_latency_probe.hpp                                               */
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
 * @file access_latency_probe.hpp
 * @brief Declares AccessLatencyProbe, the time of a dependent load at each working-set size.
 * @author Mustafa Garip
 * @see applications/benchmarks/device_ceilings/README.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/benchmark_harness/device_array.hpp>
#include <SushiBLAS/benchmark_harness/property_row.hpp>

#include <characteristic_probe.hpp>
#include <device_meter.hpp>
#include <rate_protocol.hpp>
#include <working_set_sizes.hpp>

namespace SushiBLAS
{
    namespace Ceilings
    {
        /**
         * @brief Returns, for each of @p nodes nodes, the node after it on one random cycle through
         *        all of them.
         * @pre nodes is at least 1.
         */
        [[nodiscard]] inline std::vector<std::uint32_t> random_cycle(std::uint32_t nodes)
        {
            constexpr std::uint64_t K_SEED = 0x5C5B1A5U;
            std::vector<std::uint32_t> next(nodes);
            std::iota(next.begin(), next.end(), 0U);
            std::mt19937_64 random(K_SEED);
            for (std::uint32_t i = nodes - 1U; i > 0U; --i)
                std::swap(next[i], next[static_cast<std::uint32_t>(random() % i)]);
            return next;
        }

        namespace Detail
        {
            /** @brief Holds the bytes between two nodes: past a cache line and its neighbour. */
            inline constexpr std::size_t K_NODE_BYTES = 128;

            /** @brief Holds the words of a node; the first one names the next node. */
            inline constexpr std::size_t K_NODE_WORDS = K_NODE_BYTES / sizeof(std::uint32_t);

            /** @brief Follows @p steps links from the node @p cursor holds, and leaves the last in it. */
            inline sycl::event follow_links(sycl::queue& queue, const std::uint32_t* words,
                                            std::uint32_t* cursor, std::uint64_t steps,
                                            const std::vector<sycl::event>& deps)
            {
                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    h.single_task([=]()
                    {
                        std::uint32_t node = *cursor;
                        for (std::uint64_t i = 0; i < steps; ++i)
                            node = words[static_cast<std::size_t>(node) * K_NODE_WORDS];
                        *cursor = node;
                    });
                });
            }

            /** @brief Writes a cycle into the first word of each node. */
            inline void lay_out(sycl::queue& queue, const std::vector<std::uint32_t>& cycle,
                                std::uint32_t* words)
            {
                const Bench::DeviceArray<std::uint32_t> next(queue, cycle.size(), 0U);
                queue.memcpy(next.get(), cycle.data(), cycle.size() * sizeof(std::uint32_t)).wait();
                const std::uint32_t* const from = next.get();
                queue.parallel_for(sycl::range<1>(cycle.size()), [=](sycl::id<1> id)
                {
                    words[id[0] * K_NODE_WORDS] = from[id[0]];
                }).wait();
            }
        } // namespace Detail

        /**
         * @brief Measures `access_latency`, in seconds a dependent load, at each working-set size.
         *
         * One work-item follows a random cycle through the set, and each run goes on where the one
         * before it stopped.
         * @see applications/benchmarks/device_ceilings/README.md
         */
        class AccessLatencyProbe final : public CharacteristicProbe
        {
            public:
                [[nodiscard]] const char* name() const noexcept override
                {
                    return "access_latency";
                }

                [[nodiscard]] std::vector<Bench::PropertyRow> measure(DeviceMeter& meter) override
                {
                    constexpr std::uint64_t K_FIRST_STEPS = 1024;
                    SpanMeter& spans = meter.spans();
                    sycl::queue& queue = spans.queue();
                    const std::uint64_t largest = largest_working_set(
                        queue.get_device(), spans.options().stream_mib * 1024U * 1024U);
                    const Bench::DeviceArray<std::uint32_t> set(
                        queue, largest / sizeof(std::uint32_t), 0U);

                    std::vector<Bench::PropertyRow> rows;
                    for (const std::uint64_t bytes : working_set_sizes(largest))
                    {
                        Detail::lay_out(queue,
                                        random_cycle(static_cast<std::uint32_t>(
                                            bytes / Detail::K_NODE_BYTES)),
                                        set.get());
                        const Bench::DeviceArray<std::uint32_t> cursor(queue, 1, 0U);
                        const auto run = [&](std::uint64_t steps)
                        {
                            return spans.run_span(
                                [words = set.get(), at = cursor.get(), steps](
                                    sycl::queue& q, const std::vector<sycl::event>& deps)
                            {
                                return Detail::follow_links(q, words, at, steps, deps);
                            });
                        };
                        const Measurement measured =
                            measure_rate(spans.options(), spans.warmer(), run, 1.0,
                                         K_FIRST_STEPS);
                        if (measured.runs == 0)
                            continue;
                        rows.push_back(time_row(name(), measured));
                        rows.back().size = bytes;
                    }
                    return rows;
                }
        };
    } // namespace Ceilings
} // namespace SushiBLAS
