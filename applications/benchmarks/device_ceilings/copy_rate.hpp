/**************************************************************************/
/* copy_rate.hpp                                                          */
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
 * @file copy_rate.hpp
 * @brief Declares measure_copy, the rate of a copy over a working set
 * @author Mustafa Garip
 * @see applications/benchmarks/device_ceilings/README.md
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>
#include <SushiRuntime/api/graph/dispatch_events.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/benchmark_harness/device_array.hpp>

#include <rate_protocol.hpp>
#include <span_meter.hpp>
#include <working_set_walk.hpp>

namespace SushiBLAS
{
    namespace Ceilings
    {
        /** @brief Holds how a launch shares the rows of two buffers among its groups. */
        struct CopyLaunch
        {
            std::size_t groups; /**< Work-groups; each copies rows no other one touches. */
            std::size_t local;  /**< Work-items of a group; a row holds one word of each. */
            std::size_t rows;   /**< Rows of each buffer a group copies in a pass. */
            RowOrder order;     /**< Which rows are a group's. */

            /** @brief Returns the first row of @p group. */
            [[nodiscard]] constexpr std::size_t first_row(std::size_t group) const noexcept
            {
                return order == RowOrder::Contiguous ? group * rows : group;
            }

            /** @brief Returns how far a group's next row is from the one before. */
            [[nodiscard]] constexpr std::size_t row_step() const noexcept
            {
                return order == RowOrder::Contiguous ? 1U : groups;
            }
        };

        /** @brief Copies @p first to @p second and back, one direction a pass. */
        template<typename Word>
        [[nodiscard]] sycl::event copy_back_and_forth(sycl::queue& queue, Word* first,
                                                      Word* second, const CopyLaunch& launch,
                                                      std::uint64_t passes,
                                                      const std::vector<sycl::event>& deps)
        {
            return queue.submit([&](sycl::handler& h)
            {
                h.depends_on(deps);
                const sycl::nd_range<1> range(launch.groups * launch.local, launch.local);
                h.parallel_for(range, [=](sycl::nd_item<1> item)
                {
                    const std::size_t begin =
                        launch.first_row(item.get_group(0)) * launch.local + item.get_local_id(0);
                    const std::size_t step = launch.row_step() * launch.local;
                    Word* from = first + begin;
                    Word* to = second + begin;
                    for (std::uint64_t pass = 0; pass < passes; ++pass)
                    {
                        for (std::size_t row = 0; row < launch.rows; ++row)
                            to[row * step] = from[row * step];
                        Word* const written = to;
                        to = from;
                        from = written;
                    }
                });
            });
        }

        /**
         * @brief Copies @p first to @p second and back, a kernel a pass, each after the one before.
         * @return The event of the last pass; the runtime is told of every one.
         */
        template<typename Word>
        [[nodiscard]] sycl::event copy_by_launches(sycl::queue& queue, Word* first, Word* second,
                                                   const CopyLaunch& launch, std::uint64_t passes,
                                                   const std::vector<sycl::event>& deps)
        {
            std::vector<sycl::event> before = deps;
            sycl::event copied;
            for (std::uint64_t pass = 0; pass < passes; ++pass)
            {
                copied = copy_back_and_forth(queue, first, second, launch, 1U, before);
                SushiRuntime::note_dispatch_event(copied);
                before.assign(1U, copied);
                std::swap(first, second);
            }
            return copied;
        }

        /**
         * @brief Measures a copy between two halves of a working set, in bytes read plus bytes
         *        written per second: the faster of one kernel for all passes and, for a set larger
         *        than the device's cache, a kernel a pass.
         * @param set_bytes Bytes of both buffers.
         * @return A Measurement with no run when the set has less than a row for a compute unit.
         * @throws std::bad_alloc when the device cannot hold the set.
         */
        [[nodiscard]] inline Measurement measure_copy(SpanMeter& spans, std::uint64_t set_bytes)
        {
            return visit_walk(spans, [&](const auto& walk)
            {
                using Word = typename std::decay_t<decltype(walk)>::Word;
                const std::size_t rows = set_bytes / 2U / walk.row_bytes();
                if (rows < spans.compute_units())
                    return Measurement{};
                const Bench::DeviceArray<Word> first(spans.queue(), rows * walk.local, Word(1U));
                const Bench::DeviceArray<Word> second(spans.queue(), rows * walk.local, Word(1U));
                const auto timed = [&](const CopyLaunch& launch, auto copy)
                {
                    const auto run = [&](std::uint64_t passes)
                    {
                        return spans.run_span(
                            [from = first.get(), to = second.get(), launch, passes, copy](
                                sycl::queue& q, const std::vector<sycl::event>& deps)
                        {
                            return copy(q, from, to, launch, passes, deps);
                        });
                    };
                    const double copied =
                        static_cast<double>(launch.groups * launch.rows * walk.row_bytes());
                    return measure_rate(spans.options(), spans.warmer(), run, 2.0 * copied, 1U);
                };

                const std::size_t groups = std::min(walk.resident, rows);
                const Measurement in_one =
                    timed(CopyLaunch{groups, walk.local, rows / groups, walk.order},
                          copy_back_and_forth<Word>);
                const Device::Profile profile =
                    Device::profile_for(spans.queue().get_device());
                if (set_bytes <= profile.cache_bytes)
                    return in_one;
                return faster(in_one, timed(CopyLaunch{rows, walk.local, 1U, walk.order},
                                            copy_by_launches<Word>));
            });
        }
    } // namespace Ceilings
} // namespace SushiBLAS
