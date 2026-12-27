/**************************************************************************/
/* span_meter.hpp                                                         */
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
 * @file span_meter.hpp
 * @brief Declares SpanMeter, which times a node on one device of a runtime.
 * @author Mustafa Garip
 * @see applications/benchmarks/device_ceilings/README.md
 */

#pragma once

#include <memory>
#include <optional>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <utility>

#include <sycl/sycl.hpp>
#include <SushiRuntime/api/graph/access.hpp>
#include <SushiRuntime/api/graph/graph.hpp>
#include <SushiRuntime/api/runtime/runtime.hpp>
#include <SushiRuntime/api/vocabulary/placement.hpp>

#include <SushiBLAS/benchmark_harness/device_warmer.hpp>

#include <ceilings_options.hpp>
#include <span_observer.hpp>

namespace SushiBLAS
{
    namespace Ceilings
    {
        /**
         * @brief Runs one node at a time on one device of a runtime and times it on the device
         *        clock, through the path the profiler's spans come from.
         * @see applications/benchmarks/device_ceilings/README.md
         */
        class SpanMeter final
        {
            public:
                /**
                 * @param runtime Must outlive the meter.
                 * @param options The device and the measurement protocol.
                 * @pre options.device is below the runtime's device count.
                 */
                SpanMeter(SushiRuntime::Runtime& runtime, const Options& options)
                    : runtime_(runtime), options_(options),
                      queue_(&runtime.advanced().queue(SushiRuntime::DeviceIndex{options.device})),
                      observer_(std::make_shared<SpanObserver>()),
                      handle_(runtime.add_run_observer(observer_))
                {

                }

                SpanMeter(const SpanMeter&) = delete;
                SpanMeter& operator=(const SpanMeter&) = delete;
                SpanMeter(SpanMeter&&) = delete;
                SpanMeter& operator=(SpanMeter&&) = delete;
                ~SpanMeter() = default;

                /** @brief Returns the queue of the measured device, which owns the buffers. */
                [[nodiscard]] sycl::queue& queue() const noexcept
                {
                    return *queue_;
                }

                /** @brief Returns the protocol and the device. */
                [[nodiscard]] const Options& options() const noexcept
                {
                    return options_;
                }

                /** @brief Returns the parallel compute units of the device; at least 1. */
                [[nodiscard]] std::size_t compute_units() const
                {
                    const std::size_t units =
                        runtime_.advanced().devices()[options_.device].compute_units;
                    return units == 0 ? 1 : units;
                }

                /** @brief Lets every measurement start with @p warmer working the device. */
                void keep_warm(Bench::DeviceWarmer warmer)
                {
                    warmer_ = std::move(warmer);
                }

                /** @brief Returns what works the device before a measurement, or null. */
                [[nodiscard]] Bench::DeviceWarmer* warmer() noexcept
                {
                    return warmer_.has_value() ? &*warmer_ : nullptr;
                }

                /**
                 * @brief Runs one node on the device and returns its span in nanoseconds.
                 * @param body Callable `(sycl::queue&, const std::vector<sycl::event>&)` that
                 *        returns the last `sycl::event`.
                 */
                template<typename Body>
                [[nodiscard]] std::uint64_t run_span(Body body)
                {
                    SushiRuntime::Graph graph = runtime_.graph();
                    graph.recorder().task(
                        SushiRuntime::Access(), std::move(body),
                        SushiRuntime::On(SushiRuntime::DeviceIndex{options_.device}));
                    graph.run().value();
                    return observer_->take_span_ns();
                }

            private:
                /// @brief The runtime whose graphs the meter runs.
                SushiRuntime::Runtime& runtime_;

                /// @brief The protocol and the device.
                Options options_;

                /// @brief The queue of the measured device, which owns the buffers the kernels use.
                sycl::queue* queue_;

                /// @brief Times each run on the device clock.
                std::shared_ptr<SpanObserver> observer_;

                /// @brief Removes the observer when the meter goes.
                SushiRuntime::RunObserverHandle handle_;

                /// @brief Works the device before a measurement; empty when nothing does.
                std::optional<Bench::DeviceWarmer> warmer_;
        };
    } // namespace Ceilings
} // namespace SushiBLAS
