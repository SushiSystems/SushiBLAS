/**************************************************************************/
/* device_meter.hpp                                                       */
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
 * @file device_meter.hpp
 * @brief Declares DeviceMeter, which measures the ceilings of one device of a runtime.
 * @author Mustafa Garip
 * @see applications/benchmarks/device_ceilings/README.md
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>
#include <SushiRuntime/api/data/buffer_storage.hpp>
#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/benchmark_harness/device_array.hpp>
#include <SushiBLAS/benchmark_harness/device_warmer.hpp>
#include <SushiBLAS/benchmark_harness/steady_clock.hpp>

#include <ceilings_options.hpp>
#include <ceilings_statistics.hpp>
#include <copy_rate.hpp>
#include <mixed_load.hpp>
#include <multiply_add_chains.hpp>
#include <rate_protocol.hpp>
#include <span_meter.hpp>

namespace SushiBLAS
{
    namespace Ceilings
    {
        /** @brief Names the element type a compute ceiling is measured in. */
        enum class ComputeKind : std::uint8_t
        {
            F16, /**< sycl::half. */
            F32, /**< float. */
            F64  /**< double. */
        };

        /** @brief Returns the name a ceilings file gives a compute kind. */
        [[nodiscard]] inline const char* compute_name(ComputeKind kind) noexcept
        {
            switch (kind)
            {
                case ComputeKind::F16:
                    return "f16";
                case ComputeKind::F32:
                    return "f32";
                case ComputeKind::F64:
                    return "f64";
            }
            return "unknown";
        }

        /**
         * @brief Measures the compute rate, the copy bandwidth and the launch floor of one device.
         * @see applications/benchmarks/device_ceilings/README.md
         */
        class DeviceMeter final
        {
            public:
                /**
                 * @param runtime Must outlive the meter.
                 * @param options The device and the measurement protocol.
                 * @pre options.device is below the runtime's device count.
                 */
                DeviceMeter(SushiRuntime::Runtime& runtime, const Options& options)
                    : spans_(runtime, options)
                {
                    if (options.warmup_ms <= 0.0)
                        return;
                    Bench::WarmthPolicy policy;
                    policy.settle_seconds = options.warmup_ms * 1.0e-3;
                    policy.limit_seconds = 2.0 * policy.settle_seconds;
                    policy.near_best = K_NEAR_BEST;
                    const auto load = std::make_shared<MixedLoad>(spans_);
                    spans_.keep_warm(Bench::DeviceWarmer([load] { return load->run(); },
                                                         Bench::SteadyClock{}, policy));
                }

                /** @brief Returns what times the kernels, for a kernel of a caller's own. */
                [[nodiscard]] SpanMeter& spans() noexcept
                {
                    return spans_;
                }

                /** @brief Returns whether the device computes in @p kind. */
                [[nodiscard]] bool supports(ComputeKind kind) const
                {
                    const sycl::device device = spans_.queue().get_device();
                    switch (kind)
                    {
                        case ComputeKind::F16:
                            return device.has(sycl::aspect::fp16);
                        case ComputeKind::F64:
                            return device.has(sycl::aspect::fp64);
                        case ComputeKind::F32:
                            return true;
                    }
                    return false;
                }

                /** @brief Measures the multiply-add rate in @p kind, in operations per second. */
                [[nodiscard]] Measurement measure_compute(ComputeKind kind)
                {
                    switch (kind)
                    {
                        case ComputeKind::F16:
                            return faster(measure_chains<ScalarChain<sycl::half>>(),
                                          measure_chains<HalfPairChain>());
                        case ComputeKind::F64:
                            return measure_chains<ScalarChain<double>>();
                        case ComputeKind::F32:
                            break;
                    }
                    return measure_chains<ScalarChain<float>>();
                }

                /** @brief Returns the bytes of both buffers of the copy ceiling. */
                [[nodiscard]] std::uint64_t copy_set_bytes() const noexcept
                {
                    return std::uint64_t{2} * spans_.options().stream_mib * 1024U * 1024U;
                }

                /**
                 * @brief Measures a copy larger than every cache, in bytes read plus written per
                 *        second.
                 * @throws std::bad_alloc when the device cannot hold the buffers.
                 */
                [[nodiscard]] Measurement measure_bandwidth()
                {
                    return measure_copy(spans_, copy_set_bytes());
                }

                /** @brief Returns the median device time of an empty kernel, in nanoseconds. */
                [[nodiscard]] double measure_launch_floor_ns()
                {
                    const auto run = [&]()
                    {
                        return spans_.run_span(
                            [](sycl::queue& queue,
                               const std::vector<sycl::event>& deps) -> sycl::event
                        {
                            return queue.submit([&](sycl::handler& h)
                            {
                                h.depends_on(deps);
                                h.single_task([]() {});
                            });
                        });
                    };
                    Bench::warm_device(spans_.warmer());
                    for (std::uint32_t i = 0; i < spans_.options().warmup; ++i)
                        static_cast<void>(run());

                    std::vector<double> spans;
                    const std::uint32_t samples = spans_.options().runs * 10U;
                    spans.reserve(samples);
                    for (std::uint32_t i = 0; i < samples; ++i)
                        spans.push_back(static_cast<double>(run()));
                    return summarize(std::move(spans)).median;
                }

            private:
                /// @brief The share of its best speed a device needs before a ceiling is measured.
                static constexpr double K_NEAR_BEST = 0.85;

                /**
                 * @brief Measures the multiply-add rate of one kind of chain.
                 * @tparam Chain A ScalarChain or HalfPairChain.
                 */
                template<typename Chain>
                [[nodiscard]] Measurement measure_chains()
                {
                    constexpr std::uint64_t K_MOST_ROUNDS =
                        std::numeric_limits<std::uint32_t>::max();
                    const std::size_t items = spans_.compute_units() * 4096U;
                    const Bench::DeviceArray<float> sink(spans_.queue(), items, 0.0F);
                    const auto run = [&](std::uint64_t scale)
                    {
                        const auto rounds =
                            static_cast<std::uint32_t>(std::min(scale, K_MOST_ROUNDS));
                        return spans_.run_span(
                            [out = sink.get(), items, rounds](
                                sycl::queue& queue, const std::vector<sycl::event>& deps)
                        {
                            return multiply_add_chains<Chain>(queue, out, items, rounds, deps);
                        });
                    };
                    return measure_rate(spans_.options(), spans_.warmer(), run,
                                        static_cast<double>(items) *
                                            operations_per_round<Chain>());
                }

                /// @brief Times the kernels.
                SpanMeter spans_;
        };
    } // namespace Ceilings
} // namespace SushiBLAS
