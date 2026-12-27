/**************************************************************************/
/* transfer_probe.hpp                                                     */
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
 * @file transfer_probe.hpp
 * @brief Declares TransferProbe, the rate of a copy between the host and the device.
 * @author Mustafa Garip
 * @see applications/benchmarks/device_ceilings/README.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/benchmark_harness/device_array.hpp>
#include <SushiBLAS/benchmark_harness/property_row.hpp>

#include <characteristic_probe.hpp>
#include <device_meter.hpp>
#include <host_clock.hpp>
#include <rate_protocol.hpp>

namespace SushiBLAS
{
    namespace Ceilings
    {
        /** @brief Names the way a transfer goes. */
        enum class Transfer : std::uint8_t
        {
            Upload,  /**< From pinned host memory to the device. */
            Download /**< From the device to pinned host memory. */
        };

        /** @brief Measures `upload` or `download`, in bytes per second on the host clock. */
        class TransferProbe final : public CharacteristicProbe
        {
            public:
                /** @brief Keeps the way to measure. */
                explicit TransferProbe(Transfer way) noexcept : way_(way)
                {

                }

                [[nodiscard]] const char* name() const noexcept override
                {
                    return way_ == Transfer::Upload ? "upload" : "download";
                }

                [[nodiscard]] std::vector<Bench::PropertyRow> measure(DeviceMeter& meter) override
                {
                    constexpr std::size_t K_SMALLEST = 4U * 1024U;
                    constexpr std::size_t K_LARGEST = 64U * 1024U * 1024U;
                    sycl::queue& queue = meter.spans().queue();
                    const Bench::DeviceArray<std::uint8_t> device(queue, K_LARGEST, 0U);
                    const auto release = [&queue](std::uint8_t* memory)
                    {
                        sycl::free(memory, queue);
                    };
                    const std::unique_ptr<std::uint8_t, decltype(release)> host(
                        sycl::malloc_host<std::uint8_t>(K_LARGEST, queue), release);
                    if (host == nullptr)
                        throw std::bad_alloc();
                    queue.fill(host.get(), std::uint8_t{0}, K_LARGEST).wait();

                    const bool up = way_ == Transfer::Upload;
                    const std::uint8_t* const source = up ? host.get() : device.get();
                    std::uint8_t* const target = up ? device.get() : host.get();
                    std::vector<Bench::PropertyRow> rows;
                    for (std::size_t bytes = K_SMALLEST; bytes <= K_LARGEST; bytes *= 4U)
                    {
                        const auto run = [&](std::uint64_t copies)
                        {
                            return host_nanoseconds([&]()
                            {
                                for (std::uint64_t i = 0; i < copies; ++i)
                                    queue.memcpy(target, source, bytes).wait();
                            });
                        };
                        const Measurement measured = measure_rate(
                            meter.spans().options(), meter.spans().warmer(), run,
                            static_cast<double>(bytes), 1U);
                        if (measured.runs == 0)
                            continue;
                        rows.push_back(rate_row(name(), "B/s", measured));
                        rows.back().size = bytes;
                    }
                    return rows;
                }

            private:
                /// @brief The way to measure.
                Transfer way_;
        };
    } // namespace Ceilings
} // namespace SushiBLAS
