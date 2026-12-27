/**************************************************************************/
/* test_span_meter.cpp                                                    */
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
 * @file test_span_meter.cpp
 * @brief Tests that SpanMeter times the kernel it is handed on the chosen device.
 * @author Mustafa Garip
 * @see tests/applications/benchmarks/device_ceilings/README.md
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <sycl/sycl.hpp>

#include <SushiBLAS/test_runner/test_environment.hpp>

#include <ceilings_options.hpp>
#include <span_meter.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Medium_SpanMeter, AKernelHasASpan)
        {
            constexpr std::size_t K_ITEMS = 1U << 20U;
            Ceilings::SpanMeter meter(TestEnvironment::runtime(), Ceilings::Options{});
            float* const memory = sycl::malloc_device<float>(K_ITEMS, meter.queue());
            ASSERT_NE(memory, nullptr);

            const std::uint64_t span = meter.run_span(
                [memory](sycl::queue& queue, const std::vector<sycl::event>& deps)
            {
                return queue.fill(memory, 1.0F, K_ITEMS, deps);
            });

            sycl::free(memory, meter.queue());
            EXPECT_GT(span, std::uint64_t{0});
        }

        TEST(Medium_SpanMeter, TheDeviceHasAComputeUnit)
        {
            const Ceilings::SpanMeter meter(TestEnvironment::runtime(), Ceilings::Options{});

            EXPECT_GE(meter.compute_units(), std::size_t{1});
        }
    } // namespace Test
} // namespace SushiBLAS
