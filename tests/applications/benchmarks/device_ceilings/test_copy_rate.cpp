/**************************************************************************/
/* test_copy_rate.cpp                                                     */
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
 * @file test_copy_rate.cpp
 * @brief Tests which rows the copy kernel moves and which set has no rate.
 * @author Mustafa Garip
 * @see tests/applications/benchmarks/device_ceilings/README.md
 */

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include <sycl/sycl.hpp>

#include <SushiBLAS/benchmark_harness/device_array.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <copy_rate.hpp>
#include <span_meter.hpp>

#include "applications/benchmarks/device_ceilings/quick_protocol.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Copies with the rows of a buffer shared out in one order at a time. */
        class Medium_CopyRateOrders : public ::testing::TestWithParam<Ceilings::RowOrder>
        {

        };

        TEST_P(Medium_CopyRateOrders, APassCopiesEveryRowOfEveryGroup)
        {
            const Ceilings::CopyLaunch launch{3, 4, 5, GetParam()};
            constexpr std::size_t K_WORDS = 60;
            Ceilings::SpanMeter spans(TestEnvironment::runtime(), quick_protocol());
            sycl::queue& queue = spans.queue();
            std::vector<std::uint32_t> source(K_WORDS);
            std::iota(source.begin(), source.end(), 1U);
            const Bench::DeviceArray<std::uint32_t> first(queue, K_WORDS, 0U);
            const Bench::DeviceArray<std::uint32_t> second(queue, K_WORDS, 0U);
            queue.copy(source.data(), first.get(), K_WORDS).wait();

            Ceilings::copy_back_and_forth(queue, first.get(), second.get(), launch, 1U, {})
                .wait();

            std::vector<std::uint32_t> copied(K_WORDS);
            queue.copy(second.get(), copied.data(), K_WORDS).wait();
            EXPECT_EQ(copied, source);
        }

        INSTANTIATE_TEST_SUITE_P(Orders, Medium_CopyRateOrders,
                                 ::testing::Values(Ceilings::RowOrder::Contiguous,
                                                   Ceilings::RowOrder::Interleaved),
                                 [](const auto& info)
                                 {
                                     return info.param == Ceilings::RowOrder::Contiguous
                                                ? "Contiguous"
                                                : "Interleaved";
                                 });

        TEST(Medium_CopyRate, AKernelAPassCopiesThereBackAndThereAgain)
        {
            constexpr std::size_t K_WORDS = 20;
            const Ceilings::CopyLaunch launch{5, 4, 1, Ceilings::RowOrder::Interleaved};
            Ceilings::SpanMeter spans(TestEnvironment::runtime(), quick_protocol());
            sycl::queue& queue = spans.queue();
            std::vector<std::uint32_t> source(K_WORDS);
            std::iota(source.begin(), source.end(), 1U);
            const Bench::DeviceArray<std::uint32_t> first(queue, K_WORDS, 0U);
            const Bench::DeviceArray<std::uint32_t> second(queue, K_WORDS, 0U);
            queue.copy(source.data(), first.get(), K_WORDS).wait();

            Ceilings::copy_by_launches(queue, first.get(), second.get(), launch, 3U, {}).wait();

            std::vector<std::uint32_t> copied(K_WORDS);
            queue.copy(second.get(), copied.data(), K_WORDS).wait();
            EXPECT_EQ(copied, source);
        }

        TEST(Medium_CopyRate, ASetWithoutARowForAComputeUnitHasNoRun)
        {
            Ceilings::SpanMeter spans(TestEnvironment::runtime(), quick_protocol());

            EXPECT_EQ(Ceilings::measure_copy(spans, 0U).runs, 0);
        }
    } // namespace Test
} // namespace SushiBLAS
