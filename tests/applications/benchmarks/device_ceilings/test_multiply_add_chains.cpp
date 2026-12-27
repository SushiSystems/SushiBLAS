/**************************************************************************/
/* test_multiply_add_chains.cpp                                           */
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
 * @file test_multiply_add_chains.cpp
 * @brief Tests what the chains of the compute ceiling compute and how many operations.
 * @author Mustafa Garip
 * @see tests/applications/benchmarks/device_ceilings/README.md
 */

#include <cstddef>
#include <vector>

#include <gtest/gtest.h>

#include <sycl/sycl.hpp>

#include <SushiBLAS/benchmark_harness/device_array.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <multiply_add_chains.hpp>
#include <span_meter.hpp>

#include "applications/benchmarks/device_ceilings/quick_protocol.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_MultiplyAddChains, AStepOfAPairComputesBothElements)
        {
            using Pair = Ceilings::HalfPairChain;

            const Pair::Value next =
                Pair::step(Pair::filled(2.0F), Pair::filled(3.0F), Pair::filled(1.0F));

            EXPECT_FLOAT_EQ(Pair::total(next), 14.0F);
        }

        TEST(Small_MultiplyAddChains, ARoundOfPairsCountsTwiceTheOperations)
        {
            EXPECT_DOUBLE_EQ(Ceilings::operations_per_round<Ceilings::ScalarChain<float>>(), 256.0);
            EXPECT_DOUBLE_EQ(Ceilings::operations_per_round<Ceilings::HalfPairChain>(), 512.0);
        }

        // Each step halves a chain's distance to 0.5, so sixteen divide it by 65536.
        TEST(Medium_MultiplyAddChains, AWorkItemStoresTheSumOfItsChains)
        {
            constexpr std::size_t K_ITEMS = 5;
            Ceilings::SpanMeter spans(TestEnvironment::runtime(), quick_protocol());
            sycl::queue& queue = spans.queue();
            const Bench::DeviceArray<float> sink(queue, K_ITEMS, 0.0F);

            Ceilings::multiply_add_chains<Ceilings::ScalarChain<float>>(queue, sink.get(), K_ITEMS,
                                                                        1U, {})
                .wait();

            std::vector<float> sums(K_ITEMS);
            queue.copy(sink.get(), sums.data(), K_ITEMS).wait();
            const std::vector<float> expected{4.0F + 24.0F / 65536.0F, 4.0F + 32.0F / 65536.0F,
                                              4.0F + 40.0F / 65536.0F, 4.0F + 48.0F / 65536.0F,
                                              4.0F + 56.0F / 65536.0F};
            EXPECT_EQ(sums, expected);
        }
    } // namespace Test
} // namespace SushiBLAS
