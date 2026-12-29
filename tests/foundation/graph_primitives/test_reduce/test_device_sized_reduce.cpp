/**************************************************************************/
/* test_device_sized_reduce.cpp                                           */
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
 * @file test_device_sized_reduce.cpp
 * @brief Tests that reduce() with a device count gives one result on every layer of the runtime.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>
#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/graph_primitives/combiners.hpp>
#include <SushiBLAS/graph_primitives/reduce.hpp>
#include "../device_sized_harness.hpp"
#include "../runtime_port_calls.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns n floats from 0.1 to 1.112 that repeat every 1013 elements in a scattered order. */
            std::vector<float> scattered_fractions(std::size_t n)
            {
                std::vector<float> values;
                values.reserve(n);
                for (std::size_t i = 0; i < n; ++i)
                    values.push_back(static_cast<float>((i * 7919u) % 1013u) * 0.001f + 0.1f);
                return values;
            }

            /** @brief Returns a buffer of runtime that holds values, element for element. */
            SushiRuntime::Buffer<float> buffer_holding(SushiRuntime::Runtime& runtime,
                                                       const std::vector<float>& values)
            {
                SushiRuntime::Buffer<float> buffer = runtime.buffer<float>(values.size()).value();
                for (std::size_t i = 0; i < values.size(); ++i)
                    buffer[i] = values[i];
                return buffer;
            }
        } // namespace

        /** @brief Tests reduce() with a device count on every layer as the count changes. */
        TEST(Medium_GraphPrimitivesDeviceSized,
             ReduceMatchesTheSchedulerOnEveryLayerAsTheCountChanges)
        {
            using namespace DeviceSized;

            constexpr std::size_t K_CAPACITY = 70000;
            expect_every_layer_matches_scheduler([](Runtime& runtime, bool replay)
            {
                Harness harness(runtime, K_CAPACITY);
                auto values = buffer_holding(runtime, scattered_fractions(K_CAPACITY));
                auto result = runtime.buffer<float>(1).value();
                auto bits = runtime.buffer<std::uint32_t>(1).value();

                auto graph = runtime.graph();
                harness.add_producer(graph);
                RuntimePort::reduce(graph.recorder(), values, result,
                                        harness.device_count(K_CAPACITY), Sum<float>{}).value();
                const float* r = result.data();
                std::uint32_t* b = bits.data();
                // The float result reaches the digest as its bit pattern.
                graph.add(std::size_t{1}, Reads(result), Writes(bits),
                          [r, b](std::size_t)
                          {
                              std::uint32_t word = 0;
                              std::memcpy(&word, r, sizeof(word));
                              b[0] = word;
                          });
                harness.add_digest(graph, bits, 1);
                return harness.record(graph, replay);
            });
        }
    } // namespace Test
} // namespace SushiBLAS
