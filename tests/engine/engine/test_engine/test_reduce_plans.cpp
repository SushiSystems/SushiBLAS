/**************************************************************************/
/* test_reduce_plans.cpp                                                  */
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
 * @file test_reduce_plans.cpp
 * @brief Tests the plan-taking forms of Reduce::reduce and Reduce::reduce_indexed.
 * @author Mustafa Garip
 */

#include <limits>
#include <algorithm>
#include <vector>
#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/engine_fixture/sushiblas_test.hpp>
#include <SushiBLAS/tensor_expectations/tensor_fill.hpp>
#include <SushiBLAS/tensor_expectations/tensor_readback.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>
namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief Holds the element count of the injected-plan cases.
            constexpr std::size_t K_ELEMENTS = 1000;

            /// @brief Holds an element count past the CPU's two-stage threshold.
            constexpr std::size_t K_TWO_STAGE_ELEMENTS = 100000;

            /// @brief Holds a value no case of this file reduces to.
            constexpr int64_t K_UNWRITTEN = -1;

            /// @brief Holds the (value, index) partial the index case folds.
            using Candidate = Reduce::IndexedValue<float>;

            /// @brief Holds the distinct values the sum case repeats: 0 up to 96.
            constexpr std::size_t K_VALUE_PERIOD = 97;

            /** @brief Returns K_TWO_STAGE_ELEMENTS whole numbers, element i holding i % 97. */
            std::vector<float> whole_number_values()
            {
                std::vector<float> values(K_TWO_STAGE_ELEMENTS);
                for (std::size_t i = 0; i < values.size(); ++i)
                    values[i] = static_cast<float>(i % K_VALUE_PERIOD);
                return values;
            }

            /**
             * @brief Returns the sum of whole_number_values().
             *
             * 100000 = 1030 * 97 + 90, so the sum is 1030 full periods of 0..96 (4656 each)
             * plus the first 90 values 0..89 (4005).
             */
            constexpr std::size_t whole_number_total()
            {
                return 1030 * 4656 + 4005;
            }
        }

        /// @brief Runs the reductions whose launch geometry the test chooses.
        class Medium_ReducePlans : public SushiBLASTest
        {
            protected:
                /** @brief Returns the queue every case submits to. */
                static sycl::queue& queue()
                {
                    return TestEnvironment::queue();
                }

                /** @brief Returns the exact INT64 sum of the first n values under geometry. */
                int64_t planned_sum(const Tensor& in, std::size_t n, const Reduce::Plan& geometry)
                {
                    auto out = engine->create_tensor({1}, Core::DataType::Int64);
                    auto partials = engine->create_tensor({8}, Core::DataType::Int64);
                    fill_tensor(out, {static_cast<float>(K_UNWRITTEN)});

                    Reduce::reduce<Reduce::ExactSum>(
                        queue(), geometry, in.data_as<int64_t>(), out.data_as<int64_t>(), n,
                        partials.data_as<int64_t>(),
                        [](int64_t value) { return value; },
                        [](int64_t value, [[maybe_unused]] std::size_t count) { return value; },
                        {}).wait();

                    return read_tensor<int64_t>(out)[0];
                }

                /** @brief Returns the index RunningArgMax elects over values under geometry. */
                int64_t planned_argmax(const Tensor& in, std::size_t n,
                                       const Reduce::Plan& geometry)
                {
                    auto out = engine->create_tensor({1}, Core::DataType::Int64);
                    auto partials = engine->create_tensor({8}, Core::DataType::Int64);
                    fill_tensor(out, {static_cast<float>(K_UNWRITTEN)});

                    // Eight INT64 elements are the 64 bytes four candidates take.
                    static_assert(4 * sizeof(Candidate) <= 8 * sizeof(int64_t),
                                  "The partials tensor must hold one candidate per work-group.");

                    const float* values = in.data_as<float>();
                    Reduce::reduce_indexed<Reduce::RunningArgMax>(
                        queue(), geometry, n,
                        [values](std::size_t i)
                        {
                            return Candidate{values[i], static_cast<std::int64_t>(i)};
                        },
                        out.data_as<int64_t>(), static_cast<Candidate*>(partials.data()),
                        [](Candidate best, [[maybe_unused]] std::size_t count)
                        {
                            return best.index;
                        },
                        {}).wait();

                    return read_tensor<int64_t>(out)[0];
                }
        };

        /**
         * @brief Tests that a two-stage geometry and the single pass elect the same index.
         */
        TEST_F(Medium_ReducePlans, AnInjectedPlanElectsTheSameIndex)
        {
            constexpr std::size_t K_FIRST_PEAK = 123;
            constexpr std::size_t K_SECOND_PEAK = 777;
            constexpr std::size_t K_NAN_AT = 500;

            // The maximum appears twice and a NaN sits between its two positions.
            std::vector<float> values(K_ELEMENTS, 1.0f);
            values[K_FIRST_PEAK] = 9.0f;
            values[K_SECOND_PEAK] = 9.0f;
            values[K_NAN_AT] = std::numeric_limits<float>::quiet_NaN();

            auto in = create_initialized_tensor<float>({static_cast<int64_t>(K_ELEMENTS)}, values);

            const int64_t staged = planned_argmax(in, K_ELEMENTS, Reduce::Plan{4, 8});
            const int64_t single = planned_argmax(in, K_ELEMENTS, Reduce::Plan{0, 1});

            EXPECT_EQ(static_cast<int64_t>(K_FIRST_PEAK), staged);
            EXPECT_EQ(staged, single);
        }

        /**
         * @brief Tests that the queue form and the plan form each give the exact sum.
         *
         * The values are whole numbers whose every partial sum a float holds exactly, so the
         * sum is the same in any fold order and the plan the queue form names cannot change it.
         */
        TEST_F(Medium_ReducePlans, TheQueueFormMatchesThePlanItComputes)
        {
            auto in = create_initialized_tensor<float>(
                {static_cast<int64_t>(K_TWO_STAGE_ELEMENTS)}, whole_number_values());
            // The partials the fold plans on this device, and never an empty tensor.
            const std::size_t capacity = std::max<std::size_t>(
                Reduce::planned_partials(Device::profile_for(queue()), K_TWO_STAGE_ELEMENTS), 1);
            auto partials = engine->create_tensor({static_cast<int64_t>(capacity)});
            auto by_queue = engine->create_tensor({1});
            auto by_plan = engine->create_tensor({1});
            fill_tensor(by_queue, {0.0f});
            fill_tensor(by_plan, {0.0f});

            const auto identity = [](float value) { return value; };
            const auto keep = [](float value, [[maybe_unused]] std::size_t count) { return value; };

            Reduce::reduce<Reduce::CompensatedSum>(
                queue(), in.data_as<float>(), by_queue.data_as<float>(), K_TWO_STAGE_ELEMENTS,
                partials.data_as<float>(), capacity, identity, keep, {}).wait();

            const Reduce::Plan geometry = Reduce::plan(
                Device::profile_for(queue()), K_TWO_STAGE_ELEMENTS, capacity);

            Reduce::reduce<Reduce::CompensatedSum>(
                queue(), geometry, in.data_as<float>(), by_plan.data_as<float>(),
                K_TWO_STAGE_ELEMENTS, partials.data_as<float>(), identity, keep, {}).wait();

            const float expected = static_cast<float>(whole_number_total());
            EXPECT_EQ(read_tensor<float>(by_queue)[0], expected);
            EXPECT_EQ(read_tensor<float>(by_plan)[0], expected);
        }
    } // namespace Test
} // namespace SushiBLAS
