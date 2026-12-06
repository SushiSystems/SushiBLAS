/**************************************************************************/
/* test_regression_shared_views.cpp                                       */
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
 * @file test_regression_shared_views.cpp
 * @brief Tests that a reduction orders behind a write to its view of a shared allocation.
 * @author Mustafa Garip
 * @see tests/library/umbrella/README.md
 */

#include <vector>
#include <cstddef>
#include <optional>

#include <SushiBLAS/tensor/runtime_block.hpp>
#include <SushiBLAS/graph_probe/graph_probe.hpp>
#include <SushiBLAS/tensor_expectations/tensor_fill.hpp>
#include <SushiBLAS/tensor_expectations/tensor_comparison.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/elementwise/elementwise.hpp>
#include <SushiBLAS/reductions/reductions.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include "sentinel_fixture.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief Holds two disjoint views of one allocation, the second not at offset zero.
        class Medium_SentinelSharedViews : public Medium_Sentinel
        {
            protected:
                /** @brief The number of elements of each view. */
                static constexpr int64_t K_N = 8;

                /** @brief Builds the two views over one shared allocation and fills source with 3. */
                void SetUp() override
                {
                    Medium_Sentinel::SetUp();

                    auto storage = make_runtime_storage(TestEnvironment::runtime(),
                        static_cast<size_t>(2 * K_N) * sizeof(float),
                        SushiRuntime::Residency::Shared);

                    source.emplace(storage, SushiRuntime::span<const int64_t>(&K_N, 1),
                                   Core::DataType::Float32, 0);
                    packed.emplace(storage, SushiRuntime::span<const int64_t>(&K_N, 1),
                                   Core::DataType::Float32, K_N);
                    total = engine->create_tensor({1});
                    fill_tensor(*source, std::vector<float>(static_cast<size_t>(K_N), 3.0f));
                }

                /// @brief The producer's input, at offset zero.
                std::optional<Tensor> source;

                /// @brief The producer's output and the reduction's input, past offset zero.
                std::optional<Tensor> packed;

                /// @brief The sum of packed.
                Tensor total;
        };

        /**
         * @brief Tests that a reduction is ordered behind the op that wrote its view of a shared allocation.
         * @see tests/library/umbrella/README.md
         */
        TEST_F(Medium_SentinelSharedViews, ReductionsOrderAgainstViewsOfOneAllocation)
        {
            GraphProbe probe;

            // The sum's read of packed must be ordered behind mul's write.
            SushiBLAS::ElementwiseOps(probe.recorder()).mul(*source, *source, *packed);
            SushiBLAS::ReductionOps(probe.recorder()).sum(*packed, total);

            ASSERT_EQ(2u, probe.recorded_count());
            const auto tasks = probe.recorded_tasks();
            ASSERT_TRUE(tasks.has_value()) << tasks.error().message;
            EXPECT_EQ(1u, (*tasks)[1].dependency_count)
                << "The reduction reading `packed` must depend on the op that wrote it. "
                   "An in-degree of 0 means execute_reduction described its operand with "
                   "a bare data() pointer, so the tracker filed the read under a resource "
                   "nothing else touches and emitted no edge at all.";
        }

        /**
         * @brief Tests that the same pair of ops sums the products once they have run.
         * @see tests/library/umbrella/README.md
         */
        TEST_F(Medium_SentinelSharedViews, TheSumOfTheProductsIsTheSumOfTheSquares)
        {
            SushiBLAS::ElementwiseOps(recorder()).mul(*source, *source, *packed);
            SushiBLAS::ReductionOps(recorder()).sum(*packed, total);
            recording->run().value();

            expect_tensor_equal(total, std::vector<float>{static_cast<float>(K_N) * 9.0f});
        }
    } // namespace Test
} // namespace SushiBLAS
