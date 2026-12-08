/**************************************************************************/
/* test_folding_reduction.cpp                                             */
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
 * @file test_folding_reduction.cpp
 * @brief Tests that the folding dispatcher submits one command with a fold counter and keeps the bits of the two-launch fold.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/engine_fixture/sushiblas_test.hpp>
#include <SushiBLAS/tensor_expectations/tensor_readback.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/reductions/folding_reduction.hpp>
#include <SushiBLAS/reductions/reduction_scratch.hpp>
#include <SushiBLAS/reductions/reduce_identity_finalize.hpp>
#include <SushiBLAS/reductions/reduce_identity_transform.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief Holds an element count past the CPU's two-stage threshold.
            constexpr std::size_t K_STAGED_ELEMENTS = 100000;

            /// @brief Holds the distinct values the exact sum repeats: 0 up to 96.
            constexpr std::size_t K_VALUE_PERIOD = 97;

            /**
             * @brief Holds the sum of K_STAGED_ELEMENTS values i % 97: 1030 periods of 0..96
             *        (4656 each) and the values 0..89 (4005).
             */
            constexpr float K_WHOLE_NUMBER_TOTAL = 1030.0f * 4656.0f + 4005.0f;

            /** @brief Names the dispatcher of a plain compensated sum. */
            using SumDispatch =
                Dispatch::FoldingReductionDispatch<Reduce::CompensatedSum,
                                                   Dispatch::ReduceIdentityTransform,
                                                   Dispatch::ReduceIdentityFinalize>;

            /** @brief Returns K_STAGED_ELEMENTS whole numbers, element i holding i % 97. */
            std::vector<float> whole_number_values()
            {
                std::vector<float> values(K_STAGED_ELEMENTS);
                for (std::size_t i = 0; i < values.size(); ++i)
                    values[i] = static_cast<float>(i % K_VALUE_PERIOD);
                return values;
            }

            /** @brief Returns K_STAGED_ELEMENTS values no fold order sums to the same bits by chance. */
            std::vector<float> graded_values()
            {
                std::vector<float> values(K_STAGED_ELEMENTS);
                for (std::size_t i = 0; i < values.size(); ++i)
                    values[i] = 0.1f + static_cast<float>(i % 31) * 0.031f;
                return values;
            }
        } // namespace

        /** @brief Runs the folding dispatcher's SYCL path with a fold counter cell. */
        class Medium_ReductionFoldCounter : public SushiBLASTest
        {
            protected:
                /** @brief Skips the case on a device that does not take the one-launch fold. */
                void SetUp() override
                {
                    SushiBLASTest::SetUp();
                    sycl::queue& q = TestEnvironment::queue();
                    const bool one_launch =
                        Reduce::staged_fold_of(q.get_device()) == Reduce::StagedFold::OneLaunch &&
                        Reduce::planned_groups(Device::profile_for(q), K_STAGED_ELEMENTS) > 0;
                    if (!one_launch)
                        GTEST_SKIP() << "the device does not take the staged one-launch fold";
                }

                /** @brief Returns the partials the fold plans for K_STAGED_ELEMENTS here. */
                static std::size_t partials()
                {
                    return Reduce::planned_partials(Device::profile_for(TestEnvironment::queue()),
                                                    K_STAGED_ELEMENTS);
                }

                /** @brief Returns a zeroed UINT32 cell for the fold counter. */
                Tensor zero_cell()
                {
                    Tensor cell = engine->create_tensor({1}, Core::DataType::UInt32);
                    TestEnvironment::queue().memset(cell.data(), 0, sizeof(std::uint32_t)).wait();
                    return cell;
                }

                /** @brief Returns the scratch the dispatcher is handed: partials and the cell. */
                static Dispatch::ReductionScratch<float> scratch_of(Tensor& partial_store,
                                                                    Tensor& cell)
                {
                    return Dispatch::ReductionScratch<float>{
                        partial_store.data_as<float>(), partials(),
                        Reduce::FoldCounter{static_cast<std::uint32_t*>(cell.data())}};
                }
        };

        TEST_F(Medium_ReductionFoldCounter, AFoldingDispatchWithAFoldCounterSubmitsOneCommand)
        {
            const Tensor in = create_initialized_tensor<float>(
                {static_cast<int64_t>(K_STAGED_ELEMENTS)}, whole_number_values());
            Tensor out = create_initialized_tensor<float>({1}, {0.0f});
            Tensor partial_store = engine->create_tensor({static_cast<int64_t>(partials())});
            Tensor cell = zero_cell();

            const Device::SubmittedEvents submitted = SumDispatch(
                Dispatch::ReduceIdentityTransform{}, Dispatch::ReduceIdentityFinalize{})(
                TestEnvironment::queue(), in.data_as<float>(), out.data_as<float>(),
                static_cast<int64_t>(K_STAGED_ELEMENTS), scratch_of(partial_store, cell), {});
            submitted.wait();

            EXPECT_EQ(submitted.events().size(), std::size_t{1});
        }

        TEST_F(Medium_ReductionFoldCounter, TwoFoldsInARowOnOneFoldCounterBothGiveTheExactSum)
        {
            const Tensor in = create_initialized_tensor<float>(
                {static_cast<int64_t>(K_STAGED_ELEMENTS)}, whole_number_values());
            Tensor first = create_initialized_tensor<float>({1}, {0.0f});
            Tensor second = create_initialized_tensor<float>({1}, {0.0f});
            Tensor partial_store = engine->create_tensor({static_cast<int64_t>(partials())});
            Tensor cell = zero_cell();
            const SumDispatch dispatch(Dispatch::ReduceIdentityTransform{},
                                       Dispatch::ReduceIdentityFinalize{});

            const sycl::event done_first = dispatch(
                TestEnvironment::queue(), in.data_as<float>(), first.data_as<float>(),
                static_cast<int64_t>(K_STAGED_ELEMENTS), scratch_of(partial_store, cell), {});
            dispatch(TestEnvironment::queue(), in.data_as<float>(), second.data_as<float>(),
                     static_cast<int64_t>(K_STAGED_ELEMENTS), scratch_of(partial_store, cell),
                     {done_first}).wait();

            EXPECT_EQ(read_tensor<float>(first)[0], K_WHOLE_NUMBER_TOTAL);
            EXPECT_EQ(read_tensor<float>(second)[0], K_WHOLE_NUMBER_TOTAL);
            EXPECT_EQ(read_tensor<std::uint32_t>(cell)[0], 0u);
        }

        TEST_F(Medium_ReductionFoldCounter, TheOneLaunchFoldGivesTheBitsOfTheTwoLaunchFold)
        {
            sycl::queue& q = TestEnvironment::queue();
            const Tensor in = create_initialized_tensor<float>(
                {static_cast<int64_t>(K_STAGED_ELEMENTS)}, graded_values());
            Tensor one_launch = create_initialized_tensor<float>({1}, {0.0f});
            Tensor two_launch = create_initialized_tensor<float>({1}, {0.0f});
            Tensor partial_store = engine->create_tensor({static_cast<int64_t>(partials())});
            Tensor cell = zero_cell();
            const float* values = in.data_as<float>();

            SumDispatch(Dispatch::ReduceIdentityTransform{}, Dispatch::ReduceIdentityFinalize{})(
                q, values, one_launch.data_as<float>(), static_cast<int64_t>(K_STAGED_ELEMENTS),
                scratch_of(partial_store, cell), {}).wait();
            Reduce::reduce_staged<Reduce::CompensatedSum>(
                q, Reduce::StagedFold::TwoLaunch,
                Reduce::plan(Device::profile_for(q), K_STAGED_ELEMENTS, partials()),
                K_STAGED_ELEMENTS, [values](std::size_t i) { return values[i]; },
                two_launch.data_as<float>(), partial_store.data_as<float>(),
                [](float value, [[maybe_unused]] std::size_t n) { return value; }, {}).wait();

            const float a = read_tensor<float>(one_launch)[0];
            const float b = read_tensor<float>(two_launch)[0];
            EXPECT_EQ(0, std::memcmp(&a, &b, sizeof(float)));
        }
    } // namespace Test
} // namespace SushiBLAS
