/**************************************************************************/
/* test_dispatch.cpp                                                      */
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
 * @file test_dispatch.cpp
 * @brief Tests the dtypes a random task admits, its seed slots and the fill on both paths.
 * @author Mustafa Garip
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>

#include <SushiBLAS/random_kernels/reference/fill.hpp>
#include <SushiBLAS/random_kernels/sycl/fill.hpp>
#include <SushiBLAS/random_kernels/sycl/philox_counter.hpp>

#include <SushiBLAS/random/dispatch.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        using Dispatch::Domain;
        using Dispatch::Sampling;

        /// @brief An odd element count, so the last block of two is cut short.
        constexpr std::size_t K_COUNT = 1001;

        /** @brief Draws block b as the two positions it covers, so element i holds i. */
        struct PositionTransform
        {
            /** @brief Returns the two values of block b. */
            template<typename Counter>
            std::array<float, 2> operator()(const Counter&, uint64_t b) const
            {
                return {static_cast<float>(2 * b), static_cast<float>(2 * b + 1)};
            }
        };

        /** @brief Fills K_COUNT floats of out with their positions, as the dispatcher's mode routes. */
        sycl::event fill_positions(const KernelPairDispatcher& pair, float* out)
        {
            const std::vector<sycl::event> none;
            const Kernels::SYCL::Random::PhiloxCounter counter(0, 0);

            return Dispatch::RandomFill(pair, none)(
                [out, counter]
                {
                    Kernels::Reference::Random::fill(K_COUNT, out, counter, PositionTransform{});
                },
                [out, counter](sycl::queue& q, const std::vector<sycl::event>& deps) -> sycl::event
                {
                    return Kernels::SYCL::Random::submit_fill(q, deps, K_COUNT, out, counter,
                                                              PositionTransform{});
                });
        }

        /** @brief Runs the fill on the host CPU queue. */
        class Medium_RandomFill : public HostDeviceTest
        {

        };

        /** @brief Returns a tensor of the dtype with no shape and no storage. */
        Tensor tensor_of(Core::DataType dtype)
        {
            Tensor t;
            t.dtype = dtype;
            return t;
        }

        TEST(Small_RandomAdmits, DrawingRefusesHalf)
        {
            EXPECT_FALSE(Dispatch::random_admits(Domain::Real, Sampling::DrawsValues,
                                                 Core::DataType::Half));
        }

        TEST(Small_RandomAdmits, MovingValuesAdmitsHalf)
        {
            EXPECT_TRUE(Dispatch::random_admits(Domain::Real, Sampling::MovesValues,
                                                Core::DataType::Half));
        }

        TEST(Small_RandomAdmits, ARealAndComplexDomainRefusesIntegers)
        {
            EXPECT_FALSE(Dispatch::random_admits(Domain::RealAndComplex, Sampling::DrawsValues,
                                                 Core::DataType::Int32));
        }

        TEST(Small_RandomDtype, ADtypeOutsideTheDomainIsRefusedWithInvalidArgument)
        {
            EXPECT_THROW(Dispatch::require_random_dtype(tensor_of(Core::DataType::Int64),
                                                        Domain::Real, Sampling::DrawsValues,
                                                        "draw"),
                         std::invalid_argument);
        }

        TEST(Small_RandomSeedSlots, TheSeedAndTheOffsetTakeTheLastTwoSlots)
        {
            TaskDescription description;

            Dispatch::set_rng_params(description, 42, 7);

            EXPECT_EQ(description.parameter<uint64_t>(Dispatch::K_RNG_SEED_PARAM), uint64_t{42});
            EXPECT_EQ(description.parameter<uint64_t>(Dispatch::K_RNG_OFFSET_PARAM), uint64_t{7});
        }

        TEST_F(Medium_RandomFill, BothPathsPlaceEveryBlockAtItsPositions)
        {
            SharedArray<float> by_reference(queue(), K_COUNT);
            SharedArray<float> by_sycl(queue(), K_COUNT);
            const KernelPairDispatcher reference(ExecutionMode::ForceReference, queue());
            const KernelPairDispatcher sycl_path(ExecutionMode::ForceSYCL, queue());

            fill_positions(reference, by_reference.get()).wait();
            fill_positions(sycl_path, by_sycl.get()).wait();

            EXPECT_EQ(by_sycl.values(), by_reference.values());
            EXPECT_EQ(by_reference.get()[K_COUNT - 1], static_cast<float>(K_COUNT - 1));
        }
    } // namespace Test
} // namespace SushiBLAS
