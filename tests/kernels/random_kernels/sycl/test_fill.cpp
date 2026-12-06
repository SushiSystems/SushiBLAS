/**************************************************************************/
/* test_fill.cpp                                                          */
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
 * @file test_fill.cpp
 * @brief Tests that submit_fill places every block of a position transform at its index and fills the bits the host fill fills.
 * @author Mustafa Garip
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>

#include <SushiBLAS/random_kernels/reference/fill.hpp>
#include <SushiBLAS/random_kernels/sycl/fill.hpp>
#include <SushiBLAS/random_kernels/sycl/philox_counter.hpp>
#include <SushiBLAS/random_kernels/sycl/uniform_transform.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace Random = Kernels::SYCL::Random;

            /// @brief The value the output holds before a fill, which a fill must leave past the count.
            constexpr int K_UNTOUCHED = -1;

            /// @brief Elements of the real distribution: 250 blocks of four floats and one element over.
            constexpr std::size_t K_UNIFORM_COUNT = 1001;

            /** @brief Names a counter the position transform never reads. */
            struct ToyCounter
            {

            };

            /** @brief Yields the indices four times the block to four times the block plus three. */
            struct PositionTransform
            {
                /** @brief Returns the element indices block b holds. */
                std::array<int, 4> operator()(const ToyCounter&, uint64_t b) const
                {
                    const int first = static_cast<int>(4 * b);
                    return {first, first + 1, first + 2, first + 3};
                }
            };
        } // namespace

        /// @brief Runs submit_fill on the host CPU queue.
        class Medium_SubmitFill : public HostDeviceTest
        {
            protected:
                /** @brief Returns the output of a device fill of count elements into capacity ints that held K_UNTOUCHED. */
                [[nodiscard]] std::vector<int> fill_position(std::size_t count, std::size_t capacity)
                {
                    SharedArray<int> out(queue(), std::vector<int>(capacity, K_UNTOUCHED));

                    Kernels::SYCL::Random::submit_fill<int>(queue(), {}, count, out.get(),
                                                            ToyCounter{}, PositionTransform{})
                        .wait();

                    return out.values();
                }
        };

        TEST_F(Medium_SubmitFill, EveryBlockLandsAtItsIndexWhenTheCountIsAMultipleOfTheBlockSize)
        {
            EXPECT_EQ(fill_position(8, 8), (std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7}));
        }

        TEST_F(Medium_SubmitFill, TheLastBlockIsCutAtTheCountAndNothingPastItIsWritten)
        {
            // Three blocks of four cover 10 elements; indices 10 and 11 of the output stay untouched.
            EXPECT_EQ(fill_position(10, 12),
                      (std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, K_UNTOUCHED, K_UNTOUCHED}));
        }

        TEST_F(Medium_SubmitFill, ADeviceFillOfUniformValuesHasTheBitsOfTheHostFill)
        {
            const Random::PhiloxCounter counter(7, 3);
            const Random::UniformTransform<float> transform{-2.0F, 6.0F};
            std::vector<float> host(K_UNIFORM_COUNT, 0.0F);
            Kernels::Reference::Random::fill(K_UNIFORM_COUNT, host.data(), counter, transform);
            SharedArray<float> device(queue(), std::vector<float>(K_UNIFORM_COUNT, 0.0F));

            Random::submit_fill<float>(queue(), {}, K_UNIFORM_COUNT, device.get(), counter,
                                       transform)
                .wait();

            EXPECT_EQ(device.values(), host);
        }
    } // namespace Test
} // namespace SushiBLAS
