/**************************************************************************/
/* test_kernel_group_limit.cpp                                            */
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
 * @file test_kernel_group_limit.cpp
 * @brief Tests that most_group_items names a group size the device launches the kernel at.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/kernel_group_limit.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Makes the leader of the group record how many items it has. */
            struct SizeKernel
            {
                std::size_t* items; /**< Where the count is written. */

                /** @brief Writes the size of the group. */
                void operator()(sycl::nd_item<1> item) const
                {
                    if (item.get_group().leader())
                        *items = item.get_local_range(0);
                }
            };
        } // namespace

        /// @brief Tests that a group of the size returned runs, within the device's own limit.
        TEST(Medium_KernelGroupLimit, TheDeviceLaunchesAGroupOfTheSizeReturned)
        {
            sycl::queue& queue = TestEnvironment::queue();
            SharedArray<std::size_t> seen(queue, std::vector<std::size_t>(1, 0));

            const std::size_t most = Launch::most_group_items<SizeKernel>(queue);

            ASSERT_GT(most, std::size_t{0});
            EXPECT_LE(most, Device::profile_for(queue).max_work_group_size);
            queue.parallel_for(sycl::nd_range<1>{most, most}, SizeKernel{seen.get()})
                .wait_and_throw();
            EXPECT_EQ(seen.values().front(), most);
        }
    } // namespace Test
} // namespace SushiBLAS
