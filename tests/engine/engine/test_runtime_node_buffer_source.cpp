/**************************************************************************/
/* test_runtime_node_buffer_source.cpp                                    */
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
 * @file test_runtime_node_buffer_source.cpp
 * @brief Tests that RuntimeNodeBufferSource allocates shared memory of its runtime.
 * @author Mustafa Garip
 */

#include <cstddef>

#include <sycl/sycl.hpp>
#include <gtest/gtest.h>

#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/engine/runtime_node_buffer_source.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Medium_RuntimeNodeBufferSource, ABufferIsSharedMemoryThatHoldsTheRequest)
        {
            RuntimeNodeBufferSource source(TestEnvironment::runtime());

            const auto buffer = source.allocate(256);

            const SushiRuntime::Residency expected =
                TestEnvironment::queue(0).get_device().has(sycl::aspect::usm_shared_allocations)
                    ? SushiRuntime::Residency::Shared
                    : SushiRuntime::Residency::Device;
            ASSERT_TRUE(buffer);
            EXPECT_EQ(buffer->residency(), expected);
            EXPECT_GE(buffer->size_bytes(), std::size_t{256});
        }
    } // namespace Test
} // namespace SushiBLAS
