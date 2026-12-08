/**************************************************************************/
/* test_host_node_buffer_source.cpp                                       */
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
 * @file test_host_node_buffer_source.cpp
 * @brief Tests that HostNodeBufferSource allocates host buffers that hold the request.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <stdexcept>

#include <gtest/gtest.h>

#include <SushiBLAS/engine/host_node_buffer_source.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_HostNodeBufferSource, ABufferHoldsTheRequest)
        {
            HostNodeBufferSource source;

            const auto buffer = source.allocate(256);

            ASSERT_TRUE(buffer);
            EXPECT_GE(buffer->size_bytes(), std::size_t{256});
        }

        TEST(Small_HostNodeBufferSource, ABufferLivesInHostMemory)
        {
            HostNodeBufferSource source;

            const auto buffer = source.allocate(64);

            EXPECT_EQ(buffer->residency(), SushiRuntime::Residency::Host);
        }

        TEST(Small_HostNodeBufferSource, ARequestOfZeroBytesIsRefused)
        {
            HostNodeBufferSource source;

            EXPECT_THROW((void)source.allocate(0), std::runtime_error);
        }
    } // namespace Test
} // namespace SushiBLAS
