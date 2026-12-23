/**************************************************************************/
/* test_cluster_node_buffers.cpp                                          */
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
 * @file test_cluster_node_buffers.cpp
 * @brief Tests that ClusterNodeBuffers allocates through its source and shares the buffer.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <optional>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>
#include <SushiRuntime/api/runtime/runtime.hpp>
#include <SushiRuntime/core/sushi_ptr.hpp>
#include <SushiRuntime/distributed/distributed.hpp>
#include <SushiRuntime/in_process_transport/in_process_transport.hpp>

#include <SushiBLAS/engine/runtime_node_buffer_source.hpp>
#include <SushiBLAS/tensor/storage.hpp>

#include <SushiBLAS/cluster/cluster_binding.hpp>
#include <SushiBLAS/cluster/cluster_node_buffers.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using SushiRuntime::Distributed::Cluster;
            using SushiRuntime::Distributed::InProcessFabric;
            using SushiRuntime::Distributed::InProcessTransport;
            using SushiRuntime::Distributed::KernelRegistry;
        } // namespace

        /** @brief Tests that the workers know a node's buffer from its allocation on. */
        TEST(Medium_ClusterNodeBuffers, TheWorkersKnowABufferItAllocates)
        {
            if (sycl::device::get_devices().empty())
                GTEST_SKIP() << "SYCL reports no device.";
            InProcessFabric fabric;
            SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
            Cluster cluster =
                Cluster::attach(runtime, InProcessTransport::make_master(fabric)).value();
            ClusterBinding binding(cluster, SushiRuntime::make_sushi<KernelRegistry>());
            RuntimeNodeBufferSource source(runtime);
            ClusterNodeBuffers buffers(source, binding);

            const SushiRuntime::sushi_ptr<Storage> buffer = buffers.allocate(256);

            EXPECT_GE(buffer->size_bytes(), std::size_t{256});
            EXPECT_TRUE(cluster.buffer_handle(buffer->global_handle()).has_value());
        }
    } // namespace Test
} // namespace SushiBLAS
