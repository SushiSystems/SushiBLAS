/**************************************************************************/
/* test_spatial_window_part.cpp                                           */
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
 * @file test_spatial_window_part.cpp
 * @brief Tests that the part a recorded pool_max or window_dot states writes exactly its batch entries.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>
#include <SushiRuntime/machine/node_split.hpp>
#include <SushiRuntime/machine/split_part.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/host_node_buffer_source.hpp>
#include <SushiBLAS/engine/host_scratch_source.hpp>
#include <SushiBLAS/engine/scratch_pool.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/engine_fixture/description_keeping_sink.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/tensor/tensor_factory.hpp>

#include <SushiBLAS/spatial/spatial.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief Batch entries [1, 3) of 4.
            const SushiRuntime::SplitPart K_PART{0, 1, 3, 0, 1};

            /** @brief Returns the 2 x 2 window of stride 1 both tests record. */
            [[nodiscard]] Spatial::ConvGeometry two_by_two()
            {
                Spatial::ConvGeometry g;
                g.kernel_h = 2;
                g.kernel_w = 2;
                return g;
            }

            /** @brief Returns the input 0..15: four 2 x 2 x 1 entries, entry n holding 4n..4n+3. */
            [[nodiscard]] std::vector<float> counting_input()
            {
                std::vector<float> values(16);
                for (std::size_t i = 0; i < values.size(); ++i)
                    values[i] = static_cast<float>(i);
                return values;
            }

            /**
             * @brief Records one operation over a [4, 2, 2, 1] FLOAT32 input and a [4, 1, 1, 1]
             *        output on a sink that states splits, and returns its description.
             * @param record Records on the view, given the factory, the input and the output.
             */
            template<typename Record>
            [[nodiscard]] TaskDescription recorded(Record&& record)
            {
                DescriptionKeepingSink sink(true);
                HostScratchSource source;
                HostNodeBufferSource node_buffers;
                ScratchPool pool(source);
                TaskRecorder recorder(sink, &pool, nullptr, ExecutionMode::Auto, nullptr, &node_buffers);
                const TensorFactory factory{TensorFactory::Host{}};
                const std::int64_t in_dims[] = {4, 2, 2, 1};
                const std::int64_t out_dims[] = {4, 1, 1, 1};
                Tensor in = factory.create(in_dims, Core::DataType::Float32);
                Tensor out = factory.create(out_dims, Core::DataType::Float32);

                (void)record(SpatialOps(recorder), factory, in, out);

                return sink.descriptions.at(0);
            }

            /** @brief Runs description's part kernel over K_PART on queue with table. */
            void run_part(const TaskDescription& description, sycl::queue& queue, void** table, std::size_t count)
            {
                const SushiRuntime::NodeSplit& split = *description.split;
                description.part_kernel(K_PART,
                                         SushiRuntime::span<const std::uint64_t>(split.parameters.data(),
                                                                                 split.parameters.size()),
                                         queue, SushiRuntime::span<const sycl::event>(),
                                         SushiRuntime::BoundOperands::of_bytes(table, count))
                    .wait();
            }
        } // namespace

        /** @brief Runs recorded window operation parts on the host queue. */
        class Medium_SpatialWindowPart : public HostDeviceTest
        {

        };

        /**
         * @brief Tests that the part pool_max records over entries [1, 3) writes each entry's
         *        maximum and its flat index, by hand 4n + 3 for both, and leaves entries 0 and 3.
         */
        TEST_F(Medium_SpatialWindowPart, TheRecordedPoolMaxPartWritesExactlyItsEntries)
        {
            const TaskDescription description = recorded(
                [](SpatialOps ops, const TensorFactory& factory, Tensor& in, Tensor& out)
                {
                    const std::int64_t index_dims[] = {4, 1, 1, 1};
                    Tensor indices = factory.create(index_dims, Core::DataType::Int64);
                    return ops.pool_max(in, out, indices, two_by_two());
                });
            ASSERT_NE(description.split, nullptr);

            SharedArray<float> in(queue(), counting_input());
            SharedArray<float> out(queue(), std::vector<float>(4, -1.0f));
            SharedArray<std::int64_t> indices(queue(), std::vector<std::int64_t>(4, -9));
            void* table[3] = {in.get(), out.get(), indices.get()};
            run_part(description, queue(), table, 3);

            EXPECT_EQ(out.values(), (std::vector<float>{-1.0f, 7.0f, 11.0f, -1.0f}));
            EXPECT_EQ(indices.values(), (std::vector<std::int64_t>{-9, 7, 11, -9}));
        }

        /**
         * @brief Tests that the part window_dot records over entries [1, 3) with taps {1, 2, 3, 4}
         *        writes 40n + 20 there, by hand 60 and 100, and leaves entries 0 and 3.
         */
        TEST_F(Medium_SpatialWindowPart, TheRecordedWindowDotPartWritesExactlyItsEntries)
        {
            const TaskDescription description = recorded(
                [](SpatialOps ops, const TensorFactory& factory, Tensor& in, Tensor& out)
                {
                    const std::int64_t tap_dims[] = {2, 2, 1};
                    const Tensor weights = factory.create(tap_dims, Core::DataType::Float32);
                    return ops.window_dot(in, weights, out, two_by_two());
                });
            ASSERT_NE(description.split, nullptr);

            SharedArray<float> in(queue(), counting_input());
            SharedArray<float> weights(queue(), std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
            SharedArray<float> out(queue(), std::vector<float>(4, -1.0f));
            void* table[3] = {in.get(), weights.get(), out.get()};
            run_part(description, queue(), table, 3);

            EXPECT_EQ(out.values(), (std::vector<float>{-1.0f, 60.0f, 100.0f, -1.0f}));
        }
    } // namespace Test
} // namespace SushiBLAS
