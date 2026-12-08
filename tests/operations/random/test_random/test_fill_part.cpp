/**************************************************************************/
/* test_fill_part.cpp                                                     */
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
 * @file test_fill_part.cpp
 * @brief Tests the split a random fill states, its band and grain of one counter block, and that
 *        a fill run part by part over two cuts writes the whole run's bytes.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>
#include <SushiRuntime/machine/byte_runs.hpp>
#include <SushiRuntime/machine/node_split.hpp>
#include <SushiRuntime/machine/split_part.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/host_node_buffer_source.hpp>
#include <SushiBLAS/engine/host_scratch_source.hpp>
#include <SushiBLAS/engine/part_parameters.hpp>
#include <SushiBLAS/engine/rng_stream.hpp>
#include <SushiBLAS/engine/scratch_pool.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/engine_fixture/description_keeping_sink.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/tensor/tensor_factory.hpp>
#include <SushiBLAS/random_kernels/reference/fill.hpp>
#include <SushiBLAS/random_kernels/sycl/normal_transform.hpp>
#include <SushiBLAS/random_kernels/sycl/philox_counter.hpp>
#include <SushiBLAS/random_kernels/sycl/uniform_transform.hpp>

#include <SushiBLAS/random/dispatch.hpp>
#include <SushiBLAS/random/random.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief Ten elements: two whole blocks of four floats and half a block.
            constexpr std::int64_t K_REAL_COUNT = 10;

            /// @brief Five complex elements: ten floats, as many scalars as K_REAL_COUNT.
            constexpr std::int64_t K_COMPLEX_COUNT = 5;

            /**
             * @brief Records one fill over a host tensor of count elements of dtype and returns
             *        its description.
             * @param record Records on the view, given the tensor.
             */
            [[nodiscard]] TaskDescription recorded(Core::DataType dtype, std::int64_t count,
                                                   const std::function<void(RandomOps&, Tensor&)>& record)
            {
                DescriptionKeepingSink sink(true);
                HostScratchSource source;
                ScratchPool pool(source);
                HostNodeBufferSource node_buffers;
                TaskRecorder recorder(sink, &pool, nullptr, ExecutionMode::Auto, nullptr, &node_buffers);
                RNGStream stream;
                RandomOps random(recorder, stream);
                const TensorFactory factory{TensorFactory::Host{}};
                const std::int64_t dims[] = {count};
                Tensor t = factory.create(dims, dtype);

                record(random, t);

                return sink.descriptions.at(0);
            }

            /** @brief Returns the description of a FLOAT32 uniform fill of K_REAL_COUNT elements. */
            [[nodiscard]] TaskDescription real_uniform()
            {
                return recorded(Core::DataType::Float32, K_REAL_COUNT,
                                [](RandomOps& random, Tensor& t) { random.uniform(t, 0.0, 1.0); });
            }

            /** @brief Returns the part [begin, end) of a split of parts parts. */
            [[nodiscard]] SushiRuntime::SplitPart part_of(std::uint64_t begin, std::uint64_t end, std::size_t index,
                                                          std::size_t parts)
            {
                return SushiRuntime::SplitPart{0, begin, end, index, parts};
            }

            /**
             * @brief Runs description's part kernel over every part of cut on queue into scalars
             *        floats, starting from zero, and returns them.
             */
            [[nodiscard]] std::vector<float> run_cut(const TaskDescription& description, sycl::queue& queue,
                                                     const std::vector<SushiRuntime::SplitPart>& cut,
                                                     std::size_t scalars)
            {
                SharedArray<float> out(queue, std::vector<float>(scalars, 0.0f));
                void* table[1] = {out.get()};
                const SushiRuntime::NodeSplit& split = *description.split;
                for (const SushiRuntime::SplitPart& part : cut)
                    description.part_kernel(part,
                                             SushiRuntime::span<const std::uint64_t>(split.parameters.data(),
                                                                                     split.parameters.size()),
                                             queue, SushiRuntime::span<const sycl::event>(),
                                             SushiRuntime::BoundOperands::of_bytes(table, 1))
                        .wait();
                return out.values();
            }

            /** @brief Returns the counter of the whole run description records. */
            [[nodiscard]] Kernels::SYCL::Random::PhiloxCounter counter_of(const TaskDescription& description)
            {
                return Kernels::SYCL::Random::PhiloxCounter(
                    description.parameter<std::uint64_t>(Dispatch::K_RNG_SEED_PARAM),
                    description.parameter<std::uint64_t>(Dispatch::K_RNG_OFFSET_PARAM));
            }

            /** @brief Returns whether a and b hold the same bytes. */
            [[nodiscard]] bool same_bytes(const std::vector<float>& a, const std::vector<float>& b)
            {
                return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
            }

            /// @brief Three parts, each cut on a block of four floats.
            const std::vector<SushiRuntime::SplitPart> K_THREE_PARTS{part_of(0, 4, 0, 3), part_of(4, 8, 1, 3),
                                                                     part_of(8, 10, 2, 3)};

            /// @brief Two parts: two blocks, then the half block.
            const std::vector<SushiRuntime::SplitPart> K_TWO_PARTS{part_of(0, 8, 0, 2), part_of(8, 10, 1, 2)};
        } // namespace

        /** @brief Tests that a FLOAT32 uniform fill of ten elements cuts on blocks of four floats, the last part half a block. */
        TEST(Small_FillPart, ARealFillCutsOnBlocksOfFourFloats)
        {
            const TaskDescription description = real_uniform();
            ASSERT_NE(description.split, nullptr);
            const SushiRuntime::NodeSplit& split = *description.split;

            EXPECT_EQ(split.extent, std::uint64_t{10});
            EXPECT_EQ(split.grain, std::uint64_t{4});
            ASSERT_EQ(split.writes.size(), std::size_t{1});
            EXPECT_TRUE(split.reads.empty());
            // Elements 4 to 7 are bytes 16 to 32; elements 8 and 9 are bytes 32 to 40.
            const SushiRuntime::ByteRuns middle = split.writes.at(0).map.region_of(part_of(4, 8, 1, 3));
            EXPECT_EQ(middle.start, std::uint64_t{16});
            EXPECT_EQ(middle.bytes(), std::uint64_t{16});
            const SushiRuntime::ByteRuns last = split.writes.at(0).map.region_of(part_of(8, 10, 2, 3));
            EXPECT_EQ(last.start, std::uint64_t{32});
            EXPECT_EQ(last.bytes(), std::uint64_t{8});
        }

        /** @brief Tests that a FLOAT64 uniform fill cuts on blocks of two doubles. */
        TEST(Small_FillPart, ADoubleFillCutsOnBlocksOfTwoDoubles)
        {
            const TaskDescription description = recorded(Core::DataType::Float64, 5,
                                                          [](RandomOps& random, Tensor& t) { random.uniform(t, 0.0, 1.0); });
            ASSERT_NE(description.split, nullptr);

            EXPECT_EQ(description.split->extent, std::uint64_t{5});
            EXPECT_EQ(description.split->grain, std::uint64_t{2});
            EXPECT_EQ(description.split->writes.at(0).map.region_of(part_of(2, 4, 1, 3)).start, std::uint64_t{16});
        }

        /** @brief Tests that a COMPLEX32 fill of five elements is cut over its ten floats, on blocks of four. */
        TEST(Small_FillPart, AComplexFillCutsOverItsScalars)
        {
            const TaskDescription description = recorded(Core::DataType::Complex32, K_COMPLEX_COUNT,
                                                          [](RandomOps& random, Tensor& t) { random.uniform(t, 0.0, 1.0); });
            ASSERT_NE(description.split, nullptr);
            const SushiRuntime::NodeSplit& split = *description.split;

            EXPECT_EQ(split.extent, std::uint64_t{10});
            EXPECT_EQ(split.grain, std::uint64_t{4});
            // Floats 4 to 7 are complex elements 2 and 3, bytes 16 to 32.
            const SushiRuntime::ByteRuns middle = split.writes.at(0).map.region_of(part_of(4, 8, 1, 3));
            EXPECT_EQ(middle.start, std::uint64_t{16});
            EXPECT_EQ(middle.bytes(), std::uint64_t{16});
        }

        /** @brief Tests that a Poisson fill, whose part carries seven doubles, fits the parameters and states a split. */
        TEST(Small_FillPart, APoissonFillFitsTheParameters)
        {
            const TaskDescription description = recorded(Core::DataType::Float64, K_REAL_COUNT,
                                                          [](RandomOps& random, Tensor& t) { random.poisson(t, 20.0); });
            ASSERT_NE(description.split, nullptr);

            EXPECT_EQ(description.split->grain, std::uint64_t{1});
            EXPECT_LE(description.split->parameters.size(), K_PART_PARAMETER_WORDS);
        }

        /** @brief Tests that an empty fill states no split. */
        TEST(Small_FillPart, AnEmptyFillStatesNoSplit)
        {
            const TaskDescription description = recorded(Core::DataType::Float32, 0,
                                                          [](RandomOps& random, Tensor& t) { random.uniform(t, 0.0, 1.0); });

            EXPECT_EQ(description.split, nullptr);
        }

        /** @brief Runs fill parts on the host queue. */
        class Medium_FillPart : public HostDeviceTest
        {

        };

        /**
         * @brief Tests that a FLOAT32 normal fill run part by part over two cuts writes the bytes
         *        the same kernel writes as one part; its transform rounds on the device as the device does.
         */
        TEST_F(Medium_FillPart, ARealFillRunPartByPartWritesTheWholeRunsBytes)
        {
            const TaskDescription description = recorded(Core::DataType::Float32, K_REAL_COUNT,
                                                          [](RandomOps& random, Tensor& t) { random.normal(t, 1.0, 2.0); });
            ASSERT_NE(description.split, nullptr);
            const std::vector<float> whole = run_cut(description, queue(), {part_of(0, K_REAL_COUNT, 0, 1)},
                                                     K_REAL_COUNT);

            EXPECT_TRUE(same_bytes(run_cut(description, queue(), K_THREE_PARTS, whole.size()), whole));
            EXPECT_TRUE(same_bytes(run_cut(description, queue(), K_TWO_PARTS, whole.size()), whole));
        }

        /** @brief Tests that a COMPLEX32 uniform fill run part by part over two cuts writes the whole run's bytes. */
        TEST_F(Medium_FillPart, AComplexFillRunPartByPartWritesTheWholeRunsBytes)
        {
            const TaskDescription description = recorded(Core::DataType::Complex32, K_COMPLEX_COUNT,
                                                          [](RandomOps& random, Tensor& t) { random.uniform(t, -1.0, 3.0); });
            ASSERT_NE(description.split, nullptr);
            std::vector<float> whole(2 * K_COMPLEX_COUNT);
            Kernels::Reference::Random::fill(whole.size(), whole.data(), counter_of(description),
                                             Kernels::SYCL::Random::UniformTransform<float>{-1.0f, 3.0f});

            EXPECT_TRUE(same_bytes(run_cut(description, queue(), K_THREE_PARTS, whole.size()), whole));
            EXPECT_TRUE(same_bytes(run_cut(description, queue(), K_TWO_PARTS, whole.size()), whole));
        }
    } // namespace Test
} // namespace SushiBLAS
