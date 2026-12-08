/**************************************************************************/
/* test_level1_part.cpp                                                   */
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
 * @file test_level1_part.cpp
 * @brief Tests when a Level 1 map states a split, the bands and cost of a strided part, and that
 *        a test part and the recorded axpy, copy, scal, swap and rot parts write only their elements.
 * @author Mustafa Garip
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>
#include <SushiRuntime/machine/byte_runs.hpp>
#include <SushiRuntime/machine/node_split.hpp>
#include <SushiRuntime/machine/split_part.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/host_node_buffer_source.hpp>
#include <SushiBLAS/engine/host_scratch_source.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/operand_part.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/scratch_pool.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/engine/task_sink.hpp>
#include <SushiBLAS/engine_fixture/description_keeping_sink.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/launch/strided_map_split.hpp>
#include <SushiBLAS/tensor/tensor_factory.hpp>
#include <SushiBLAS/blas_kernels/reference/level1/level1.hpp>
#include <SushiBLAS/blas_kernels/sycl/level1/level1.hpp>

#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/blas/level1_part.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Is an axpy-shaped part: y += alpha * x through the SYCL Level 1 kernel. */
            template<typename T>
            struct ScaledAddPart
            {
                static constexpr std::size_t K_OPERANDS = 2;                               /**< x, then y. */
                using Args = Dispatch::StridedArgs<Dispatch::AlphaScalar<T>, K_OPERANDS>; /**< Increments and alpha. */

                /** @brief Returns the split of y = f(x, y). */
                [[nodiscard]] static SushiRuntime::NodeSplit split_of(std::uint64_t n,
                                                                      const std::array<Launch::ElementPlace, K_OPERANDS>& places)
                {
                    return Launch::strided_map_split_of(n, sizeof(T), places[1], places);
                }

                /** @brief Submits elements [begin, begin + count). */
                static sycl::event run(sycl::queue& queue, const OperandPart<Args, K_OPERANDS>& part, std::size_t begin,
                                       std::size_t count, const SushiRuntime::BoundOperands& table,
                                       const std::vector<sycl::event>& deps)
                {
                    return Kernels::SYCL::axpy<T>(queue, static_cast<int64_t>(count), part.args.scalars.alpha,
                                                  Dispatch::Detail::strided_element<const T>(part, 0, begin, table),
                                                  part.args.increments[0],
                                                  Dispatch::Detail::strided_element<T>(part, 1, begin, table),
                                                  part.args.increments[1], deps);
                }
            };

            /// @brief x in slot 0 stepping by 2, y in slot 1 stepping by 3.
            const std::array<Dispatch::StridedOperand, 2> K_STRIDED{
                Dispatch::StridedOperand{OperandBinding{0, 0}, 2}, Dispatch::StridedOperand{OperandBinding{1, 0}, 3}};

            /// @brief Elements [1, 3) of 4.
            const SushiRuntime::SplitPart K_PART{0, 1, 3, 0, 1};

            /** @brief Returns the description of a float ScaledAddPart over 4 elements, alpha 2. */
            [[nodiscard]] TaskDescription scaled_add_description()
            {
                TaskDescription description;
                description.name = "test.scaled_add";
                description.operation = SushiRuntime::OperationID(919u);
                Dispatch::state_strided_split<ScaledAddPart>(
                    description, OperandSet(), Core::DataType::Float32, 4, K_STRIDED,
                    [](auto tag)
                    {
                        using T = typename decltype(tag)::type;
                        return Dispatch::AlphaScalar<T>{T(2.0f)};
                    });
                return description;
            }

            /// @brief The element count of the vectors the operation view records over.
            constexpr std::int64_t K_RECORDED_COUNT = 4;


            /**
             * @brief Records one Level 1 operation over two float vectors of K_RECORDED_COUNT
             *        elements, x bound first, and returns its description.
             * @param record Records on the view, given x and y.
             */
            template<typename Record>
            [[nodiscard]] TaskDescription recorded(Record&& record)
            {
                DescriptionKeepingSink sink(true);
                HostScratchSource source;
                HostNodeBufferSource node_buffers;
                ScratchPool pool(source);
                TaskRecorder recorder(sink, &pool, nullptr, ExecutionMode::Auto, nullptr, &node_buffers);
                BLASOps blas(recorder);
                const TensorFactory factory{TensorFactory::Host{}};
                const std::int64_t dims[] = {K_RECORDED_COUNT};
                Tensor x = factory.create(dims, Core::DataType::Float32);
                Tensor y = factory.create(dims, Core::DataType::Float32);

                (void)record(blas, x, y);

                return sink.descriptions.at(0);
            }

            /**
             * @brief Holds x and y before a part runs, the whole run's x and y from the
             *        reference, and x and y after the part over K_PART ran.
             */
            struct PartRun
            {
                std::vector<float> x_before; /**< x before any run. */
                std::vector<float> y_before; /**< y before any run. */
                std::vector<float> x_whole;  /**< x after the whole reference run. */
                std::vector<float> y_whole;  /**< y after the whole reference run. */
                std::vector<float> x_part;   /**< x after the part over K_PART. */
                std::vector<float> y_part;   /**< y after the part over K_PART. */
            };

            /**
             * @brief Runs description's part kernel over K_PART on queue, x in slot 0 and y in slot 1.
             * @param reference Runs the whole operation on host x and y.
             */
            template<typename Reference>
            [[nodiscard]] PartRun run_part(const TaskDescription& description, sycl::queue& queue,
                                           Reference&& reference)
            {
                PartRun run;
                run.x_before = {1.0f, 2.0f, 3.0f, 4.0f};
                run.y_before = {10.0f, 20.0f, 30.0f, 40.0f};
                run.x_whole = run.x_before;
                run.y_whole = run.y_before;
                reference(run.x_whole.data(), run.y_whole.data());
                SharedArray<float> x(queue, run.x_before);
                SharedArray<float> y(queue, run.y_before);
                void* table[2] = {x.get(), y.get()};
                const SushiRuntime::NodeSplit& split = *description.split;

                description.part_kernel(K_PART,
                                         SushiRuntime::span<const std::uint64_t>(split.parameters.data(),
                                                                                 split.parameters.size()),
                                         queue, SushiRuntime::span<const sycl::event>(),
                                         SushiRuntime::BoundOperands::of_bytes(table, 2))
                    .wait();

                run.x_part = x.values();
                run.y_part = y.values();
                return run;
            }

            /** @brief Returns whether part holds whole's elements inside K_PART and before's outside it. */
            [[nodiscard]] bool only_the_part_changed(const std::vector<float>& before, const std::vector<float>& whole,
                                                     const std::vector<float>& part)
            {
                for (std::size_t i = 0; i < part.size(); ++i)
                {
                    const bool inside = i >= K_PART.begin && i < K_PART.end;
                    if (part[i] != (inside ? whole[i] : before[i]))
                        return false;
                }
                return true;
            }

            /** @brief Returns whether the part changed x and y only inside K_PART, as the whole run did. */
            [[nodiscard]] bool matches_inside_the_part_only(const PartRun& run)
            {
                return only_the_part_changed(run.x_before, run.x_whole, run.x_part) &&
                       only_the_part_changed(run.y_before, run.y_whole, run.y_part);
            }
        } // namespace

        /** @brief Tests that a negative or zero increment, no element or a device-only operand states no split. */
        TEST(Small_Level1Part, AnIncrementBelowOneStatesNoSplit)
        {
            const std::array<Dispatch::StridedOperand, 2> negative{
                Dispatch::StridedOperand{OperandBinding{0, 0}, 1}, Dispatch::StridedOperand{OperandBinding{1, 0}, -1}};
            const std::array<Dispatch::StridedOperand, 2> zero{
                Dispatch::StridedOperand{OperandBinding{0, 0}, 0}, Dispatch::StridedOperand{OperandBinding{1, 0}, 1}};

            EXPECT_FALSE(Dispatch::strided_states_split(false, 4, negative));
            EXPECT_FALSE(Dispatch::strided_states_split(false, 4, zero));
            EXPECT_FALSE(Dispatch::strided_states_split(false, 0, K_STRIDED));
            EXPECT_FALSE(Dispatch::strided_states_split(true, 4, K_STRIDED));
            EXPECT_TRUE(Dispatch::strided_states_split(false, 4, K_STRIDED));
        }

        /** @brief Tests that elements [1, 3) of x by 2 and y by 3 of floats name one element per increment. */
        TEST(Small_Level1Part, APartTouchesOneElementPerIncrement)
        {
            const TaskDescription description = scaled_add_description();
            ASSERT_NE(description.split, nullptr);
            const SushiRuntime::NodeSplit& split = *description.split;

            EXPECT_EQ(split.extent, std::uint64_t{4});
            EXPECT_EQ(split.writes.at(0).operand, std::uint32_t{1});
            // y: elements 1 and 2 start at bytes 12 and 24, 4 bytes each.
            EXPECT_EQ(split.writes.at(0).map.region_of(K_PART), (SushiRuntime::ByteRuns{12, 4, 12, 2}));
            // x: elements 1 and 2 start at bytes 8 and 16.
            EXPECT_EQ(split.reads.at(0).map.region_of(K_PART), (SushiRuntime::ByteRuns{8, 4, 8, 2}));
        }

        /** @brief Tests that an element costs one operation and the bytes of three floats. */
        TEST(Small_Level1Part, AnElementCostsOneOperationAndThreeElementsMoved)
        {
            const TaskDescription description = scaled_add_description();
            const SushiRuntime::NodeSplit& split = *description.split;

            EXPECT_EQ(split.cost.operations_of(K_PART), std::uint64_t{2});
            EXPECT_EQ(split.cost.bytes_of(K_PART), std::uint64_t{2 * 3 * 4});
        }

        /** @brief Runs Level 1 parts on the host queue. */
        class Medium_Level1Part : public HostDeviceTest
        {

        };

        /** @brief Tests that the part over elements [1, 3) writes those elements of y as the reference does, and no other byte. */
        TEST_F(Medium_Level1Part, APartWritesExactlyItsElementsAsTheReferenceDoes)
        {
            std::vector<float> x_values(8);
            std::vector<float> y_values(12);
            for (std::size_t i = 0; i < x_values.size(); ++i)
                x_values[i] = static_cast<float>(i + 1);
            for (std::size_t i = 0; i < y_values.size(); ++i)
                y_values[i] = static_cast<float>(100 + i);
            std::vector<float> expected = y_values;
            Kernels::Reference::axpy<float>(4, 2.0f, x_values.data(), 2, expected.data(), 3);
            SharedArray<float> x(queue(), x_values);
            SharedArray<float> y(queue(), y_values);
            void* table[2] = {x.get(), y.get()};
            const TaskDescription description = scaled_add_description();
            const SushiRuntime::NodeSplit& split = *description.split;

            description.part_kernel(K_PART,
                                     SushiRuntime::span<const std::uint64_t>(split.parameters.data(), split.parameters.size()),
                                     queue(), SushiRuntime::span<const sycl::event>(),
                                     SushiRuntime::BoundOperands::of_bytes(table, 2))
                .wait();

            const std::vector<float> got = y.values();
            for (std::size_t i = 0; i < got.size(); ++i)
            {
                const bool in_part = i == 3 || i == 6;
                EXPECT_EQ(got[i], in_part ? expected[i] : y_values[i]) << "y[" << i << "]";
            }
            EXPECT_EQ(x.values(), x_values);
        }

        /** @brief Tests that the part axpy records over elements [1, 3) changes those elements as the reference does. */
        TEST_F(Medium_Level1Part, TheRecordedAxpyPartChangesExactlyItsElements)
        {
            const TaskDescription description =
                recorded([](BLASOps& blas, Tensor& x, Tensor& y) { return blas.axpy(2.0, x, y); });
            ASSERT_NE(description.split, nullptr);

            EXPECT_TRUE(matches_inside_the_part_only(run_part(description, queue(), [](float* x, float* y)
                { Kernels::Reference::axpy<float>(K_RECORDED_COUNT, 2.0f, x, 1, y, 1); })));
        }

        /** @brief Tests that the part copy records over elements [1, 3) changes those elements as the reference does. */
        TEST_F(Medium_Level1Part, TheRecordedCopyPartChangesExactlyItsElements)
        {
            const TaskDescription description =
                recorded([](BLASOps& blas, Tensor& x, Tensor& y) { return blas.copy(x, y); });
            ASSERT_NE(description.split, nullptr);

            EXPECT_TRUE(matches_inside_the_part_only(run_part(description, queue(), [](float* x, float* y)
                { Kernels::Reference::copy<float>(K_RECORDED_COUNT, x, 1, y, 1); })));
        }

        /** @brief Tests that the part scal records over elements [1, 3) changes those elements as the reference does. */
        TEST_F(Medium_Level1Part, TheRecordedScalPartChangesExactlyItsElements)
        {
            const TaskDescription description =
                recorded([](BLASOps& blas, Tensor& x, Tensor&) { return blas.scal(3.0, x); });
            ASSERT_NE(description.split, nullptr);

            EXPECT_TRUE(matches_inside_the_part_only(run_part(description, queue(), [](float* x, float*)
                { Kernels::Reference::scal<float>(K_RECORDED_COUNT, 3.0f, x, 1); })));
        }

        /** @brief Tests that the part swap records over elements [1, 3) changes those elements as the reference does. */
        TEST_F(Medium_Level1Part, TheRecordedSwapPartChangesExactlyItsElements)
        {
            const TaskDescription description =
                recorded([](BLASOps& blas, Tensor& x, Tensor& y) { return blas.swap(x, y); });
            ASSERT_NE(description.split, nullptr);

            EXPECT_TRUE(matches_inside_the_part_only(run_part(description, queue(), [](float* x, float* y)
                { Kernels::Reference::swap<float>(K_RECORDED_COUNT, x, 1, y, 1); })));
        }

        /** @brief Tests that the part rot with host c and s records over elements [1, 3) changes those elements as the reference does. */
        TEST_F(Medium_Level1Part, TheRecordedRotPartChangesExactlyItsElements)
        {
            const TaskDescription description =
                recorded([](BLASOps& blas, Tensor& x, Tensor& y) { return blas.rot(x, y, 0.5, 0.25); });
            ASSERT_NE(description.split, nullptr);

            EXPECT_TRUE(matches_inside_the_part_only(run_part(description, queue(), [](float* x, float* y)
                { Kernels::Reference::rot<float>(K_RECORDED_COUNT, x, 1, y, 1, 0.5f, 0.25f); })));
        }
    } // namespace Test
} // namespace SushiBLAS
