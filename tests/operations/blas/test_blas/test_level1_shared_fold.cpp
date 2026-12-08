/**************************************************************************/
/* test_level1_shared_fold.cpp                                            */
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
 * @file test_level1_shared_fold.cpp
 * @brief Tests that the Level 1 reductions state the shared fold on a recorder that states splits, and that three cuts of one dot give the same bits.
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
#include <SushiRuntime/machine/node_split.hpp>
#include <SushiRuntime/machine/split_join.hpp>
#include <SushiRuntime/machine/split_part.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/host_node_buffer_source.hpp>
#include <SushiBLAS/engine/host_scratch_source.hpp>
#include <SushiBLAS/engine/scratch_pool.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/engine_fixture/description_keeping_sink.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/reduction/leaf_fold.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>
#include <SushiBLAS/tensor/tensor_factory.hpp>

#include <SushiBLAS/blas/blas.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief The element count of the recorded vectors: four leaves, the last short.
            constexpr std::int64_t K_FOLD_COUNT = 3 * static_cast<std::int64_t>(Reduce::K_FOLD_LEAF) + 7;

            /** @brief Holds what a sink kept of the tasks recorded on it. */
            struct Kept
            {
                std::vector<TaskDescription> descriptions; /**< The description of each task. */
                std::vector<std::size_t> bound_counts;     /**< The operands each task bound. */
            };

            /// @brief Records one reduction on the view, given x, y and the result.
            using Record = std::function<void(BLASOps&, const Tensor&, const Tensor&, Tensor&)>;

            /**
             * @brief Records one reduction over two vectors of dtype through a sink under mode and
             *        returns what the sink kept.
             */
            [[nodiscard]] Kept recorded(bool splits, ExecutionMode mode, Core::DataType dtype,
                                                          Core::DataType result_dtype, const Record& record)
            {
                DescriptionKeepingSink sink(splits);
                HostScratchSource source;
                HostNodeBufferSource node_buffers;
                ScratchPool pool(source);
                TaskRecorder recorder(sink, &pool, nullptr, mode, nullptr, &node_buffers);
                BLASOps blas(recorder);
                const TensorFactory factory{TensorFactory::Host{}};
                const std::int64_t dims[] = {K_FOLD_COUNT};
                const std::int64_t one[] = {1};
                const Tensor x = factory.create(dims, dtype);
                const Tensor y = factory.create(dims, dtype);
                Tensor result = factory.create(one, result_dtype);

                record(blas, x, y, result);
                return Kept{sink.descriptions, sink.bound_counts};
            }

            /** @brief Returns whether the one task sink kept carries a Fold split, both kernels and the slot operand last. */
            [[nodiscard]] bool states_the_shared_fold(const Kept& sink)
            {
                if (sink.descriptions.size() != 1 || sink.descriptions[0].split == nullptr)
                    return false;
                const TaskDescription& description = sink.descriptions[0];
                const SushiRuntime::NodeSplit& split = *description.split;
                return split.join.kind == SushiRuntime::JoinKind::Fold && description.part_kernel != nullptr &&
                       description.fold_kernel != nullptr && split.writes.size() == 1 &&
                       split.writes[0].operand + 1 == sink.bound_counts[0];
            }

            /** @brief Records dot of float vectors. */
            void record_dot(BLASOps& blas, const Tensor& x, const Tensor& y, Tensor& result) { (void)blas.dot(x, y, result); }

            /** @brief Records dotc of complex vectors. */
            void record_dotc(BLASOps& blas, const Tensor& x, const Tensor& y, Tensor& result) { (void)blas.dotc(x, y, result); }

            /** @brief Records dotu of complex vectors. */
            void record_dotu(BLASOps& blas, const Tensor& x, const Tensor& y, Tensor& result) { (void)blas.dotu(x, y, result); }

            /** @brief Records asum of x. */
            void record_asum(BLASOps& blas, const Tensor& x, const Tensor&, Tensor& result) { (void)blas.asum(x, result); }

            /** @brief Records nrm2 of x. */
            void record_nrm2(BLASOps& blas, const Tensor& x, const Tensor&, Tensor& result) { (void)blas.nrm2(x, result); }

            /** @brief Records iamax of x. */
            void record_iamax(BLASOps& blas, const Tensor& x, const Tensor&, Tensor& result) { (void)blas.iamax(x, result); }
        } // namespace

        /** @brief Tests that each Level 1 reduction recorded with a table carries the Fold split, both kernels and its slots. */
        TEST(Small_Level1SharedFold, EachReductionRecordedWithATableStatesTheSharedFold)
        {
            using Core::DataType;
            EXPECT_TRUE(states_the_shared_fold(recorded(true, ExecutionMode::Auto, DataType::Float32, DataType::Float32, record_dot)));
            EXPECT_TRUE(states_the_shared_fold(recorded(true, ExecutionMode::Auto, DataType::Complex32, DataType::Complex32, record_dotc)));
            EXPECT_TRUE(states_the_shared_fold(recorded(true, ExecutionMode::Auto, DataType::Complex64, DataType::Complex64, record_dotu)));
            EXPECT_TRUE(states_the_shared_fold(recorded(true, ExecutionMode::Auto, DataType::Float64, DataType::Float64, record_asum)));
            EXPECT_TRUE(states_the_shared_fold(recorded(true, ExecutionMode::Auto, DataType::Float32, DataType::Float32, record_nrm2)));
            EXPECT_TRUE(states_the_shared_fold(recorded(true, ExecutionMode::Auto, DataType::Complex32, DataType::Float32, record_nrm2)));
            EXPECT_TRUE(states_the_shared_fold(recorded(true, ExecutionMode::Auto, DataType::Float32, DataType::Int64, record_iamax)));
        }

        /** @brief Tests that a complex nrm2 reads two terms per element: its leaves cover half the elements. */
        TEST(Small_Level1SharedFold, AComplexNrm2HasALeafPerHalfLeafOfElements)
        {
            const Kept sink =
                recorded(true, ExecutionMode::Auto, Core::DataType::Complex32, Core::DataType::Float32, record_nrm2);

            ASSERT_TRUE(states_the_shared_fold(sink));
            EXPECT_EQ(sink.descriptions[0].split->extent, Reduce::leaf_count(2 * static_cast<std::size_t>(K_FOLD_COUNT)));
        }

        /** @brief Tests that a sink without a table, or a ForceReference task, gets no split and no slots. */
        TEST(Small_Level1SharedFold, NoTableOrForceReferenceStatesNoSplit)
        {
            const Kept without =
                recorded(false, ExecutionMode::Auto, Core::DataType::Float32, Core::DataType::Float32, record_dot);
            const Kept reference =
                recorded(true, ExecutionMode::ForceReference, Core::DataType::Float32, Core::DataType::Float32, record_dot);

            ASSERT_EQ(without.descriptions.size(), std::size_t{1});
            EXPECT_EQ(without.descriptions[0].split, nullptr);
            EXPECT_EQ(without.bound_counts[0], std::size_t{3});
            ASSERT_EQ(reference.descriptions.size(), std::size_t{1});
            EXPECT_EQ(reference.descriptions[0].split, nullptr);
        }

        /** @brief Runs the shared fold of a recorded dot on the host queue. */
        class Medium_Level1SharedFold : public HostDeviceTest
        {
            protected:
                /**
                 * @brief Runs description's part kernel over each leaf range of cuts, then its fold,
                 *        and returns the result's bits.
                 * @param cuts The leaf index each part after the first starts at, ascending.
                 */
                [[nodiscard]] std::uint32_t dot_bits(const TaskDescription& description, const std::vector<float>& x_values,
                                                     const std::vector<float>& y_values, const std::vector<std::uint64_t>& cuts)
                {
                    using W = Reduce::AccumulationOf<float>;
                    const std::uint64_t leaves = description.split->extent;
                    SharedArray<float> x(queue(), x_values);
                    SharedArray<float> y(queue(), y_values);
                    SharedArray<float> result(queue(), std::vector<float>(1, 0.0f));
                    SharedArray<W> slots(queue(), std::vector<W>(leaves, W(0)));
                    void* table[4] = {x.get(), y.get(), result.get(), slots.get()};
                    const SushiRuntime::BoundOperands bound = SushiRuntime::BoundOperands::of_bytes(table, 4);
                    const SushiRuntime::span<const std::uint64_t> parameters(description.split->parameters.data(),
                                                                             description.split->parameters.size());

                    std::vector<std::uint64_t> starts{0};
                    starts.insert(starts.end(), cuts.begin(), cuts.end());
                    starts.push_back(leaves);
                    for (std::size_t part = 0; part + 1 < starts.size(); ++part)
                    {
                        const SushiRuntime::SplitPart range{0, starts[part], starts[part + 1], part, starts.size() - 1};
                        description.part_kernel(range, parameters, queue(), SushiRuntime::span<const sycl::event>(), bound)
                            .wait();
                    }
                    description.fold_kernel(SushiRuntime::SplitPart{0, 0, leaves, 0, 1}, parameters, queue(),
                                            SushiRuntime::span<const sycl::event>(), bound)
                        .wait();

                    const float value = result.values()[0];
                    std::uint32_t bits = 0;
                    std::memcpy(&bits, &value, sizeof(bits));
                    return bits;
                }
        };

        /** @brief Tests that one leaf range, two parts and three parts of one dot give identical bits. */
        TEST_F(Medium_Level1SharedFold, ThreeCutsOfOneDotGiveIdenticalBits)
        {
            const Kept sink =
                recorded(true, ExecutionMode::Auto, Core::DataType::Float32, Core::DataType::Float32, record_dot);
            ASSERT_TRUE(states_the_shared_fold(sink));
            ASSERT_EQ(sink.descriptions[0].split->extent, std::uint64_t{4});
            std::vector<float> x_values(static_cast<std::size_t>(K_FOLD_COUNT));
            std::vector<float> y_values(x_values.size());
            for (std::size_t i = 0; i < x_values.size(); ++i)
            {
                x_values[i] = static_cast<float>(i % 13) * 1.0e3f + 1.0f / static_cast<float>(i + 1);
                y_values[i] = (i % 2 == 0 ? 1.0f : -1.0f) * (0.5f + static_cast<float>(i % 7) * 1.0e-3f);
            }

            const std::uint32_t whole = dot_bits(sink.descriptions[0], x_values, y_values, {});

            EXPECT_EQ(dot_bits(sink.descriptions[0], x_values, y_values, {1}), whole);
            EXPECT_EQ(dot_bits(sink.descriptions[0], x_values, y_values, {2, 3}), whole);
        }
    } // namespace Test
} // namespace SushiBLAS
