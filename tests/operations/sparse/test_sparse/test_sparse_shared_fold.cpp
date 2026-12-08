/**************************************************************************/
/* test_sparse_shared_fold.cpp                                            */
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
 * @file test_sparse_shared_fold.cpp
 * @brief Tests that doti states the shared fold on a recorder that states splits, with y read whole, and that three cuts of one doti give the same bits.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <variant>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>
#include <SushiRuntime/machine/node_split.hpp>
#include <SushiRuntime/machine/split_join.hpp>
#include <SushiRuntime/machine/split_part.hpp>
#include <SushiRuntime/machine/whole_map.hpp>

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
#include <SushiBLAS/sparse_storage/sparse_vector.hpp>
#include <SushiBLAS/tensor/tensor_factory.hpp>

#include <SushiBLAS/sparse/sparse.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief The stored entries of the recorded vector: four leaves, the last short.
            constexpr std::int64_t K_FOLD_COUNT = 3 * static_cast<std::int64_t>(Reduce::K_FOLD_LEAF) + 7;

            /// @brief The length of the dense vector: every second position is stored.
            constexpr std::int64_t K_DENSE_SIZE = 2 * K_FOLD_COUNT;

            /** @brief Holds what a sink kept of the tasks recorded on it. */
            struct Kept
            {
                std::vector<TaskDescription> descriptions; /**< The description of each task. */
                std::vector<std::size_t> bound_counts;     /**< The operands each task bound. */
            };

            /** @brief Says whether the recorder is given a source of node buffers. */
            enum class NodeBuffers
            {
                Given,   /**< The recorder holds a host source. */
                Withheld /**< The recorder holds none. */
            };

            /**
             * @brief Records one doti of dtype with one-based INT32 positions through a sink under
             *        mode and returns what the sink kept.
             */
            [[nodiscard]] Kept recorded(bool splits, ExecutionMode mode, Core::DataType dtype, NodeBuffers buffers,
                                        bool conjugated = false)
            {
                DescriptionKeepingSink sink(splits);
                HostScratchSource source;
                HostNodeBufferSource node_buffers;
                ScratchPool pool(source);
                TaskRecorder recorder(sink, &pool, nullptr, mode, nullptr,
                                      buffers == NodeBuffers::Given ? &node_buffers : nullptr);
                SparseOps sparse(recorder);
                const TensorFactory factory{TensorFactory::Host{}};
                const std::int64_t stored[] = {K_FOLD_COUNT};
                const std::int64_t dense[] = {K_DENSE_SIZE};
                const std::int64_t one[] = {1};
                SparseVector x;
                x.size = K_DENSE_SIZE;
                x.index_base = Core::IndexBase::One;
                x.indices = factory.create(stored, Core::DataType::Int32);
                x.values = factory.create(stored, dtype);
                const Tensor y = factory.create(dense, dtype);
                Tensor result = factory.create(one, dtype);

                if (conjugated)
                    (void)sparse.dotci(x, y, result);
                else
                    (void)sparse.doti(x, y, result);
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
        } // namespace

        /** @brief Tests that doti and dotci recorded with a table carry the Fold split, both kernels and its slots. */
        TEST(Small_SparseSharedFold, DotiRecordedWithATableStatesTheSharedFold)
        {
            EXPECT_TRUE(states_the_shared_fold(
                recorded(true, ExecutionMode::Auto, Core::DataType::Float32, NodeBuffers::Given)));
            EXPECT_TRUE(states_the_shared_fold(
                recorded(true, ExecutionMode::Auto, Core::DataType::Complex64, NodeBuffers::Given, true)));
        }

        /** @brief Tests that the values and the positions are read as bands and y whole, its bytes a fixed cost of every part. */
        TEST(Small_SparseSharedFold, TheValuesAndPositionsAreBandsAndYIsReadWhole)
        {
            const Kept sink = recorded(true, ExecutionMode::Auto, Core::DataType::Float32, NodeBuffers::Given);
            ASSERT_TRUE(states_the_shared_fold(sink));
            const SushiRuntime::NodeSplit& split = *sink.descriptions[0].split;

            ASSERT_EQ(split.reads.size(), std::size_t{3});
            EXPECT_EQ(split.extent, std::uint64_t{4});
            EXPECT_FALSE(std::holds_alternative<SushiRuntime::WholeMap>(split.reads[0].map.form));
            EXPECT_FALSE(std::holds_alternative<SushiRuntime::WholeMap>(split.reads[1].map.form));
            ASSERT_TRUE(std::holds_alternative<SushiRuntime::WholeMap>(split.reads[2].map.form));
            EXPECT_EQ(split.cost.bytes.fixed, std::get<SushiRuntime::WholeMap>(split.reads[2].map.form).bytes);
            EXPECT_GE(split.cost.bytes.fixed, static_cast<std::uint64_t>(K_DENSE_SIZE) * sizeof(float));
        }

        /** @brief Tests that a sink without a table, a ForceReference task or a recorder without node buffers gets no split and no slots. */
        TEST(Small_SparseSharedFold, NoTableForceReferenceOrNoNodeBuffersStatesNoSplit)
        {
            const Kept without =
                recorded(false, ExecutionMode::Auto, Core::DataType::Float32, NodeBuffers::Given);
            const Kept reference =
                recorded(true, ExecutionMode::ForceReference, Core::DataType::Float32, NodeBuffers::Given);
            const Kept unbuffered =
                recorded(true, ExecutionMode::Auto, Core::DataType::Float32, NodeBuffers::Withheld);

            ASSERT_EQ(without.descriptions.size(), std::size_t{1});
            EXPECT_EQ(without.descriptions[0].split, nullptr);
            EXPECT_EQ(without.bound_counts[0], std::size_t{4});
            ASSERT_EQ(reference.descriptions.size(), std::size_t{1});
            EXPECT_EQ(reference.descriptions[0].split, nullptr);
            EXPECT_EQ(reference.bound_counts[0], std::size_t{4});
            ASSERT_EQ(unbuffered.descriptions.size(), std::size_t{1});
            EXPECT_EQ(unbuffered.descriptions[0].split, nullptr);
            EXPECT_EQ(unbuffered.bound_counts[0], std::size_t{4});
        }

        /** @brief Runs the shared fold of a recorded doti on the host queue. */
        class Medium_SparseSharedFold : public HostDeviceTest
        {
            protected:
                /**
                 * @brief Runs description's part kernel over each leaf range of cuts, then its fold,
                 *        and returns the result's bits.
                 * @param cuts The leaf index each part after the first starts at, ascending.
                 */
                [[nodiscard]] std::uint32_t doti_bits(const TaskDescription& description,
                                                      const std::vector<std::int32_t>& index_values,
                                                      const std::vector<float>& x_values,
                                                      const std::vector<float>& y_values,
                                                      const std::vector<std::uint64_t>& cuts)
                {
                    using W = Reduce::AccumulationOf<float>;
                    const std::uint64_t leaves = description.split->extent;
                    SharedArray<std::int32_t> indices(queue(), index_values);
                    SharedArray<float> x(queue(), x_values);
                    SharedArray<float> y(queue(), y_values);
                    SharedArray<float> result(queue(), std::vector<float>(1, 0.0f));
                    SharedArray<W> slots(queue(), std::vector<W>(leaves, W(0)));
                    void* table[5] = {indices.get(), x.get(), y.get(), result.get(), slots.get()};
                    const SushiRuntime::BoundOperands bound = SushiRuntime::BoundOperands::of_bytes(table, 5);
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

        /** @brief Tests that one leaf range, two parts and three parts of one doti give identical bits. */
        TEST_F(Medium_SparseSharedFold, ThreeCutsOfOneDotiGiveIdenticalBits)
        {
            const Kept sink = recorded(true, ExecutionMode::Auto, Core::DataType::Float32, NodeBuffers::Given);
            ASSERT_TRUE(states_the_shared_fold(sink));
            ASSERT_EQ(sink.descriptions[0].split->extent, std::uint64_t{4});
            std::vector<std::int32_t> index_values(static_cast<std::size_t>(K_FOLD_COUNT));
            std::vector<float> x_values(index_values.size());
            std::vector<float> y_values(static_cast<std::size_t>(K_DENSE_SIZE));
            for (std::size_t k = 0; k < x_values.size(); ++k)
            {
                // One-based positions, stored in descending order so that a leaf reads y far from its own band.
                index_values[k] = static_cast<std::int32_t>(K_DENSE_SIZE - 2 * static_cast<std::int64_t>(k));
                x_values[k] = static_cast<float>(k % 13) * 1.0e3f + 1.0f / static_cast<float>(k + 1);
            }
            for (std::size_t i = 0; i < y_values.size(); ++i)
                y_values[i] = (i % 2 == 0 ? 1.0f : -1.0f) * (0.5f + static_cast<float>(i % 7) * 1.0e-3f);

            const std::uint32_t whole = doti_bits(sink.descriptions[0], index_values, x_values, y_values, {});

            EXPECT_EQ(doti_bits(sink.descriptions[0], index_values, x_values, y_values, {1}), whole);
            EXPECT_EQ(doti_bits(sink.descriptions[0], index_values, x_values, y_values, {2, 3}), whole);
        }
    } // namespace Test
} // namespace SushiBLAS
