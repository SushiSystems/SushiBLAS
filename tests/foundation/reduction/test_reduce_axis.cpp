/**************************************************************************/
/* test_reduce_axis.cpp                                                   */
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
 * @file test_reduce_axis.cpp
 * @brief Tests the axis span, the axis plan and both launch shapes of reduce_axis.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>

#include <SushiBLAS/reduction/reduce_1d.hpp>
#include <SushiBLAS/reduction/reduce_axis.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief The row count of the matrix the axis reductions fold.
        constexpr std::size_t K_ROWS = 4;

        /// @brief The column count of the matrix the axis reductions fold.
        constexpr std::size_t K_COLUMNS = 300;

        TEST(Small_ReduceAxis, TotalSegmentsMultipliesBothSegmentCounts)
        {
            Reduce::AxisSpan span;
            span.segments = 3;
            span.segments2 = 5;

            EXPECT_EQ(span.total_segments(), std::size_t{15});
            span.segments2 = 0;
            EXPECT_EQ(span.total_segments(), std::size_t{0});
        }

        TEST(Small_ReduceAxis, ManySegmentsOrAShortAxisFoldOneSegmentPerItem)
        {
            Device::Profile cpu;
            cpu.is_cpu = true;
            cpu.compute_units = 4;
            cpu.max_work_group_size = 64;

            EXPECT_FALSE(Reduce::plan_axis(cpu, 4, 1000).cooperative());
            EXPECT_FALSE(Reduce::plan_axis(cpu, 2, 10).cooperative());
            EXPECT_FALSE(Reduce::plan_axis(cpu, 0, 1000).cooperative());
            EXPECT_TRUE(Reduce::plan_axis(cpu, 2, 1000).cooperative());
            EXPECT_EQ(Reduce::plan_axis(cpu, 2, 1000).local, Reduce::group_width(cpu));
        }

        /** @brief Tests that plan_axis selects Group, SubGroup and Item shapes on a wave32 GPU. */
        TEST(Small_ReduceAxis, Wave32GpuSelectsGroupSubGroupAndItemByLayout)
        {
            Device::Profile gpu;
            gpu.is_cpu = false;
            gpu.compute_units = 80;
            gpu.max_work_group_size = 1024;
            gpu.sub_group_size = 32;

            // Few segments with long extent -> GroupPerSegment (256 threads).
            const Reduce::AxisPlan few = Reduce::plan_axis(gpu, 32, 1024);
            EXPECT_EQ(few.effective_shape(), Reduce::AxisShape::GroupPerSegment);
            EXPECT_EQ(few.local, std::size_t{256});

            // Many contiguous segments of a sub-group's width -> SubGroupPerSegment (32 lanes).
            const Reduce::AxisPlan mid = Reduce::plan_axis(gpu, 2048, 128);
            EXPECT_EQ(mid.effective_shape(), Reduce::AxisShape::SubGroupPerSegment);
            EXPECT_EQ(mid.sub_group, std::size_t{32});

            // Segments that fill every resident group still read a line a load -> SubGroup.
            const Reduce::AxisPlan huge = Reduce::plan_axis(gpu, 200000, 128);
            EXPECT_EQ(huge.effective_shape(), Reduce::AxisShape::SubGroupPerSegment);

            // Short extent below sub-group width -> ItemPerSegment.
            const Reduce::AxisPlan short_ext = Reduce::plan_axis(gpu, 2048, 16);
            EXPECT_EQ(short_ext.effective_shape(), Reduce::AxisShape::ItemPerSegment);

            // Strided reduction axis with contiguous segments keeps ItemPerSegment coalescing.
            const Reduce::AxisPlan strided = Reduce::plan_axis(gpu, 576, 131072, false);
            EXPECT_EQ(strided.effective_shape(), Reduce::AxisShape::ItemPerSegment);
        }

        namespace
        {
            /** @brief Returns a GPU profile: 80 units, 32-lane sub-groups, 256-item groups. */
            [[nodiscard]] Device::Profile split_gpu()
            {
                Device::Profile gpu;
                gpu.is_cpu = false;
                gpu.compute_units = 80;
                gpu.max_work_group_size = 1024;
                gpu.sub_group_size = 32;
                return gpu;
            }
        } // namespace

        TEST(Small_ReduceAxis, ASplitCutsAStridedExtentSoTheSegmentBlocksFillTheDevice)
        {
            // One block of 256 segments against 80 x 4 groups: 320 splits of 205 rows.
            const Reduce::AxisSplit split = Reduce::plan_axis_split(split_gpu(), 256, 65536);

            EXPECT_EQ(split.segment_lanes, std::size_t{256});
            EXPECT_EQ(split.splits, std::size_t{320});
            EXPECT_EQ(split.rows, std::size_t{205});
        }

        TEST(Small_ReduceAxis, AFewSegmentsShareAGroupWithRowLanes)
        {
            // 8 segments leave 32 row lanes of a 256-item group: 65536 / (32 x 32) splits.
            const Reduce::AxisSplit split = Reduce::plan_axis_split(split_gpu(), 8, 65536);

            EXPECT_EQ(split.segment_lanes, std::size_t{8});
            EXPECT_EQ(split.row_lanes, std::size_t{32});
            EXPECT_EQ(split.splits, std::size_t{64});
        }

        TEST(Small_ReduceAxis, OneSegmentIsFoldedByEveryLaneOfAGroup)
        {
            // 2^24 rows fill 80 x 4 groups of 256 row lanes: 320 splits.
            const Reduce::AxisSplit split = Reduce::plan_axis_split(split_gpu(), 1, 16777216);

            EXPECT_EQ(split.segment_lanes, std::size_t{1});
            EXPECT_EQ(split.row_lanes, std::size_t{256});
            EXPECT_EQ(split.splits, std::size_t{320});
        }

        TEST(Small_ReduceAxis, SegmentBlocksThatFillTheDeviceAreNotSplit)
        {
            EXPECT_EQ(Reduce::plan_axis_split(split_gpu(), 256 * 320, 1024).splits, std::size_t{0});
        }

        TEST(Small_ReduceAxis, ACPUIsNotSplit)
        {
            EXPECT_EQ(Reduce::plan_axis_split(Device::host_profile(), 256, 65536).splits,
                      std::size_t{0});
        }

        /** @brief Tests that plan_axis adapts SubGroupPerSegment to wave64 on AMD GPUs. */
        TEST(Small_ReduceAxis, Wave64GpuUses64WideSubGroups)
        {
            Device::Profile amd;
            amd.is_cpu = false;
            amd.compute_units = 60;
            amd.max_work_group_size = 1024;
            amd.sub_group_size = 64;

            const Reduce::AxisPlan mid = Reduce::plan_axis(amd, 512, 128);
            EXPECT_EQ(mid.effective_shape(), Reduce::AxisShape::SubGroupPerSegment);
            EXPECT_EQ(mid.sub_group, std::size_t{64});

            const Reduce::AxisPlan below_wave64 = Reduce::plan_axis(amd, 512, 48);
            EXPECT_EQ(below_wave64.effective_shape(), Reduce::AxisShape::ItemPerSegment);
        }

        /** @brief Tests that staged_fold_for reads supports_device_scope_fold and ContiguousBlockReader checks alignment. */
        TEST(Small_ReduceAxis, CachedFoldCapabilityAndContiguousBlockEligibility)
        {
            Device::Profile gpu;
            gpu.is_cpu = false;
            gpu.supports_device_scope_fold = true;
            EXPECT_EQ(Reduce::staged_fold_for(gpu), Reduce::StagedFold::OneLaunch);

            gpu.supports_device_scope_fold = false;
            EXPECT_EQ(Reduce::staged_fold_for(gpu), Reduce::StagedFold::TwoLaunch);

            alignas(16) float data[16]{};
            EXPECT_TRUE(Reduce::ContiguousBlockReader<float>::eligible(gpu, data, 16));
            EXPECT_FALSE(Reduce::ContiguousBlockReader<float>::eligible(gpu, data + 1, 12));
            EXPECT_FALSE(Reduce::ContiguousBlockReader<float>::eligible(gpu, data, 3));
            EXPECT_FALSE(Reduce::ContiguousBlockReader<float>::eligible(Device::host_profile(),
                                                                        data, 16));
        }

        /** @brief Runs reduce_axis on the host CPU queue. */
        class Medium_ReduceAxisOnDevice : public HostDeviceTest
        {
            protected:
                /** @brief Returns the row sums of the test matrix under the given plan. */
                std::vector<float> row_sums(const Reduce::AxisPlan& geometry)
                {
                    std::vector<float> values(K_ROWS * K_COLUMNS);
                    for (std::size_t i = 0; i < values.size(); ++i)
                        values[i] = static_cast<float>(i % 11);
                    const SharedArray<float> in(queue(), values);
                    SharedArray<float> out(queue(), K_ROWS);

                    Reduce::AxisSpan span;
                    span.segments = K_ROWS;
                    span.extent = K_COLUMNS;
                    span.segment_stride = K_COLUMNS;
                    span.element_stride = 1;
                    span.out_stride = 1;
                    Reduce::reduce_axis<Reduce::CompensatedSum>(
                        queue(), in.get(), out.get(), span, geometry,
                        [](float x) { return x; }, [](float value, std::size_t) { return value; },
                        {}).wait();
                    return out.values();
                }

                /** @brief Returns the exact row sums of the test matrix. */
                static std::vector<float> expected_row_sums()
                {
                    std::vector<float> sums(K_ROWS, 0.0f);
                    for (std::size_t r = 0; r < K_ROWS; ++r)
                        for (std::size_t c = 0; c < K_COLUMNS; ++c)
                            sums[r] += static_cast<float>((r * K_COLUMNS + c) % 11);
                    return sums;
                }
        };

        TEST_F(Medium_ReduceAxisOnDevice, OneItemPerSegmentGivesTheExactRowSums)
        {
            EXPECT_EQ(row_sums(Reduce::AxisPlan{1}), expected_row_sums());
        }

        TEST_F(Medium_ReduceAxisOnDevice, ACooperativeGroupGivesTheExactRowSums)
        {
            EXPECT_EQ(row_sums(Reduce::AxisPlan{16}), expected_row_sums());
        }

        TEST_F(Medium_ReduceAxisOnDevice, AStridedAxisFoldsTheColumns)
        {
            const SharedArray<double> in(queue(), std::vector<double>{1, 2, 3, 4, 5, 6});
            SharedArray<double> out(queue(), 3);
            Reduce::AxisSpan span;
            span.segments = 3;
            span.extent = 2;
            span.segment_stride = 1;
            span.element_stride = 3;

            Reduce::reduce_axis<Reduce::CompensatedSum>(
                queue(), in.get(), out.get(), span, Reduce::AxisPlan{1},
                [](double x) { return x; },
                [](double value, std::size_t extent)
                {
                    return value / static_cast<double>(extent);
                },
                {}).wait();

            EXPECT_EQ(out.values(), (std::vector<double>{2.5, 3.5, 4.5}));
        }

        /** @brief Runs reduce_segments_split over the columns of a 10 x 5 matrix on the host. */
        class Medium_ReduceAxisSplitOnDevice : public HostDeviceTest
        {
            protected:
                /// @brief Rows of the matrix: the extent of each column's fold.
                static constexpr std::size_t K_SPLIT_ROWS = 10;

                /// @brief Columns of the matrix: the segments.
                static constexpr std::size_t K_SPLIT_COLUMNS = 5;

                /** @brief Returns splits of 4, 4 and 2 rows over two blocks of 4 x 2 lanes. */
                static Reduce::AxisSplit three_splits()
                {
                    return Reduce::AxisSplit{3, 4, 4, 2, 2};
                }

                /** @brief Returns element (r, c) of the matrix. */
                static float element(std::size_t r, std::size_t c)
                {
                    return static_cast<float>((r * 7 + c * 3) % 13);
                }

                /** @brief Returns the column sums of the matrix folded through three splits. */
                std::vector<float> column_sums(Reduce::StagedFold fold)
                {
                    std::vector<float> values(K_SPLIT_ROWS * K_SPLIT_COLUMNS);
                    for (std::size_t r = 0; r < K_SPLIT_ROWS; ++r)
                        for (std::size_t c = 0; c < K_SPLIT_COLUMNS; ++c)
                            values[r * K_SPLIT_COLUMNS + c] = element(r, c);
                    const SharedArray<float> in(queue(), values);
                    SharedArray<float> out(queue(), K_SPLIT_COLUMNS);
                    const Reduce::AxisSplit split = three_splits();
                    SharedArray<float> partials(
                        queue(), split.partials(K_SPLIT_COLUMNS) + Reduce::K_COUNTER_SLOTS);

                    const float* base = in.get();
                    float* sums = out.get();
                    const auto open = [=](std::size_t c)
                    {
                        return [=](std::size_t r) { return base[r * K_SPLIT_COLUMNS + c]; };
                    };
                    const auto store = [=](std::size_t c, float value) { sums[c] = value; };
                    const Device::SubmittedEvents done =
                        Reduce::reduce_segments_split<Reduce::CompensatedSum, float>(
                            queue(), K_SPLIT_COLUMNS, K_SPLIT_ROWS, split, open, store,
                            partials.get(), Reduce::FoldCounter{}, fold, {});
                    done.wait();
                    return out.values();
                }

                /** @brief Returns the exact column sums of the matrix. */
                static std::vector<float> expected_column_sums()
                {
                    std::vector<float> sums(K_SPLIT_COLUMNS, 0.0f);
                    for (std::size_t r = 0; r < K_SPLIT_ROWS; ++r)
                        for (std::size_t c = 0; c < K_SPLIT_COLUMNS; ++c)
                            sums[c] += element(r, c);
                    return sums;
                }
        };

        TEST_F(Medium_ReduceAxisSplitOnDevice, ASecondKernelFoldsTheSplitsOfEachColumn)
        {
            EXPECT_EQ(column_sums(Reduce::StagedFold::TwoLaunch), expected_column_sums());
        }

        TEST_F(Medium_ReduceAxisSplitOnDevice, TheDevicesStagedFoldFoldsTheSplitsOfEachColumn)
        {
            EXPECT_EQ(column_sums(Reduce::staged_fold_of(queue().get_device())),
                      expected_column_sums());
        }

        TEST_F(Medium_ReduceAxisSplitOnDevice, ASplitArgMaxKeepsTheLowestIndexOfATieAcrossSplits)
        {
            // The maximum 9 sits at rows 2 and 6, in the first and the second split.
            const SharedArray<float> in(
                queue(), std::vector<float>{1, 2, 9, 3, 4, 5, 9, 0, 1, 2});
            SharedArray<std::int64_t> out(queue(), 1);
            const Reduce::AxisSplit split{3, 4, 1, 1, 1};
            SharedArray<Reduce::IndexedValue<float>> partials(
                queue(), split.partials(1) + Reduce::K_COUNTER_SLOTS);

            const float* base = in.get();
            std::int64_t* winner = out.get();
            const auto open = [=](std::size_t)
            {
                return [=](std::size_t r)
                {
                    return Reduce::IndexedValue<float>{base[r], static_cast<std::int64_t>(r)};
                };
            };
            const auto store = [=](std::size_t, Reduce::IndexedValue<float> v)
            {
                *winner = v.index;
            };
            Reduce::reduce_segments_split<Reduce::RunningArgMax, Reduce::IndexedValue<float>>(
                queue(), 1, 10, split, open, store, partials.get(), Reduce::FoldCounter{},
                Reduce::StagedFold::TwoLaunch, {}).wait();

            EXPECT_EQ(out.values(), (std::vector<std::int64_t>{2}));
        }
    } // namespace Test
} // namespace SushiBLAS
