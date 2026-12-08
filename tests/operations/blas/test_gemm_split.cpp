/**************************************************************************/
/* test_gemm_split.cpp                                                    */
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
 * @file test_gemm_split.cpp
 * @brief Tests the axis, the sub-problem, the offset epilogue and the slice of a GEMM split.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>
#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>
#include <SushiRuntime/machine/node_split.hpp>
#include <SushiRuntime/machine/split_part.hpp>

#include <SushiBLAS/blas_seam_kernels/reference/level3/gemm.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/blas/gemm_split.hpp>
#include "gemm_split_cases.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        using Core::Layout;
        using Core::Transpose;
        using Dispatch::GemmGeometry;
        using Dispatch::GemmSplitAxis;

        using GemmSplitCases::PositionEpilogue;
        using GemmSplitCases::SplitCase;
        using GemmSplitCases::geometry_of;
        using GemmSplitCases::values;

        TEST(Small_GemmSplitRule, AGemmWithADeviceOnlyOperandStatesNoSplit)
        {
            EXPECT_FALSE(Dispatch::gemm_states_split(true));
        }

        TEST(Small_GemmSplitRule, AGemmOfHostOperandsStatesASplit)
        {
            EXPECT_TRUE(Dispatch::gemm_states_split(false));
        }

        TEST(Small_GemmSplitAxis, TheLongerSideOfCIsCut)
        {
            GemmGeometry tall;
            tall.m = 8;
            tall.n = 3;
            GemmGeometry wide;
            wide.m = 3;
            wide.n = 8;

            EXPECT_EQ(Dispatch::gemm_split_axis(tall), GemmSplitAxis::Rows);
            EXPECT_EQ(Dispatch::gemm_split_axis(wide), GemmSplitAxis::Columns);
        }

        TEST(Small_GemmSplitAxis, ASquareCIsCutAlongItsRows)
        {
            GemmGeometry square;
            square.m = 4;
            square.n = 4;

            EXPECT_EQ(Dispatch::gemm_split_axis(square), GemmSplitAxis::Rows);
        }

        TEST(Small_GemmSplitAxis, TheExtentIsTheLengthOfTheAxis)
        {
            GemmGeometry geometry;
            geometry.m = 8;
            geometry.n = 3;

            EXPECT_EQ(Dispatch::gemm_split_extent(geometry, GemmSplitAxis::Rows), int64_t{8});
            EXPECT_EQ(Dispatch::gemm_split_extent(geometry, GemmSplitAxis::Columns), int64_t{3});
        }

        TEST(Small_GemmSlice, ARowPartOfARowMajorProductStepsAByItsLeadingDimension)
        {
            const SplitCase test_case{Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans,
                                      6, 4, 3};

            const Dispatch::GemmSlice slice = Dispatch::slice_gemm(
                geometry_of(test_case), test_case.layout, test_case.trans_a, test_case.trans_b,
                GemmSplitAxis::Rows, 2, 5);

            EXPECT_EQ(slice.m, int64_t{3});
            EXPECT_EQ(slice.n, int64_t{4});
            EXPECT_EQ(slice.a_offset, int64_t{2 * 3});
            EXPECT_EQ(slice.b_offset, int64_t{0});
            EXPECT_EQ(slice.c_offset, int64_t{2 * 4});
        }

        TEST(Small_GemmSlice, AColumnPartOfARowMajorProductStepsBByOne)
        {
            const SplitCase test_case{Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans,
                                      3, 6, 4};

            const Dispatch::GemmSlice slice = Dispatch::slice_gemm(
                geometry_of(test_case), test_case.layout, test_case.trans_a, test_case.trans_b,
                GemmSplitAxis::Columns, 2, 5);

            EXPECT_EQ(slice.m, int64_t{3});
            EXPECT_EQ(slice.n, int64_t{3});
            EXPECT_EQ(slice.a_offset, int64_t{0});
            EXPECT_EQ(slice.b_offset, int64_t{2});
            EXPECT_EQ(slice.c_offset, int64_t{2});
        }

        TEST(Small_GemmSlice, ATransposedAStepsByOneRowMajor)
        {
            const SplitCase test_case{Layout::RowMajor, Transpose::Trans, Transpose::NoTrans,
                                      6, 4, 3};

            const Dispatch::GemmSlice slice = Dispatch::slice_gemm(
                geometry_of(test_case), test_case.layout, test_case.trans_a, test_case.trans_b,
                GemmSplitAxis::Rows, 2, 5);

            EXPECT_EQ(slice.a_offset, int64_t{2});
        }

        TEST(Small_GemmSlice, AColumnMajorProductStepsCByOneAlongItsRows)
        {
            const SplitCase test_case{Layout::ColumnMajor, Transpose::NoTrans, Transpose::NoTrans,
                                      6, 4, 3};

            const Dispatch::GemmSlice slice = Dispatch::slice_gemm(
                geometry_of(test_case), test_case.layout, test_case.trans_a, test_case.trans_b,
                GemmSplitAxis::Rows, 2, 5);

            EXPECT_EQ(slice.a_offset, int64_t{2});
            EXPECT_EQ(slice.c_offset, int64_t{2});
        }

        TEST(Small_OffsetEpilogue, TheFunctorSeesThePositionInTheWholeMatrix)
        {
            Dispatch::OffsetEpilogue<PositionEpilogue> epilogue(PositionEpilogue{}, 3, 5);

            EXPECT_EQ(epilogue(1.0f, 2, 4), 1.0f + static_cast<float>(100 * 5 + 9));
        }

        /// @brief Binds A, B and C to the first three slots of the table, at offset zero.
        const Dispatch::GemmBindings K_BINDINGS{OperandBinding{0, 0}, OperandBinding{1, 0},
                                                OperandBinding{2, 0}};

        /// @brief The operation the GEMMs of these tests record under.
        const SushiRuntime::OperationID K_OPERATION = SushiRuntime::OperationID(0x6E6D6D67u);

        /** @brief Returns the parameters a split carries, as a part is given them. */
        [[nodiscard]] SushiRuntime::span<const std::uint64_t> parameters_of(const SushiRuntime::NodeSplit& split)
        {
            return SushiRuntime::span<const std::uint64_t>(split.parameters.data(), split.parameters.size());
        }

        /**
         * @brief Tests that a batched GEMM is cut along its batch, one matrix a grain, and that a
         *        part reads and writes the window of its own matrices of A and C and all of a shared B.
         */
        TEST(Small_GemmSplitRule, ABatchedGemmIsCutAlongItsBatch)
        {
            GemmGeometry geometry = geometry_of(SplitCase{Layout::RowMajor, Transpose::NoTrans,
                                                          Transpose::NoTrans, 3, 7, 4});
            geometry.batch_size = 5;
            geometry.stride_a = 3 * 4 + 2;
            geometry.stride_b = 0;
            geometry.stride_c = 3 * 7;

            const StatedSplit stated = *Dispatch::make_gemm_split<float>(
                geometry, Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans, 1.0f, 0.0f,
                PositionEpilogue{}, K_BINDINGS, K_OPERATION);
            const SushiRuntime::NodeSplit& split = *stated.split;
            const SushiRuntime::SplitPart part{split.axis, 1, 3, 0, 1};

            EXPECT_EQ(split.axis, static_cast<std::uint32_t>(GemmSplitAxis::Batch));
            EXPECT_EQ(split.extent, std::uint64_t{5});
            EXPECT_EQ(split.grain, std::uint64_t{1});
            EXPECT_EQ(split.reads.at(0).map.region_of(part),
                      (SushiRuntime::ByteRuns{14 * sizeof(float), 12 * sizeof(float), 14 * sizeof(float), 2}));
            EXPECT_EQ(split.reads.at(1).map.region_of(part),
                      (SushiRuntime::ByteRuns{0, 28 * sizeof(float), 28 * sizeof(float), 1}));
            EXPECT_EQ(split.writes.at(0).map.region_of(part),
                      (SushiRuntime::ByteRuns{21 * sizeof(float), 21 * sizeof(float), 21 * sizeof(float), 2}));
            // One matrix: 2 * 3 * 7 * 4 operations; A and C move per matrix, the shared B once.
            EXPECT_EQ(split.cost.operations.linear, std::uint64_t{168});
            EXPECT_EQ(split.cost.bytes.linear, std::uint64_t{(12 + 21) * sizeof(float)});
            EXPECT_EQ(split.cost.bytes.fixed, std::uint64_t{28 * sizeof(float)});
        }

        /** @brief Tests that the slice of matrices [2, 4) of a batch steps each operand by its batch stride. */
        TEST(Small_GemmSlice, ABatchPartStepsEachOperandByItsBatchStride)
        {
            GemmGeometry geometry = geometry_of(SplitCase{Layout::RowMajor, Transpose::NoTrans,
                                                          Transpose::NoTrans, 3, 7, 4});
            geometry.batch_size = 5;
            geometry.stride_a = 12;
            geometry.stride_b = 0;
            geometry.stride_c = 21;

            const Dispatch::GemmSlice slice = Dispatch::slice_gemm(
                geometry, Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans, GemmSplitAxis::Batch, 2, 4);

            EXPECT_EQ(slice.batch, int64_t{2});
            EXPECT_EQ(slice.m, int64_t{3});
            EXPECT_EQ(slice.a_offset, int64_t{24});
            EXPECT_EQ(slice.b_offset, int64_t{0});
            EXPECT_EQ(slice.c_offset, int64_t{42});
        }

        /** @brief Returns what a bundle that reads one tensor of span elements, bound in slot 3, states. */
        [[nodiscard]] Dispatch::GemmEpilogueSplit read_only_epilogue(int64_t span)
        {
            Dispatch::EpilogueOperandSplit read;
            read.element_span = span;
            return Dispatch::GemmEpilogueSplit{{read}, {OperandBinding{3, 0}}};
        }

        /** @brief Tests that a read the epilogue declared is read whole by every part, and costs its bytes once. */
        TEST(Small_GemmEpilogueSplit, AReadIsReadWholeByEveryPart)
        {
            const GemmGeometry geometry = geometry_of(SplitCase{Layout::RowMajor, Transpose::NoTrans,
                                                                Transpose::NoTrans, 9, 4, 5});

            const StatedSplit stated = *Dispatch::make_gemm_split<float>(
                geometry, Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans, 1.0f, 0.0f,
                PositionEpilogue{}, K_BINDINGS, K_OPERATION, read_only_epilogue(4));
            const SushiRuntime::NodeSplit& split = *stated.split;

            ASSERT_EQ(split.reads.size(), std::size_t{3});
            EXPECT_EQ(split.reads.at(2).operand, std::uint32_t{3});
            EXPECT_EQ(split.reads.at(2).map.region_of(SushiRuntime::SplitPart{split.axis, 2, 5, 0, 1}),
                      (SushiRuntime::ByteRuns{0, 4 * sizeof(float), 4 * sizeof(float), 1}));
            // A row of C: k + n elements per row, B (5 x 4) and the bias (4) once.
            EXPECT_EQ(split.cost.bytes.fixed, std::uint64_t{(20 + 4) * sizeof(float)});
        }

        /** @brief Tests that a write at the element's own row and column is the band of the part's rows. */
        TEST(Small_GemmEpilogueSplit, APlacedWriteIsTheBandOfThePartsRows)
        {
            const GemmGeometry geometry = geometry_of(SplitCase{Layout::RowMajor, Transpose::NoTrans,
                                                                Transpose::NoTrans, 9, 4, 5});
            Dispatch::EpilogueOperandSplit write;
            write.written = true;
            write.placed = true;
            write.row_stride = 6;
            write.column_stride = 1;
            write.element_span = 9 * 6;

            const StatedSplit stated = *Dispatch::make_gemm_split<float>(
                geometry, Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans, 1.0f, 0.0f,
                PositionEpilogue{}, K_BINDINGS, K_OPERATION,
                Dispatch::GemmEpilogueSplit{{write}, {OperandBinding{3, 0}}});
            const SushiRuntime::NodeSplit& split = *stated.split;

            ASSERT_EQ(split.writes.size(), std::size_t{2});
            EXPECT_EQ(split.writes.at(1).operand, std::uint32_t{3});
            EXPECT_EQ(split.writes.at(1).map.region_of(SushiRuntime::SplitPart{split.axis, 2, 5, 0, 1}),
                      (SushiRuntime::ByteRuns{2 * 6 * sizeof(float), 4 * sizeof(float), 6 * sizeof(float), 3}));
        }

        /** @brief Tests that a GEMM whose epilogue writes a tensor at places it did not state states no split. */
        TEST(Small_GemmEpilogueSplit, AnUndeclaredWriteStatesNoSplit)
        {
            const GemmGeometry geometry = geometry_of(SplitCase{Layout::RowMajor, Transpose::NoTrans,
                                                                Transpose::NoTrans, 9, 4, 5});
            Dispatch::EpilogueOperandSplit write;
            write.written = true;
            write.element_span = 36;

            EXPECT_FALSE(Dispatch::make_gemm_split<float>(
                             geometry, Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans, 1.0f,
                             0.0f, PositionEpilogue{}, K_BINDINGS, K_OPERATION,
                             Dispatch::GemmEpilogueSplit{{write}, {OperandBinding{3, 0}}})
                             .has_value());
        }

        /** @brief Tests that a placed write with no unit stride states no split: no line map describes it. */
        TEST(Small_GemmEpilogueSplit, APlacedWriteWithNoUnitStrideStatesNoSplit)
        {
            const GemmGeometry geometry = geometry_of(SplitCase{Layout::RowMajor, Transpose::NoTrans,
                                                                Transpose::NoTrans, 9, 4, 5});
            Dispatch::EpilogueOperandSplit write;
            write.written = true;
            write.placed = true;
            write.row_stride = 8;
            write.column_stride = 2;
            write.element_span = 72;

            EXPECT_FALSE(Dispatch::make_gemm_split<float>(
                             geometry, Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans, 1.0f,
                             0.0f, PositionEpilogue{}, K_BINDINGS, K_OPERATION,
                             Dispatch::GemmEpilogueSplit{{write}, {OperandBinding{3, 0}}})
                             .has_value());
        }

        /** @brief Tests that a batched GEMM whose epilogue writes states no split: every matrix writes the same elements. */
        TEST(Small_GemmEpilogueSplit, ABatchedGemmWhoseEpilogueWritesStatesNoSplit)
        {
            GemmGeometry geometry = geometry_of(SplitCase{Layout::RowMajor, Transpose::NoTrans,
                                                          Transpose::NoTrans, 3, 4, 5});
            geometry.batch_size = 2;
            geometry.stride_a = 15;
            geometry.stride_b = 20;
            geometry.stride_c = 12;
            Dispatch::EpilogueOperandSplit write;
            write.written = true;
            write.placed = true;
            write.row_stride = 4;
            write.column_stride = 1;
            write.element_span = 12;

            EXPECT_FALSE(Dispatch::make_gemm_split<float>(
                             geometry, Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans, 1.0f,
                             0.0f, PositionEpilogue{}, K_BINDINGS, K_OPERATION,
                             Dispatch::GemmEpilogueSplit{{write}, {OperandBinding{3, 0}}})
                             .has_value());
        }

        /** @brief Runs a product whole on the host and in parts on the queue, and compares the two. */
        class Medium_GemmSplitSlice : public ::testing::TestWithParam<SplitCase>
        {
            protected:
                /** @brief Returns the queue of the test environment. */
                [[nodiscard]] static sycl::queue& queue()
                {
                    return TestEnvironment::queue();
                }

                /**
                 * @brief Returns the C that three consecutive parts of the declared split compute.
                 * @param test_case The product to compute.
                 * @param a The elements of A.
                 * @param b The elements of B.
                 */
                [[nodiscard]] static std::vector<float> in_parts(const SplitCase& test_case,
                                                                 const std::vector<float>& a,
                                                                 const std::vector<float>& b)
                {
                    sycl::queue& q = queue();
                    const std::size_t c_count = static_cast<std::size_t>(test_case.m * test_case.n);
                    float* device_a = sycl::malloc_shared<float>(a.size(), q);
                    float* device_b = sycl::malloc_shared<float>(b.size(), q);
                    float* device_c = sycl::malloc_shared<float>(c_count, q);
                    q.memcpy(device_a, a.data(), a.size() * sizeof(float)).wait();
                    q.memcpy(device_b, b.data(), b.size() * sizeof(float)).wait();
                    q.memset(device_c, 0, c_count * sizeof(float)).wait();

                    const StatedSplit stated = *Dispatch::make_gemm_split<float>(
                        geometry_of(test_case), test_case.layout, test_case.trans_a,
                        test_case.trans_b, 1.0f, 0.0f, PositionEpilogue{},
                        K_BINDINGS, K_OPERATION);
                    const SushiRuntime::NodeSplit& split = *stated.split;
                    void* pointers[Dispatch::K_GEMM_OPERAND_COUNT] = {device_a, device_b, device_c};
                    const SushiRuntime::BoundOperands table = SushiRuntime::BoundOperands::of_bytes(
                        pointers, Dispatch::K_GEMM_OPERAND_COUNT);

                    const std::uint64_t extent = split.extent;
                    const std::uint64_t first = extent / 3;
                    const std::uint64_t second = extent - extent / 3;
                    const std::uint64_t bounds[4] = {0, first, second, extent};
                    std::vector<sycl::event> parts;
                    for (std::size_t index = 0; index < 3; ++index)
                    {
                        parts.push_back(stated.kernel(
                            SushiRuntime::SplitPart{split.axis, bounds[index], bounds[index + 1], index, 3},
                            parameters_of(split), q, SushiRuntime::span<const sycl::event>(), table));
                    }
                    sycl::event::wait(parts);

                    std::vector<float> c(c_count);
                    q.memcpy(c.data(), device_c, c_count * sizeof(float)).wait();
                    sycl::free(device_a, q);
                    sycl::free(device_b, q);
                    sycl::free(device_c, q);
                    return c;
                }

                /** @brief Returns the C that the whole product computes on the host. */
                [[nodiscard]] static std::vector<float> whole(const SplitCase& test_case,
                                                              const std::vector<float>& a,
                                                              const std::vector<float>& b)
                {
                    std::vector<float> c(static_cast<std::size_t>(test_case.m * test_case.n), 0.0f);
                    const Dispatch::GemmGeometry geometry = geometry_of(test_case);
                    Kernels::Reference::gemm<float>(
                        test_case.layout, test_case.trans_a, test_case.trans_b, test_case.m,
                        test_case.n, test_case.k, 1.0f, a.data(), geometry.a.leading_dimension,
                        b.data(), geometry.b.leading_dimension, 0.0f, c.data(),
                        geometry.c.leading_dimension, PositionEpilogue{});
                    return c;
                }
        };

        TEST_P(Medium_GemmSplitSlice, ThePartsReadThePointersTheRuntimeBound)
        {
            const SplitCase test_case = GetParam();
            const std::vector<float> a = values(static_cast<std::size_t>(test_case.m * test_case.k), 1);
            const std::vector<float> b = values(static_cast<std::size_t>(test_case.k * test_case.n), 4);

            EXPECT_EQ(in_parts(test_case, a, b), whole(test_case, a, b));
        }

        /**
         * @brief Tests that a slice returns its part's event without waiting, and that the part
         *        runs only after the event it is given.
         */
        TEST(Medium_GemmSplitEvent, ASliceReturnsItsEventWithoutWaiting)
        {
            const SplitCase test_case{Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans, 4, 3, 2};
            const std::vector<float> a = values(static_cast<std::size_t>(test_case.m * test_case.k), 1);
            const std::vector<float> b = values(static_cast<std::size_t>(test_case.k * test_case.n), 4);
            const std::size_t c_count = static_cast<std::size_t>(test_case.m * test_case.n);
            const GemmGeometry geometry = geometry_of(test_case);
            std::vector<float> expected(c_count, 0.0f);
            Kernels::Reference::gemm<float>(test_case.layout, test_case.trans_a, test_case.trans_b, test_case.m,
                                            test_case.n, test_case.k, 1.0f, a.data(), geometry.a.leading_dimension,
                                            b.data(), geometry.b.leading_dimension, 0.0f, expected.data(),
                                            geometry.c.leading_dimension, PositionEpilogue{});
            sycl::queue& q = TestEnvironment::queue();
            float* device_a = sycl::malloc_shared<float>(a.size(), q);
            float* device_b = sycl::malloc_shared<float>(b.size(), q);
            float* device_c = sycl::malloc_shared<float>(c_count, q);
            q.memcpy(device_a, a.data(), a.size() * sizeof(float)).wait();
            q.memcpy(device_b, b.data(), b.size() * sizeof(float)).wait();
            q.memset(device_c, 0, c_count * sizeof(float)).wait();
            const StatedSplit stated = *Dispatch::make_gemm_split<float>(
                geometry, test_case.layout, test_case.trans_a, test_case.trans_b, 1.0f, 0.0f,
                PositionEpilogue{}, K_BINDINGS, K_OPERATION);
            const SushiRuntime::NodeSplit& split = *stated.split;
            void* pointers[Dispatch::K_GEMM_OPERAND_COUNT] = {device_a, device_b, device_c};
            const SushiRuntime::BoundOperands table =
                SushiRuntime::BoundOperands::of_bytes(pointers, Dispatch::K_GEMM_OPERAND_COUNT);

            // A host step that holds until the test opens it stands for a producer still running.
            std::atomic<bool> open{false};
            const sycl::event producer = q.submit([&open](sycl::handler& handler)
            {
                const auto hold = [&open]()
                {
                    while (!open.load(std::memory_order_acquire))
                        std::this_thread::yield();
                };
#if defined(__ACPP__) || defined(__HIPSYCL__)
                handler.AdaptiveCpp_enqueue_custom_operation([hold](auto&&) { hold(); });
#else
                handler.host_task(hold);
#endif
            });
            sycl::event part = stated.kernel(
                SushiRuntime::SplitPart{split.axis, 0, split.extent, 0, 1}, parameters_of(split), q,
                SushiRuntime::span<const sycl::event>(&producer, 1), table);

            EXPECT_NE(part.get_info<sycl::info::event::command_execution_status>(),
                      sycl::info::event_command_status::complete);
            open.store(true, std::memory_order_release);
            part.wait();

            std::vector<float> c(c_count);
            q.memcpy(c.data(), device_c, c_count * sizeof(float)).wait();
            sycl::free(device_a, q);
            sycl::free(device_b, q);
            sycl::free(device_c, q);
            EXPECT_EQ(c, expected);
        }

        /**
         * @brief Tests that the part over rows [2, 5) of a row-major 9 x 4 C writes the bytes the
         *        map of C names, rows 2 to 4, and no byte outside them.
         */
        TEST(Medium_GemmSplitBytes, ARowPartWritesExactlyTheBytesItsMapNames)
        {
            const SplitCase test_case{Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans, 9, 4, 5};
            const std::vector<float> a = values(static_cast<std::size_t>(test_case.m * test_case.k), 1);
            const std::vector<float> b = values(static_cast<std::size_t>(test_case.k * test_case.n), 4);
            constexpr float K_SENTINEL = 12345.0f;
            sycl::queue& q = TestEnvironment::queue();
            float* device_a = sycl::malloc_shared<float>(a.size(), q);
            float* device_b = sycl::malloc_shared<float>(b.size(), q);
            float* device_c = sycl::malloc_shared<float>(36, q);
            q.memcpy(device_a, a.data(), a.size() * sizeof(float)).wait();
            q.memcpy(device_b, b.data(), b.size() * sizeof(float)).wait();
            q.fill(device_c, K_SENTINEL, 36).wait();
            const StatedSplit stated = *Dispatch::make_gemm_split<float>(
                geometry_of(test_case), test_case.layout, test_case.trans_a, test_case.trans_b, 1.0f,
                0.0f, PositionEpilogue{}, K_BINDINGS, K_OPERATION);
            const SushiRuntime::NodeSplit& split = *stated.split;
            void* pointers[Dispatch::K_GEMM_OPERAND_COUNT] = {device_a, device_b, device_c};
            const SushiRuntime::BoundOperands table =
                SushiRuntime::BoundOperands::of_bytes(pointers, Dispatch::K_GEMM_OPERAND_COUNT);
            const SushiRuntime::SplitPart part{split.axis, 2, 5, 0, 1};

            stated.kernel(part, parameters_of(split), q, SushiRuntime::span<const sycl::event>(), table).wait();

            const std::vector<float> c(device_c, device_c + 36);
            sycl::free(device_a, q);
            sycl::free(device_b, q);
            sycl::free(device_c, q);
            const auto kept = [](float value) { return value == K_SENTINEL; };
            EXPECT_EQ(split.writes.at(0).map.region_of(part),
                      (SushiRuntime::ByteRuns{2 * 4 * sizeof(float), 4 * sizeof(float),
                                              4 * sizeof(float), 3}));
            EXPECT_TRUE(std::all_of(c.begin(), c.begin() + 8, kept));
            EXPECT_TRUE(std::none_of(c.begin() + 8, c.begin() + 20, kept));
            EXPECT_TRUE(std::all_of(c.begin() + 20, c.end(), kept));
        }

        /** @brief Adds one bias per column of C, handed as the epilogue's one read. */
        struct ColumnBiasEpilogue
        {
            /** @brief Returns value plus the bias of its column. */
            float operator()(float value, int64_t, int64_t column, const float* bias) const noexcept
            {
                return value + bias[column];
            }
        };

        /**
         * @brief Tests that the part over rows [2, 5) of a biased 9 x 4 GEMM writes exactly those
         *        rows, each equal to the whole run's, the bias bound by the table as a whole run binds it.
         */
        TEST(Medium_GemmEpilogueSplit, APartOfABiasedGemmEqualsTheWholeRunOnItsRows)
        {
            const SplitCase test_case{Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans, 9, 4, 5};
            const std::vector<float> a = values(static_cast<std::size_t>(test_case.m * test_case.k), 1);
            const std::vector<float> b = values(static_cast<std::size_t>(test_case.k * test_case.n), 4);
            const std::vector<float> bias = values(4, 2);
            const GemmGeometry geometry = geometry_of(test_case);
            std::vector<float> expected(36, 0.0f);
            Kernels::Reference::gemm<float>(test_case.layout, test_case.trans_a, test_case.trans_b, test_case.m,
                                            test_case.n, test_case.k, 1.0f, a.data(), geometry.a.leading_dimension,
                                            b.data(), geometry.b.leading_dimension, 0.0f, expected.data(),
                                            geometry.c.leading_dimension,
                                            [&bias](float value, int64_t, int64_t column) { return value + bias[column]; });
            constexpr float K_SENTINEL = 12345.0f;
            sycl::queue& q = TestEnvironment::queue();
            float* device_a = sycl::malloc_shared<float>(a.size(), q);
            float* device_b = sycl::malloc_shared<float>(b.size(), q);
            float* device_c = sycl::malloc_shared<float>(36, q);
            float* device_bias = sycl::malloc_shared<float>(bias.size(), q);
            q.memcpy(device_a, a.data(), a.size() * sizeof(float)).wait();
            q.memcpy(device_b, b.data(), b.size() * sizeof(float)).wait();
            q.memcpy(device_bias, bias.data(), bias.size() * sizeof(float)).wait();
            q.fill(device_c, K_SENTINEL, 36).wait();
            const OperandBinding bias_binding{3, 0};
            const Dispatch::BoundGemmEpilogue<ColumnBiasEpilogue, Dispatch::Detail::EpilogueRead> bound(
                ColumnBiasEpilogue{}, {bias_binding});
            const StatedSplit stated = *Dispatch::make_gemm_split<float>(
                geometry, test_case.layout, test_case.trans_a, test_case.trans_b, 1.0f, 0.0f, bound,
                K_BINDINGS, K_OPERATION, read_only_epilogue(4));
            const SushiRuntime::NodeSplit& split = *stated.split;
            void* pointers[4] = {device_a, device_b, device_c, device_bias};
            const SushiRuntime::BoundOperands table = SushiRuntime::BoundOperands::of_bytes(pointers, 4);

            stated.kernel(SushiRuntime::SplitPart{split.axis, 2, 5, 0, 1}, parameters_of(split), q,
                          SushiRuntime::span<const sycl::event>(), table).wait();

            const std::vector<float> c(device_c, device_c + 36);
            sycl::free(device_a, q);
            sycl::free(device_b, q);
            sycl::free(device_c, q);
            sycl::free(device_bias, q);
            const auto kept = [](float value) { return value == K_SENTINEL; };
            EXPECT_TRUE(std::all_of(c.begin(), c.begin() + 8, kept));
            EXPECT_EQ(std::vector<float>(c.begin() + 8, c.begin() + 20),
                      std::vector<float>(expected.begin() + 8, expected.begin() + 20));
            EXPECT_TRUE(std::all_of(c.begin() + 20, c.end(), kept));
        }

        /**
         * @brief Tests that two parts of a batch of three 3 x 4 products, cut after the first,
         *        give the whole run's C, B shared by every matrix.
         */
        TEST(Medium_GemmBatchSplit, TwoPartsOfABatchGiveTheWholeRunsC)
        {
            const SplitCase test_case{Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans, 3, 4, 5};
            GemmGeometry geometry = geometry_of(test_case);
            geometry.batch_size = 3;
            geometry.stride_a = 15;
            geometry.stride_b = 0;
            geometry.stride_c = 12;
            const std::vector<float> a = values(45, 1);
            const std::vector<float> b = values(20, 4);
            std::vector<float> expected(36, 0.0f);
            for (std::size_t matrix = 0; matrix < 3; ++matrix)
                Kernels::Reference::gemm<float>(test_case.layout, test_case.trans_a, test_case.trans_b, test_case.m,
                                                test_case.n, test_case.k, 1.0f, a.data() + 15 * matrix,
                                                geometry.a.leading_dimension, b.data(), geometry.b.leading_dimension,
                                                0.0f, expected.data() + 12 * matrix, geometry.c.leading_dimension,
                                                PositionEpilogue{});
            sycl::queue& q = TestEnvironment::queue();
            float* device_a = sycl::malloc_shared<float>(a.size(), q);
            float* device_b = sycl::malloc_shared<float>(b.size(), q);
            float* device_c = sycl::malloc_shared<float>(36, q);
            q.memcpy(device_a, a.data(), a.size() * sizeof(float)).wait();
            q.memcpy(device_b, b.data(), b.size() * sizeof(float)).wait();
            q.memset(device_c, 0, 36 * sizeof(float)).wait();
            const StatedSplit stated = *Dispatch::make_gemm_split<float>(
                geometry, test_case.layout, test_case.trans_a, test_case.trans_b, 1.0f, 0.0f,
                PositionEpilogue{}, K_BINDINGS, K_OPERATION);
            const SushiRuntime::NodeSplit& split = *stated.split;
            void* pointers[Dispatch::K_GEMM_OPERAND_COUNT] = {device_a, device_b, device_c};
            const SushiRuntime::BoundOperands table =
                SushiRuntime::BoundOperands::of_bytes(pointers, Dispatch::K_GEMM_OPERAND_COUNT);

            std::vector<sycl::event> parts;
            parts.push_back(stated.kernel(SushiRuntime::SplitPart{split.axis, 0, 1, 0, 2}, parameters_of(split), q,
                                          SushiRuntime::span<const sycl::event>(), table));
            parts.push_back(stated.kernel(SushiRuntime::SplitPart{split.axis, 1, 3, 1, 2}, parameters_of(split), q,
                                          SushiRuntime::span<const sycl::event>(), table));
            sycl::event::wait(parts);

            const std::vector<float> c(device_c, device_c + 36);
            sycl::free(device_a, q);
            sycl::free(device_b, q);
            sycl::free(device_c, q);
            EXPECT_EQ(c, expected);
        }

        INSTANTIATE_TEST_SUITE_P(
            , Medium_GemmSplitSlice,
            ::testing::Values(
                SplitCase{Core::Layout::RowMajor, Core::Transpose::NoTrans, Core::Transpose::NoTrans, 9, 4, 5},
                SplitCase{Core::Layout::RowMajor, Core::Transpose::NoTrans, Core::Transpose::NoTrans, 4, 9, 5},
                SplitCase{Core::Layout::RowMajor, Core::Transpose::Trans, Core::Transpose::NoTrans, 9, 4, 5},
                SplitCase{Core::Layout::RowMajor, Core::Transpose::NoTrans, Core::Transpose::Trans, 4, 9, 5},
                SplitCase{Core::Layout::ColumnMajor, Core::Transpose::NoTrans, Core::Transpose::NoTrans, 9, 4, 5},
                SplitCase{Core::Layout::ColumnMajor, Core::Transpose::NoTrans, Core::Transpose::NoTrans, 4, 9, 5},
                SplitCase{Core::Layout::ColumnMajor, Core::Transpose::Trans, Core::Transpose::Trans, 9, 4, 5},
                SplitCase{Core::Layout::ColumnMajor, Core::Transpose::Trans, Core::Transpose::Trans, 4, 9, 5}));
    } // namespace Test
} // namespace SushiBLAS
