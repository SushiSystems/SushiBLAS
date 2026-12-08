/**************************************************************************/
/* test_sparse_row_product_part.cpp                                       */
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
 * @file test_sparse_row_product_part.cpp
 * @brief Tests that the part a recorded spmv or spmm states writes exactly its rows of the result.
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
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/sparse_storage/sparse_matrix.hpp>
#include <SushiBLAS/tensor/tensor_factory.hpp>

#include <SushiBLAS/sparse/sparse.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief Rows [1, 3) of 4.
            const SushiRuntime::SplitPart K_PART{0, 1, 3, 0, 1};

            /// @brief The row offsets of A = [[1 0 2] [0 3 0] [4 5 0] [0 0 6]].
            const std::vector<std::int32_t> K_OFFSETS{0, 2, 3, 5, 6};

            /// @brief The column indices of A.
            const std::vector<std::int32_t> K_COLUMNS{0, 2, 1, 0, 1, 2};

            /// @brief The values of A.
            const std::vector<float> K_VALUES{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};

            /**
             * @brief Records one sparse product over a 4 x 3 FLOAT32 A with INT32 indices on a
             *        sink that states splits, and returns its description.
             * @param record Records on the view, given A, the dense operand and the result.
             */
            template<typename Record>
            [[nodiscard]] TaskDescription recorded(std::int64_t dense_cols, Record&& record)
            {
                DescriptionKeepingSink sink(true);
                HostScratchSource source;
                HostNodeBufferSource node_buffers;
                ScratchPool pool(source);
                TaskRecorder recorder(sink, &pool, nullptr, ExecutionMode::Auto, nullptr, &node_buffers);
                const TensorFactory factory{TensorFactory::Host{}};
                SparseMatrix a;
                a.rows = 4;
                a.cols = 3;
                const std::int64_t offset_dims[] = {5};
                const std::int64_t entry_dims[] = {6};
                a.row_offsets = factory.create(offset_dims, Core::DataType::Int32);
                a.column_indices = factory.create(entry_dims, Core::DataType::Int32);
                a.values = factory.create(entry_dims, Core::DataType::Float32);
                const std::int64_t vector_in[] = {3};
                const std::int64_t vector_out[] = {4};
                const std::int64_t matrix_in[] = {3, dense_cols};
                const std::int64_t matrix_out[] = {4, dense_cols};
                Tensor dense = dense_cols == 0 ? factory.create(vector_in, Core::DataType::Float32)
                                               : factory.create(matrix_in, Core::DataType::Float32);
                Tensor result = dense_cols == 0 ? factory.create(vector_out, Core::DataType::Float32)
                                                : factory.create(matrix_out, Core::DataType::Float32);

                (void)record(SparseOps(recorder), a, dense, result);

                return sink.descriptions.at(0);
            }

            /** @brief Runs description's part kernel over K_PART on queue and returns the result it left. */
            [[nodiscard]] std::vector<float> run_part(const TaskDescription& description, sycl::queue& queue,
                                                      const std::vector<float>& dense,
                                                      const std::vector<float>& before)
            {
                SharedArray<std::int32_t> offsets(queue, K_OFFSETS);
                SharedArray<std::int32_t> columns(queue, K_COLUMNS);
                SharedArray<float> values(queue, K_VALUES);
                SharedArray<float> operand(queue, dense);
                SharedArray<float> result(queue, before);
                void* table[5] = {offsets.get(), columns.get(), values.get(), operand.get(), result.get()};
                const SushiRuntime::NodeSplit& split = *description.split;

                description.part_kernel(K_PART,
                                         SushiRuntime::span<const std::uint64_t>(split.parameters.data(),
                                                                                 split.parameters.size()),
                                         queue, SushiRuntime::span<const sycl::event>(),
                                         SushiRuntime::BoundOperands::of_bytes(table, 5))
                    .wait();
                return result.values();
            }
        } // namespace

        /** @brief Runs recorded sparse product parts on the host queue. */
        class Medium_SparseRowProductPart : public HostDeviceTest
        {

        };

        /**
         * @brief Tests that the part spmv records over rows [1, 3) writes 2 * A * x + y there, by
         *        hand 2 * {6, 14} + {20, 30}, and leaves rows 0 and 3.
         */
        TEST_F(Medium_SparseRowProductPart, TheRecordedSpmvPartWritesExactlyItsRows)
        {
            const TaskDescription description = recorded(0, [](SparseOps ops, SparseMatrix& a, Tensor& x, Tensor& y)
                { return ops.spmv(a, x, y, Core::Transpose::NoTrans, 2.0, 1.0); });
            ASSERT_NE(description.split, nullptr);

            EXPECT_EQ(run_part(description, queue(), {1.0f, 2.0f, 3.0f}, {10.0f, 20.0f, 30.0f, 40.0f}),
                      (std::vector<float>{10.0f, 32.0f, 58.0f, 40.0f}));
        }

        /**
         * @brief Tests that the part spmm records over rows [1, 3) of a row-major C writes A * B
         *        there, by hand {6, 60} and {14, 140}, and leaves rows 0 and 3.
         */
        TEST_F(Medium_SparseRowProductPart, TheRecordedSpmmPartWritesExactlyItsRows)
        {
            const TaskDescription description = recorded(2, [](SparseOps ops, SparseMatrix& a, Tensor& b, Tensor& c)
                { return ops.spmm(a, b, c, Core::Transpose::NoTrans, 1.0, 0.0); });
            ASSERT_NE(description.split, nullptr);

            EXPECT_EQ(run_part(description, queue(), {1.0f, 10.0f, 2.0f, 20.0f, 3.0f, 30.0f},
                               std::vector<float>(8, -1.0f)),
                      (std::vector<float>{-1.0f, -1.0f, 6.0f, 60.0f, 14.0f, 140.0f, -1.0f, -1.0f}));
        }
    } // namespace Test
} // namespace SushiBLAS
