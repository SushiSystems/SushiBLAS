/**************************************************************************/
/* test_graph.cpp                                                         */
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
 * @file test_graph.cpp
 * @brief Tests that elementwise operations on a graph give the reference bits, replayed or not.
 * @author Mustafa Garip
 */

#include <array>
#include <vector>

#include <gtest/gtest.h>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/report/run_report.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/elementwise/dispatch.hpp>
#include <SushiBLAS/elementwise/elementwise.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

#include "support/layered_graph_run.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Adds the second element to the first and negates the second. */
            struct AddThenNegate
            {
                    /** @brief Applies the update to one pair of elements in place. */
                    template <typename T>
                    void operator()(T& a, T& b) const
                    {
                        a = a + b;
                        b = -b;
                    }
            };

            /** @brief Records neg of x, square of y, then abs of the negated x. */
            std::vector<Tensor> record_unary_maps(Engine& engine, TaskRecorder& recorder)
            {
                ElementwiseOps ops(recorder);
                Tensor x = quarter_tensor(engine, {1027}, 1);
                Tensor y = quarter_tensor(engine, {1027}, 2);
                ops.neg(x);
                ops.square(y);
                ops.abs(x);
                return {x, y};
            }

            /** @brief Records a sum and a difference of one pair, then the product of the two. */
            std::vector<Tensor> record_binary_maps(Engine& engine, TaskRecorder& recorder)
            {
                ElementwiseOps ops(recorder);
                const Tensor a = quarter_tensor(engine, {1027}, 1);
                const Tensor b = quarter_tensor(engine, {1027}, 2);
                Tensor sum = engine.create_tensor({1027}, Core::DataType::Float32);
                Tensor difference = engine.create_tensor({1027}, Core::DataType::Float32);
                Tensor product = engine.create_tensor({1027}, Core::DataType::Float32);
                ops.add(a, b, sum);
                ops.sub(a, b, difference);
                ops.mul(sum, difference, product);
                return {sum, difference, product};
            }

            /** @brief Records fused updates of two separate pairs, then one across them. */
            std::vector<Tensor> record_fused_updates(Engine& engine, TaskRecorder& recorder)
            {
                using namespace SushiRuntime::Literals;

                Tensor a = quarter_tensor(engine, {1027}, 1);
                Tensor b = quarter_tensor(engine, {1027}, 2);
                Tensor c = quarter_tensor(engine, {1027}, 3);
                Tensor d = quarter_tensor(engine, {1027}, 4);
                const auto update = [&recorder](Tensor& first, Tensor& second)
                {
                    Dispatch::execute_zip_inplace(recorder, std::array<Tensor*, 2>{&first, &second},
                                                  "test.graph_zip", "test.graph_zip"_op,
                                                  AddThenNegate{});
                };
                update(a, b);
                update(c, d);
                update(a, c);
                return {a, b, c, d};
            }

            /** @brief Records two widenings to FLOAT64, then the first one narrowed back. */
            std::vector<Tensor> record_conversions(Engine& engine, TaskRecorder& recorder)
            {
                ElementwiseOps ops(recorder);
                const Tensor a = quarter_tensor(engine, {1027}, 1);
                const Tensor b = quarter_tensor(engine, {1027}, 2);
                Tensor wide_a = engine.create_tensor({1027}, Core::DataType::Float64);
                Tensor wide_b = engine.create_tensor({1027}, Core::DataType::Float64);
                Tensor back = engine.create_tensor({1027}, Core::DataType::Float32);
                ops.convert(a, wide_a);
                ops.convert(b, wide_b);
                ops.convert(wide_a, back);
                return {wide_a, wide_b, back};
            }

            /** @brief Records two weighted sums of the inputs, then the difference of the two. */
            std::vector<Tensor> record_ordered_sums(Engine& engine, TaskRecorder& recorder)
            {
                ElementwiseOps ops(recorder);
                const Tensor a = quarter_tensor(engine, {1027}, 1);
                const Tensor b = quarter_tensor(engine, {1027}, 2);
                const Tensor c = quarter_tensor(engine, {1027}, 3);
                Tensor first = engine.create_tensor({1027}, Core::DataType::Float32);
                Tensor second = engine.create_tensor({1027}, Core::DataType::Float32);
                Tensor total = engine.create_tensor({1027}, Core::DataType::Float32);
                ops.ordered_sum(std::vector<Tensor>{a, b}, std::vector<double>{2.0, 0.5}, first);
                ops.ordered_sum(std::vector<Tensor>{b, c}, std::vector<double>{1.0, 1.0}, second);
                ops.ordered_sum(std::vector<Tensor>{first, second}, std::vector<double>{1.0, -1.0},
                                total);
                return {first, second, total};
            }

            /// @brief The rows of the table.
            constexpr GraphRow K_ROWS[] = {GraphRow{"UnaryMaps", &record_unary_maps},
                                           GraphRow{"BinaryMaps", &record_binary_maps},
                                           GraphRow{"FusedUpdates", &record_fused_updates},
                                           GraphRow{"Conversions", &record_conversions},
                                           GraphRow{"OrderedSums", &record_ordered_sums}};
        } // namespace

        /** @brief Runs one row on the graph without replay. */
        using Medium_ElementwiseGraph = LayeredGraphTest;

        /** @brief Runs one row on the graph with replay allowed. */
        using Medium_ElementwiseGraphReplay = ReplayedGraphTest;

        TEST_P(Medium_ElementwiseGraph, RunsOnTheChainWithTheReferenceBits)
        {
            expect_reference_bytes_on(SushiRuntime::ExecutionLayer::Chain);
        }

        TEST_P(Medium_ElementwiseGraphReplay, ReplaysWithTheReferenceBits)
        {
            expect_reference_bytes_on(SushiRuntime::ExecutionLayer::Replay);
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_ElementwiseGraph, ::testing::ValuesIn(K_ROWS),
                                 graph_row_name);

        INSTANTIATE_TEST_SUITE_P(, Medium_ElementwiseGraphReplay, ::testing::ValuesIn(K_ROWS),
                                 graph_row_name);
    } // namespace Test
} // namespace SushiBLAS
