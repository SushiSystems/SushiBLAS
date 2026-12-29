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
 * @brief Tests that recorded products and vector folds give the reference bits on a chain and on
 *        a replay.
 * @author Mustafa Garip
 */

#include <vector>

#include <gtest/gtest.h>
#include <SushiRuntime/report/run_report.hpp>

#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/core/common.hpp>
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
            /** @brief Records two products, the second of the first one's result. */
            std::vector<Tensor> record_gemm(Engine& engine, TaskRecorder& recorder)
            {
                BLASOps ops(recorder);
                Tensor a = quarter_tensor(engine, {48, 64}, 1);
                Tensor b = quarter_tensor(engine, {64, 40}, 2);
                Tensor first = engine.create_tensor({48, 40}, Core::DataType::Float32);
                Tensor ones = engine.create_tensor({40, 8}, Core::DataType::Float32);
                Tensor second = engine.create_tensor({48, 8}, Core::DataType::Float32);
                const std::vector<float> values(40 * 8, 1.0f);
                copy_host_to_tensor(ones, values.data(), values.size() * sizeof(float));
                ops.gemm(a, b, first);
                ops.gemm(first, ones, second);
                return {first, second};
            }

            /** @brief Records a product whose first operand is read transposed. */
            std::vector<Tensor> record_transposed_gemm(Engine& engine, TaskRecorder& recorder)
            {
                Tensor a = quarter_tensor(engine, {64, 48}, 3);
                Tensor b = quarter_tensor(engine, {64, 40}, 4);
                Tensor c = engine.create_tensor({48, 40}, Core::DataType::Float32);
                BLASOps(recorder).gemm(a, b, c, Core::Transpose::Trans);
                return {c};
            }

            /** @brief Records a matrix and vector product. */
            std::vector<Tensor> record_gemv(Engine& engine, TaskRecorder& recorder)
            {
                Tensor a = quarter_tensor(engine, {48, 64}, 1);
                Tensor x = quarter_tensor(engine, {64}, 2);
                Tensor y = engine.create_tensor({48}, Core::DataType::Float32);
                BLASOps(recorder).gemv(a, x, y);
                return {y};
            }

            /** @brief Records a symmetric rank update over an initialised output. */
            std::vector<Tensor> record_syrk(Engine& engine, TaskRecorder& recorder)
            {
                Tensor a = quarter_tensor(engine, {48, 32}, 1);
                Tensor c = quarter_tensor(engine, {48, 48}, 2);
                BLASOps(recorder).syrk(a, c, Core::Uplo::Lower);
                return {c};
            }

            /** @brief Records the product of two vectors, a fold that stages its partials. */
            std::vector<Tensor> record_dot(Engine& engine, TaskRecorder& recorder)
            {
                Tensor x = quarter_tensor(engine, {20011}, 1);
                Tensor y = quarter_tensor(engine, {20011}, 2);
                Tensor product = engine.create_tensor({1}, Core::DataType::Float32);
                BLASOps(recorder).dot(x, y, product);
                return {product};
            }

            /** @brief Records the sum of a vector's magnitudes. */
            std::vector<Tensor> record_asum(Engine& engine, TaskRecorder& recorder)
            {
                Tensor x = quarter_tensor(engine, {20011}, 3);
                Tensor magnitude = engine.create_tensor({1}, Core::DataType::Float32);
                BLASOps(recorder).asum(x, magnitude);
                return {magnitude};
            }

            /// @brief The rows of the table; each writes the same bytes however often it runs.
            constexpr GraphRow K_ROWS[] = {
                GraphRow{"Gemm", &record_gemm, true},
                GraphRow{"TransposedGemm", &record_transposed_gemm, true},
                GraphRow{"Gemv", &record_gemv},
                GraphRow{"Syrk", &record_syrk, true},
                GraphRow{"Dot", &record_dot, true},
                GraphRow{"Asum", &record_asum, true}};
        } // namespace

        /** @brief Runs one row on the graph without replay. */
        using Medium_BLASGraph = LayeredGraphTest;

        /** @brief Runs one row on the graph with replay allowed. */
        using Medium_BLASGraphReplay = ReplayedGraphTest;

        TEST_P(Medium_BLASGraph, RunsOnTheChainWithTheReferenceBits)
        {
            expect_reference_bytes_on(SushiRuntime::ExecutionLayer::Chain);
        }

        TEST_P(Medium_BLASGraphReplay, EachReplayOfOneRecordingGivesTheReferenceBits)
        {
            expect_reference_bytes_on(SushiRuntime::ExecutionLayer::Replay, 3);
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_BLASGraph, ::testing::ValuesIn(K_ROWS), graph_row_name);

        INSTANTIATE_TEST_SUITE_P(, Medium_BLASGraphReplay, ::testing::ValuesIn(K_ROWS),
                                 graph_row_name);
    } // namespace Test
} // namespace SushiBLAS
