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
 * @brief Tests that recorded window operations give the reference bits on a chain and on a replay.
 * @author Mustafa Garip
 */

#include <vector>

#include <gtest/gtest.h>
#include <SushiRuntime/report/run_report.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/geometry/convolution_activation.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/spatial/spatial.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

#include "support/layered_graph_run.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns the geometry of 2x2 windows two elements apart. */
            Spatial::ConvGeometry two_by_two()
            {
                Spatial::ConvGeometry geometry;
                geometry.kernel_h = 2;
                geometry.kernel_w = 2;
                geometry.stride_h = 2;
                geometry.stride_w = 2;
                return geometry;
            }

            /** @brief Records a maximum over windows, then its backward, which reads the indices it wrote. */
            std::vector<Tensor> record_pool_max(Engine& engine, TaskRecorder& recorder)
            {
                SpatialOps ops(recorder);
                Tensor in = quarter_tensor(engine, {2, 16, 12, 3}, 1);
                Tensor out = engine.create_tensor({2, 8, 6, 3}, Core::DataType::Float32);
                Tensor indices = engine.create_tensor({2, 8, 6, 3}, Core::DataType::Int64);
                Tensor back = engine.create_tensor({2, 16, 12, 3}, Core::DataType::Float32);
                ops.pool_max(in, out, indices, two_by_two());
                ops.pool_max_backward(out, indices, back, two_by_two());
                return {out, indices, back};
            }

            /** @brief Records the average over windows, whose divisor is a power of two. */
            std::vector<Tensor> record_pool_avg(Engine& engine, TaskRecorder& recorder)
            {
                Tensor in = quarter_tensor(engine, {2, 16, 12, 3}, 2);
                Tensor out = engine.create_tensor({2, 8, 6, 3}, Core::DataType::Float32);
                SpatialOps(recorder).pool_avg(in, out, two_by_two());
                return {out};
            }

            /** @brief Records an image whose elements are repeated along both sides. */
            std::vector<Tensor> record_upsample(Engine& engine, TaskRecorder& recorder)
            {
                Tensor in = quarter_tensor(engine, {2, 8, 6, 3}, 3);
                Tensor out = engine.create_tensor({2, 16, 12, 3}, Core::DataType::Float32);
                SpatialOps(recorder).upsample_nearest(in, out, 2, 2);
                return {out};
            }

            /** @brief Records a convolution, its bias and activation, and its image gradient. */
            std::vector<Tensor> record_convolution(Engine& engine, TaskRecorder& recorder)
            {
                SpatialOps ops(recorder);
                const Spatial::ConvGeometry window{3, 3, 2, 2, 1, 1, 1, 1};
                Tensor in = quarter_tensor(engine, {2, 16, 12, 4}, 4);
                Tensor weights = quarter_tensor(engine, {6, 3, 3, 4}, 5);
                Tensor bias = quarter_tensor(engine, {6}, 6);
                Tensor out = engine.create_tensor({2, 8, 6, 6}, Core::DataType::Float32);
                Tensor dx = engine.create_tensor({2, 16, 12, 4}, Core::DataType::Float32);
                ops.convolution(in, weights, &bias, out, window,
                                {Spatial::ActivationKind::LeakyReLU, 0.5f});
                ops.convolution_backward(out, weights, dx, window);
                return {out, dx};
            }

            /** @brief Records the filter gradient of a convolution. */
            std::vector<Tensor> record_filter_gradient(Engine& engine, TaskRecorder& recorder)
            {
                const Spatial::ConvGeometry window{3, 3, 2, 2, 1, 1, 1, 1};
                Tensor dy = quarter_tensor(engine, {2, 8, 6, 6}, 7);
                Tensor in = quarter_tensor(engine, {2, 16, 12, 4}, 8);
                Tensor dweights = engine.create_tensor({6, 3, 3, 4}, Core::DataType::Float32);
                SpatialOps(recorder).convolution_weights_backward(dy, in, dweights, window);
                return {dweights};
            }

            /// @brief The rows of the table; each writes the same bytes however often it runs.
            constexpr GraphRow K_ROWS[] = {GraphRow{"Convolution", &record_convolution, true},
                                           GraphRow{"FilterGradient", &record_filter_gradient, true},
                                           GraphRow{"PoolMax", &record_pool_max},
                                           GraphRow{"PoolAvg", &record_pool_avg},
                                           GraphRow{"UpsampleNearest", &record_upsample}};
        } // namespace

        /** @brief Runs one row on the graph without replay. */
        using Medium_SpatialGraph = LayeredGraphTest;

        /** @brief Runs one row on the graph with replay allowed. */
        using Medium_SpatialGraphReplay = ReplayedGraphTest;

        TEST_P(Medium_SpatialGraph, RunsOnTheChainWithTheReferenceBits)
        {
            expect_reference_bytes_on(SushiRuntime::ExecutionLayer::Chain);
        }

        TEST_P(Medium_SpatialGraphReplay, EachReplayOfOneRecordingGivesTheReferenceBits)
        {
            expect_reference_bytes_on(SushiRuntime::ExecutionLayer::Replay, 3);
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_SpatialGraph, ::testing::ValuesIn(K_ROWS), graph_row_name);

        INSTANTIATE_TEST_SUITE_P(, Medium_SpatialGraphReplay, ::testing::ValuesIn(K_ROWS),
                                 graph_row_name);
    } // namespace Test
} // namespace SushiBLAS
