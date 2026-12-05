/**************************************************************************/
/* test_spatial_overlap.cpp                                               */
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
 * @file test_spatial_overlap.cpp
 * @brief Tests that each spatial operation refuses a written tensor that overlaps one it reads.
 * @author Mustafa Garip
 * @see tests/operations/spatial/README.md
 */

#include <array>
#include <vector>
#include <cstdint>
#include <gtest/gtest.h>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/spatial/spatial.hpp>
#include <SushiBLAS/engine_fixture/host_engine_test.hpp>
#include "support/refusal_naming.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns a row-major view of dims over the storage of parent. */
            Tensor view_of(const Tensor& parent, const std::vector<int64_t>& dims)
            {
                std::array<int64_t, Core::K_MAX_TENSOR_RANK> strides{};
                int64_t stride = 1;
                for (int i = static_cast<int>(dims.size()) - 1; i >= 0; --i)
                {
                    strides[static_cast<std::size_t>(i)] = stride;
                    stride *= dims[static_cast<std::size_t>(i)];
                }
                return Tensor(parent.storage, dims, strides, parent.dtype, parent.storage_offset,
                              parent.layout);
            }
        } // namespace

        /** @brief Records each operation with one tensor written over one it reads. */
        class Small_SpatialOverlapTest : public HostEngineTest
        {
        };

        TEST_F(Small_SpatialOverlapTest, Im2colRefusesColumnsOverItsImage)
        {
            auto image = engine->create_tensor({1, 2, 2, 1});
            Tensor cols = view_of(image, {4, 1});
            expect_refusal_naming(
                [&] { SpatialOps(recorder()).im2col(image, cols, Spatial::ConvGeometry{}, 2, 2); },
                "overlaps");
        }

        TEST_F(Small_SpatialOverlapTest, Col2imRefusesAnImageOverItsColumns)
        {
            auto cols = engine->create_tensor({4, 1});
            Tensor image = view_of(cols, {1, 2, 2, 1});
            expect_refusal_naming(
                [&] { SpatialOps(recorder()).col2im(cols, image, Spatial::ConvGeometry{}, 2, 2); },
                "overlaps");
        }

        TEST_F(Small_SpatialOverlapTest, PoolAvgRefusesAnOutputOverItsInput)
        {
            auto t = engine->create_tensor({1, 2, 2, 1});
            expect_refusal_naming(
                [&] { SpatialOps(recorder()).pool_avg(t, t, Spatial::ConvGeometry{}); },
                "overlaps");
        }

        TEST_F(Small_SpatialOverlapTest, PoolAvgBackwardRefusesAGradientOverItsSource)
        {
            auto t = engine->create_tensor({1, 2, 2, 1});
            expect_refusal_naming(
                [&] { SpatialOps(recorder()).pool_avg_backward(t, t, Spatial::ConvGeometry{}); },
                "overlaps");
        }

        TEST_F(Small_SpatialOverlapTest, PoolMaxRefusesAnOutputOverItsInput)
        {
            auto t = engine->create_tensor({1, 2, 2, 1});
            auto indices = engine->create_tensor({1, 2, 2, 1}, Core::DataType::Int64);
            expect_refusal_naming(
                [&] { SpatialOps(recorder()).pool_max(t, t, indices, Spatial::ConvGeometry{}); },
                "overlaps");
        }

        TEST_F(Small_SpatialOverlapTest, PoolMaxBackwardRefusesAGradientOverItsSource)
        {
            auto t = engine->create_tensor({1, 2, 2, 1});
            auto indices = engine->create_tensor({1, 2, 2, 1}, Core::DataType::Int64);
            expect_refusal_naming(
                [&]
                {
                    SpatialOps(recorder()).pool_max_backward(t, indices, t,
                                                             Spatial::ConvGeometry{});
                },
                "overlaps");
        }

        TEST_F(Small_SpatialOverlapTest, UpsampleNearestRefusesAnOutputOverItsInput)
        {
            auto t = engine->create_tensor({1, 2, 2, 1});
            expect_refusal_naming([&] { SpatialOps(recorder()).upsample_nearest(t, t, 1, 1); },
                                  "overlaps");
        }

        TEST_F(Small_SpatialOverlapTest, UpsampleNearestBackwardRefusesAGradientOverItsSource)
        {
            auto t = engine->create_tensor({1, 2, 2, 1});
            expect_refusal_naming(
                [&] { SpatialOps(recorder()).upsample_nearest_backward(t, t, 1, 1); },
                "overlaps");
        }
    } // namespace Test
} // namespace SushiBLAS
