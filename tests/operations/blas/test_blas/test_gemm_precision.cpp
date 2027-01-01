/**************************************************************************/
/* test_gemm_precision.cpp                                                */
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
 * @file test_gemm_precision.cpp
 * @brief Tests that a recorder decides whether a product may round its FLOAT32 factors.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tensor_float_support.hpp>
#include <SushiBLAS/core/product_precision.hpp>
#include <SushiBLAS/engine_fixture/recording_fixture.hpp>
#include <SushiBLAS/engine_fixture/sushiblas_test.hpp>
#include <SushiBLAS/io/io.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief The order of the matrices, whole blocks of every tile.
            constexpr int64_t K_ORDER = 128;

            /// @brief A factor of 14 significant bits, whose nearest value of 11 bits is one.
            constexpr float K_LONG_FACTOR = 1.0f + 0x1p-13f;
        } // namespace

        /** @brief Multiplies a matrix of K_LONG_FACTOR by one of ones. */
        class Medium_GemmPrecision : public SushiBLASTest
        {
            protected:
                /** @brief Returns the product a recorder of @p precision runs on the device. */
                [[nodiscard]] std::vector<float> product(Core::ProductPrecision precision)
                {
                    set_mode(ExecutionMode::ForceSYCL);
                    const std::size_t elements = static_cast<std::size_t>(K_ORDER * K_ORDER);
                    const Tensor a = create_initialized_tensor<float>(
                        {K_ORDER, K_ORDER}, std::vector<float>(elements, K_LONG_FACTOR));
                    const Tensor b = create_initialized_tensor<float>(
                        {K_ORDER, K_ORDER}, std::vector<float>(elements, 1.0f));
                    Tensor c = engine->create_tensor({K_ORDER, K_ORDER}, Core::DataType::Float32);
                    RecordingFixture graph(TestEnvironment::runtime(), *engine);
                    graph.recorder().set_product_precision(precision);
                    BLASOps(graph.recorder()).gemm(a, b, c);
                    graph.run().value();
                    return SushiBLAS::IO().to_vector<float>(c);
                }

                /** @brief Returns a product whose every element is @p value. */
                [[nodiscard]] static std::vector<float> filled(float value)
                {
                    return std::vector<float>(static_cast<std::size_t>(K_ORDER * K_ORDER), value);
                }
        };

        TEST_F(Medium_GemmPrecision, AProductKeepsEveryBitUntilItsRecorderIsToldOtherwise)
        {
            EXPECT_EQ(product(Core::ProductPrecision::Float32), filled(K_ORDER * K_LONG_FACTOR));
        }

        TEST_F(Medium_GemmPrecision, ARecorderThatAllowsItRoundsTheFactors)
        {
            const Device::Profile& profile = Device::profile_for(TestEnvironment::queue());
            if (!Kernels::K_COMPILES_TENSOR_FLOAT ||
                profile.matrix_unit != Device::MatrixUnit::NvidiaMmaSm80)
                GTEST_SKIP() << "the device has no FLOAT32 matrix units";

            EXPECT_EQ(product(Core::ProductPrecision::TensorFloat32),
                      filled(static_cast<float>(K_ORDER)));
        }
    } // namespace Test
} // namespace SushiBLAS
