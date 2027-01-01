/**************************************************************************/
/* test_tensor_float_kernel.cpp                                           */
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
 * @file test_tensor_float_kernel.cpp
 * @brief Tests the FLOAT32 tile the matrix units sum against products known exactly.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/core/product_precision.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tensor_float_support.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tensor_float_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_local_tiled.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::GemmTileRole;
            using Kernels::OperandAccess;

            /// @brief Rows of C: a whole block of every shape and an edge, in whole vectors.
            constexpr int64_t K_M = 200;

            /// @brief Columns of C: a whole block of every shape and an edge, in whole vectors.
            constexpr int64_t K_N = 152;

            /// @brief The summed extent: whole K tiles of 16 and one of 4.
            constexpr int64_t K_K = 100;

            /** @brief Returns an integer of 3 bits, which rounding to 11 bits keeps. */
            [[nodiscard]] float integer_at(int64_t i, int64_t salt)
            {
                return static_cast<float>((i * 7 + salt) % 5 - 2);
            }

            /** @brief Returns A * B of row-major operands by a triple loop in double. */
            [[nodiscard]] std::vector<float> naive_product(const std::vector<float>& a,
                                                           const std::vector<float>& b)
            {
                std::vector<float> c(static_cast<std::size_t>(K_M * K_N));
                for (int64_t row = 0; row < K_M; ++row)
                    for (int64_t col = 0; col < K_N; ++col)
                    {
                        double sum = 0.0;
                        for (int64_t p = 0; p < K_K; ++p)
                            sum += static_cast<double>(a[static_cast<std::size_t>(row * K_K + p)]) *
                                   b[static_cast<std::size_t>(p * K_N + col)];
                        c[static_cast<std::size_t>(row * K_N + col)] = static_cast<float>(sum);
                    }
                return c;
            }

            /** @brief Runs the rounded tile of a role on a device whose units multiply FLOAT32. */
            class Medium_TensorFloatKernel : public ::testing::TestWithParam<GemmTileRole>
            {
                protected:
                    /** @brief Skips on a device without the instruction. */
                    void SetUp() override
                    {
                        const Device::Profile& profile = Device::profile_for(queue());
                        if (!Kernels::K_COMPILES_TENSOR_FLOAT ||
                            profile.matrix_unit != Device::MatrixUnit::NvidiaMmaSm80)
                            GTEST_SKIP() << "the device has no FLOAT32 matrix units";
                    }

                    /** @brief Returns the queue every test of the program shares. */
                    [[nodiscard]] static sycl::queue& queue()
                    {
                        return TestEnvironment::queue();
                    }

                    /** @brief Returns A * B from the rounded tile of the test's role. */
                    [[nodiscard]] static std::vector<float> rounded_product(
                        const std::vector<float>& a, const std::vector<float>& b)
                    {
                        const SharedArray<float> a_on_device(queue(), a);
                        const SharedArray<float> b_on_device(queue(), b);
                        SharedArray<float> c(
                            queue(), std::vector<float>(static_cast<std::size_t>(K_M * K_N), 9.0F));
                        const Core::ProductPrecision precision =
                            Core::ProductPrecision::TensorFloat32;
                        Kernels::visit_product_tile<float>(GetParam(), precision, [&](auto tile)
                        {
                            return Kernels::SYCL::Detail::gemm_local_tiled<
                                float, typename decltype(tile)::Shape>(
                                queue(), K_M, K_N, K_K, 1.0F, a_on_device.get(),
                                OperandAccess{K_K, 1, false}, 0, b_on_device.get(),
                                OperandAccess{K_N, 1, false}, 0, 0.0F, c.get(),
                                OperandAccess{K_N, 1, false}, 0, 1, {},
                                Kernels::GemmIdentityEpilogue{});
                        }).wait_and_throw();
                        return std::vector<float>(c.get(), c.get() + K_M * K_N);
                    }
            };
        } // namespace

        TEST_P(Medium_TensorFloatKernel, FactorsOfFewBitsGiveTheExactProduct)
        {
            std::vector<float> a(static_cast<std::size_t>(K_M * K_K));
            std::vector<float> b(static_cast<std::size_t>(K_K * K_N));
            for (std::size_t i = 0; i < a.size(); ++i)
                a[i] = integer_at(static_cast<int64_t>(i), 1);
            for (std::size_t i = 0; i < b.size(); ++i)
                b[i] = integer_at(static_cast<int64_t>(i), 3);

            EXPECT_EQ(rounded_product(a, b), naive_product(a, b));
        }

        TEST_P(Medium_TensorFloatKernel, AFactorIsRoundedToTheNearestElevenBits)
        {
            // 1 + 2^-13 rounds to 1 and 1 + 3 * 2^-12 to 1 + 2^-10, so each product is 1 + 2^-10.
            const std::vector<float> a(static_cast<std::size_t>(K_M * K_K), 1.0F + 0x1p-13F);
            const std::vector<float> b(static_cast<std::size_t>(K_K * K_N), 1.0F + 0x3p-12F);

            const std::vector<float> expected(static_cast<std::size_t>(K_M * K_N),
                                              static_cast<float>(K_K) * (1.0F + 0x1p-10F));
            EXPECT_EQ(rounded_product(a, b), expected);
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_TensorFloatKernel,
                                 ::testing::Values(GemmTileRole::Large, GemmTileRole::Dense,
                                                   GemmTileRole::DenseTall,
                                                   GemmTileRole::DenseWide),
                                 [](const ::testing::TestParamInfo<GemmTileRole>& info)
                                 {
                                     return std::string(Kernels::to_string(info.param));
                                 });
    } // namespace Test
} // namespace SushiBLAS
