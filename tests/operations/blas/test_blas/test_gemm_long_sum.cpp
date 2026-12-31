/**************************************************************************/
/* test_gemm_long_sum.cpp                                                 */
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
 * @file test_gemm_long_sum.cpp
 * @brief Tests that a product over a long K gives the exact sums whichever kernel the recorder's
 *        caller lets it take.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/engine_fixture/recording_fixture.hpp>
#include <SushiBLAS/engine_fixture/sushiblas_test.hpp>
#include <SushiBLAS/io/io.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Holds the extents of one product `A^T * B` and who is to run it. */
            struct LongSumRow
            {
                const char* name;           /**< The row's suffix. */
                int64_t m;                  /**< Rows of C. */
                int64_t n;                  /**< Columns of C. */
                bool expects_command_graph; /**< Whether a command graph is to hold the product. */
            };

            /// @brief The summed extent: the windows of a 160 x 160 output over two images.
            constexpr int64_t K_LONG = 51200;

            /** @brief Names a row by its name. */
            std::string long_sum_row_name(const ::testing::TestParamInfo<LongSumRow>& info)
            {
                return info.param.name;
            }

            /** @brief Returns `A^T * B` summed on the host. */
            std::vector<float> summed(const std::vector<float>& a, const std::vector<float>& b,
                                      std::size_t m, std::size_t n)
            {
                std::vector<float> c(m * n, 0.0f);
                for (std::size_t k = 0; k < static_cast<std::size_t>(K_LONG); ++k)
                    for (std::size_t i = 0; i < m; ++i)
                        for (std::size_t j = 0; j < n; ++j)
                            c[i * n + j] += a[k * m + i] * b[k * n + j];
                return c;
            }
        } // namespace

        /** @brief Runs a filter gradient's product: few elements of C, each a long sum. */
        class Medium_GemmLongSum : public SushiBLASTest,
                                   public ::testing::WithParamInterface<LongSumRow>
        {

        };

        TEST_P(Medium_GemmLongSum, EverySumIsExact)
        {
            const LongSumRow& row = GetParam();
            // A product is at most 9 and a sum at most 460800, which a float holds exactly.
            const std::vector<float> a =
                small_integers<float>(static_cast<std::size_t>(K_LONG * row.m), 1);
            const std::vector<float> b =
                small_integers<float>(static_cast<std::size_t>(K_LONG * row.n), 2);
            const Tensor A = create_initialized_tensor<float>({K_LONG, row.m}, a);
            const Tensor B = create_initialized_tensor<float>({K_LONG, row.n}, b);
            Tensor C = engine->create_tensor({row.m, row.n}, Core::DataType::Float32);
            RecordingFixture graph(TestEnvironment::runtime(), *engine);
            graph.recorder().set_expects_command_graph(row.expects_command_graph);

            BLASOps(graph.recorder())
                .gemm(A, B, C, Core::Transpose::Trans, Core::Transpose::NoTrans, 1.0f, 0.0f);
            graph.run().value();

            EXPECT_EQ(SushiBLAS::IO().to_vector<float>(C),
                      summed(a, b, static_cast<std::size_t>(row.m),
                             static_cast<std::size_t>(row.n)));
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_GemmLongSum,
                                 ::testing::Values(LongSumRow{"OneBlock", 16, 27, false},
                                                   LongSumRow{"OneBlockRecorded", 16, 27, true},
                                                   LongSumRow{"TwoBlocks", 32, 144, false},
                                                   LongSumRow{"TwoBlocksRecorded", 32, 144, true}),
                                 long_sum_row_name);
    } // namespace Test
} // namespace SushiBLAS
