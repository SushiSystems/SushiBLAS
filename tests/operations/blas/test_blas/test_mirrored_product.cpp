/**************************************************************************/
/* test_mirrored_product.cpp                                              */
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
 * @file test_mirrored_product.cpp
 * @brief Tests that symv, spmv and sbmv on the tile-once product equal their reference kernels.
 * @author Mustafa Garip
 */

#include <limits>
#include <string>
#include <vector>
#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>
#include <SushiRuntime/core/span.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/operands/scalar.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/blas_test_oracle/blas_structured.hpp>
#include <SushiBLAS/engine_fixture/sushiblas_test.hpp>
#include <SushiBLAS/tensor_expectations/scalar_dtype.hpp>
#include <SushiBLAS/tensor_expectations/tensor_readback.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include "blas_rows.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief Holds the scale of the product; a power of two keeps every sum exact.
            constexpr float K_ALPHA = 2.0f;

            /// @brief Holds the scale of the prior y; exact for the same reason.
            constexpr float K_BETA = -1.0f;

            /// @brief Holds the band width of the narrow sbmv case: rows shorter than one tile.
            constexpr int64_t K_NARROW_BAND = 3;

            /// @brief Holds the band width of the wide sbmv case: rows over two tiles.
            constexpr int64_t K_WIDE_BAND = 40;

            /**
             * @struct MirroredForm
             * @brief Names the triangle stored and the order, which leaves a partial last tile.
             */
            struct MirroredForm
            {
                Core::Uplo uplo; /**< The triangle the call reads. */
                int64_t n;       /**< The order of A; no multiple of the 32-element tile. */
            };

            /** @brief Returns the tail of a row named by a triangle and an order. */
            [[nodiscard]] std::string axis_name(const MirroredForm& form)
            {
                return "_" + word(form.uplo) + "_N" + std::to_string(form.n);
            }

            /** @brief Returns both triangles at two orders with a partial last tile. */
            [[nodiscard]] std::vector<MirroredForm> mirrored_forms()
            {
                std::vector<MirroredForm> forms;
                for (const Core::Uplo uplo : {Core::Uplo::Upper, Core::Uplo::Lower})
                    for (const int64_t n : {int64_t{45}, int64_t{70}})
                        forms.push_back({uplo, n});
                return forms;
            }

            /** @brief Returns a whole number in [-3, 3] that varies with i. */
            [[nodiscard]] float whole_number(std::size_t i)
            {
                return static_cast<float>(static_cast<int64_t>(i % 7) - 3);
            }

            /** @brief Returns count whole numbers starting at the index seed. */
            [[nodiscard]] std::vector<float> whole_numbers(int64_t count, std::size_t seed)
            {
                std::vector<float> values(static_cast<std::size_t>(count));
                for (std::size_t i = 0; i < values.size(); ++i)
                    values[i] = whole_number(i * 3 + seed);
                return values;
            }
        } // namespace

        /** @brief Runs the mirrored products in both kernels on exact data. */
        class Medium_MirroredProduct : public BlasRowCase<BlasEngineStart, MirroredForm>
        {
            protected:
                /** @brief Returns a tensor of dims that holds stored in storage order. */
                [[nodiscard]] Tensor tensor_of(const std::vector<int64_t>& dims,
                                               const std::vector<float>& stored)
                {
                    Tensor tensor = engine->create_tensor(
                        SushiRuntime::span<const int64_t>(dims.data(), dims.size()),
                        sushiblas_dtype<float>());
                    TestEnvironment::queue()
                        .memcpy(tensor.data(), stored.data(), stored.size() * sizeof(float))
                        .wait();
                    return tensor;
                }

                /** @brief Returns y after routine, run in the mode of the row's layout. */
                template<typename Routine>
                [[nodiscard]] std::vector<float> y_under(ExecutionMode mode, Routine routine)
                {
                    start(GetParam().layout, mode);
                    const int64_t n = GetParam().axis.n;
                    const Tensor x = tensor_of({n}, whole_numbers(n, 1));
                    Tensor y = tensor_of({n}, whole_numbers(n, 2));
                    routine(x, y);
                    EXPECT_TRUE(recording->run().has_value());
                    return read_tensor<float>(y);
                }

                /** @brief Returns the dense symmetric source matrix, row by row. */
                [[nodiscard]] std::vector<float> dense() const
                {
                    const int64_t n = GetParam().axis.n;
                    return whole_numbers(n * n, 0);
                }

                /** @brief Returns y of sbmv over a band of k off-diagonals under mode. */
                [[nodiscard]] std::vector<float> sbmv_y(ExecutionMode mode, int64_t k)
                {
                    const int64_t n = GetParam().axis.n;
                    const Core::Uplo uplo = GetParam().axis.uplo;
                    return y_under(mode, [&](const Tensor& x, Tensor& y)
                    {
                        const bool by_columns = engine->layout() == Core::Layout::ColumnMajor;
                        const std::vector<float> band = to_triangle_band(
                            dense(), n, uplo, k, k + 1, engine->layout(),
                            std::numeric_limits<float>::quiet_NaN());
                        const Tensor a = by_columns ? tensor_of({k + 1, n}, band)
                                                    : tensor_of({n, k + 1}, band);
                        SushiBLAS::BLASOps(recorder()).sbmv(a, x, y, uplo, k, K_ALPHA, K_BETA);
                    });
                }
        };

        /**
         * @brief Tests that symv on the tile-once product equals the reference kernel.
         * @see modules/operations/blas/README.md
         */
        TEST_P(Medium_MirroredProduct, SymvEqualsTheReference)
        {
            const int64_t n = GetParam().axis.n;
            const Core::Uplo uplo = GetParam().axis.uplo;
            const auto symv = [&](const Tensor& x, Tensor& y)
            {
                const Tensor a = tensor_of({n, n}, in_layout(dense(), n, n, engine->layout()));
                SushiBLAS::BLASOps(recorder()).symv(a, x, y, uplo, K_ALPHA, K_BETA);
            };

            const std::vector<float> reference = y_under(ExecutionMode::ForceReference, symv);
            EXPECT_EQ(y_under(ExecutionMode::ForceSYCL, symv), reference);
        }

        /**
         * @brief Tests that spmv on the tile-once product equals the reference kernel.
         * @see modules/operations/blas/README.md
         */
        TEST_P(Medium_MirroredProduct, SpmvEqualsTheReference)
        {
            const int64_t n = GetParam().axis.n;
            const Core::Uplo uplo = GetParam().axis.uplo;
            const auto spmv = [&](const Tensor& x, Tensor& y)
            {
                const std::vector<float> packed = to_packed(dense(), n, uplo, engine->layout());
                const Tensor ap = tensor_of({static_cast<int64_t>(packed.size())}, packed);
                SushiBLAS::BLASOps(recorder()).spmv(ap, x, y, uplo, K_ALPHA, K_BETA);
            };

            const std::vector<float> reference = y_under(ExecutionMode::ForceReference, spmv);
            EXPECT_EQ(y_under(ExecutionMode::ForceSYCL, spmv), reference);
        }

        /**
         * @brief Tests that sbmv with rows shorter than one tile equals the reference kernel.
         * @see modules/operations/blas/README.md
         */
        TEST_P(Medium_MirroredProduct, NarrowSbmvEqualsTheReference)
        {
            const std::vector<float> reference = sbmv_y(ExecutionMode::ForceReference, K_NARROW_BAND);
            EXPECT_EQ(sbmv_y(ExecutionMode::ForceSYCL, K_NARROW_BAND), reference);
        }

        /**
         * @brief Tests that sbmv with rows over two tiles equals the reference kernel.
         * @see modules/operations/blas/README.md
         */
        TEST_P(Medium_MirroredProduct, WideSbmvEqualsTheReference)
        {
            const std::vector<float> reference = sbmv_y(ExecutionMode::ForceReference, K_WIDE_BAND);
            EXPECT_EQ(sbmv_y(ExecutionMode::ForceSYCL, K_WIDE_BAND), reference);
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_MirroredProduct,
                                 ::testing::ValuesIn(rows_of<MirroredForm>(
                                     {Core::DataType::Float32}, {ExecutionMode::ForceSYCL},
                                     mirrored_forms())),
                                 row_name<MirroredForm>);
    } // namespace Test
} // namespace SushiBLAS
