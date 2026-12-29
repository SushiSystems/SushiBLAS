/**************************************************************************/
/* test_gemm.cpp                                                          */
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
 * @file test_gemm.cpp
 * @brief Tests the public gemm against the reference kernel and hand-computed results.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine_fixture/sushiblas_test.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/tensor_expectations/scalar_dtype.hpp>
#include <SushiBLAS/tensor_expectations/tensor_comparison.hpp>
#include <SushiBLAS/tensor_expectations/tensor_fill.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include "blas_rows.hpp"
#include "gemm_cases.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        using namespace GemmCases;

        namespace
        {
            /** @brief Shapes the SYCL kernel is compared with the reference on, in both layouts. */
            const std::vector<GemmCase> K_AGREEMENT_CASES = {
                // Small, rectangular, ragged and short-K shapes.
                {Transpose::NoTrans, Transpose::NoTrans, 4, 4, 4, 1, 1.0, 0.0},
                {Transpose::NoTrans, Transpose::NoTrans, 8, 16, 4, 1, 1.0, 0.0},
                {Transpose::NoTrans, Transpose::NoTrans, 37, 23, 13, 1, 1.0, 0.0},
                {Transpose::NoTrans, Transpose::NoTrans, 40, 40, 3, 1, 1.0, 0.0},
                {Transpose::NoTrans, Transpose::NoTrans, 1, 1, 1, 1, 1.0, 0.0},
                {Transpose::NoTrans, Transpose::NoTrans, 65, 2, 33, 1, 1.0, 0.0},
                {Transpose::NoTrans, Transpose::NoTrans, 2, 65, 33, 1, 1.0, 0.0},
                // Beta zero over a C that starts full of NaN.
                {Transpose::NoTrans, Transpose::NoTrans, 37, 23, 13, 1, 1.5, 0.0},
                // Deep products and a result wide enough for sixteen column lanes.
                {Transpose::NoTrans, Transpose::NoTrans, 5, 7, 4133, 1, 1.0 / 4096.0, 0.0},
                {Transpose::NoTrans, Transpose::Trans, 5, 7, 4133, 1, 1.0 / 4096.0, 0.5},
                {Transpose::Trans, Transpose::Trans, 9, 4, 4133, 1, 1.0 / 4096.0, 0.5},
                {Transpose::NoTrans, Transpose::NoTrans, 33, 131, 4133, 1, 1.0 / 4096.0, 0.5},
                {Transpose::Trans, Transpose::NoTrans, 41, 70, 4133, 1, 1.0 / 4096.0, 0.0},
                {Transpose::NoTrans, Transpose::NoTrans, 5, 6, 4100, 3, 1.0 / 4096.0, 0.5},
                // The four forms of op(A) and op(B) under scalars that scale both terms.
                {Transpose::NoTrans, Transpose::NoTrans, 17, 19, 11, 1, 1.5, 0.5},
                {Transpose::Trans, Transpose::NoTrans, 17, 19, 11, 1, 1.5, 0.5},
                {Transpose::NoTrans, Transpose::Trans, 17, 19, 11, 1, 1.5, 0.5},
                {Transpose::Trans, Transpose::Trans, 17, 19, 11, 1, 1.5, 0.5},
                // Distinct m, n and k give the three operands three distinct batch strides.
                {Transpose::NoTrans, Transpose::NoTrans, 13, 7, 5, 4, 1.5, 0.5},
                {Transpose::NoTrans, Transpose::NoTrans, 33, 17, 23, 3, 1.0, 0.0},
                // Weight-gradient forms deep enough to be cut into depth slices on a GPU.
                {Transpose::Trans, Transpose::NoTrans, 64, 72, 2600, 2, 1.0 / 4096.0, 0.5},
                {Transpose::Trans, Transpose::NoTrans, 128, 72, 2600, 1, 1.0 / 4096.0, 0.0},
                {Transpose::Trans, Transpose::NoTrans, 27, 32, 3000, 1, 1.0 / 4096.0, 0.0}};

            /** @brief Returns the rows of every element type, layout and agreement case. */
            [[nodiscard]] std::vector<Row<GemmCase>> agreement_rows()
            {
                return rows_of({DataType::Half, DataType::Float32, DataType::Float64,
                                DataType::Complex32, DataType::Complex64},
                               {ExecutionMode::ForceSYCL}, K_AGREEMENT_CASES);
            }
        } // namespace

        /** @brief Compares the SYCL kernel with the reference one on random operands. */
        class GemmAgreementCase : public BlasEngineStart
        {
            protected:
                /**
                 * @brief Differential check of the SYCL kernel against the reference one.
                 *
                 * The reference kernel is the specification of the operation, so every shape is
                 * judged against it. A defect the two share is caught by the hand-computed rows.
                 */
                template<typename T>
                void expect_agreement(Layout layout, const GemmCase& c)
                {
                    const DataType dtype = sushiblas_dtype<T>();
                    const CaseStorage s = storage_of(layout, c);

                    Tensor A = tensor_of_dims(*engine, operand_dims(s.a_rows, s.a_cols, c.batch), dtype);
                    Tensor B = tensor_of_dims(*engine, operand_dims(s.b_rows, s.b_cols, c.batch), dtype);
                    Tensor C_actual = tensor_of_dims(*engine, operand_dims(c.m, c.n, c.batch), dtype);
                    Tensor C_expected = tensor_of_dims(*engine, operand_dims(c.m, c.n, c.batch), dtype);
                    fill_random<T>(A);
                    fill_random<T>(B);
                    seed_output<T>(C_actual, C_expected, c.beta == 0.0);

                    set_mode(ExecutionMode::ForceSYCL);
                    SushiBLAS::BLASOps(recorder()).gemm(A, B, C_actual, c.trans_a, c.trans_b,
                                                        c.alpha, c.beta);
                    recording->run().value();

                    set_mode(ExecutionMode::ForceReference);
                    SushiBLAS::BLASOps(recorder()).gemm(A, B, C_expected, c.trans_a, c.trans_b,
                                                        c.alpha, c.beta);
                    recording->run().value();

                    expect_close<T>(download_as<T>(C_actual), download_as<T>(C_expected),
                                    product_magnitudes<T>(layout, c, download_as<T>(A),
                                                          download_as<T>(B)), c);
                }

            private:
                /**
                 * @brief Gives both output tensors the same starting contents.
                 * @param poison Whether to fill with NaN, which must never survive a beta of
                 *        zero: reading C at all is a defect there.
                 */
                template<typename T>
                void seed_output(Tensor& actual, Tensor& expected, bool poison)
                {
                    if (poison)
                    {
                        const std::vector<float> nans(static_cast<std::size_t>(actual.num_elements),
                                                      std::numeric_limits<float>::quiet_NaN());
                        fill_tensor(actual, nans);
                        fill_tensor(expected, nans);
                        return;
                    }

                    fill_random<T>(actual);
                    TestEnvironment::queue()
                        .memcpy(expected.data(), actual.data(),
                                static_cast<std::size_t>(actual.num_elements) * sizeof(T))
                        .wait();
                }
        };

        /** @brief Runs the agreement cases over layout and element type. */
        class Medium_GemmAgreement : public BlasRowCase<GemmAgreementCase, GemmCase>
        {

        };

        TEST_P(Medium_GemmAgreement, TheSyclKernelAgreesWithTheReferenceKernel)
        {
            with_element(GetParam().type, [&](auto element)
            {
                using T = typename decltype(element)::type;
                expect_agreement<T>(GetParam().layout, GetParam().axis);
            });
        }

        INSTANTIATE_TEST_SUITE_P(
            , Medium_GemmAgreement, ::testing::ValuesIn(agreement_rows()), row_name<GemmCase>);

        namespace
        {
            /**
             * @brief Returns the storage-order values of a row-ordered matrix, or of its transpose.
             * @param row_ordered The matrix, row by row.
             * @param transposed Whether the stored matrix is the transpose of the given one.
             */
            [[nodiscard]] std::vector<float> stored_values(const std::vector<float>& row_ordered,
                                                          int64_t rows, int64_t cols, Layout layout,
                                                          bool transposed)
            {
                const int64_t out_rows = transposed ? cols : rows;
                const int64_t out_cols = transposed ? rows : cols;
                std::vector<float> stored(row_ordered.size());
                for (int64_t i = 0; i < out_rows; ++i)
                    for (int64_t j = 0; j < out_cols; ++j)
                    {
                        const float value = transposed ? row_ordered[static_cast<std::size_t>(j * cols + i)]
                                                       : row_ordered[static_cast<std::size_t>(i * cols + j)];
                        const int64_t at = layout == Layout::RowMajor ? i * out_cols + j : j * out_rows + i;
                        stored[static_cast<std::size_t>(at)] = value;
                    }
                return stored;
            }
        } // namespace

        /** @brief Pins the product of two small integer matrices on both kernels and layouts. */
        class Medium_GemmHandComputed : public BlasRowCase<BlasEngineStart, Core::Transpose>
        {

        };

        TEST_P(Medium_GemmHandComputed, TheProductOfTwoSmallMatricesIsTheHandComputedOne)
        {
            // A (2x3) = [[1,2,3],[4,5,6]], B (3x2) = [[1,0],[0,1],[1,1]], C = [[4,5],[10,11]].
            const bool a_stored_transposed = GetParam().axis == Transpose::Trans;
            const Layout layout = GetParam().layout;
            auto A = a_stored_transposed
                         ? create_initialized_tensor<float>(
                               {3, 2}, stored_values({1, 2, 3, 4, 5, 6}, 2, 3, layout, true))
                         : create_initialized_tensor<float>(
                               {2, 3}, stored_values({1, 2, 3, 4, 5, 6}, 2, 3, layout, false));
            auto B = create_initialized_tensor<float>(
                {3, 2}, stored_values({1, 0, 0, 1, 1, 1}, 3, 2, layout, false));
            auto C = engine->create_tensor({2, 2}, DataType::Float32);

            SushiBLAS::BLASOps(recorder()).gemm(A, B, C, GetParam().axis, Transpose::NoTrans);
            recording->run().value();

            expect_tensor_equal(C, stored_values({4, 5, 10, 11}, 2, 2, layout, false));
        }

        TEST_P(Medium_GemmHandComputed, AlphaScalesTheProductAndBetaTheOldC)
        {
            // The product [[4,5],[10,11]] of the test above, with alpha 2 and beta -1 on a C of ones: [[7,9],[19,21]].
            const bool a_stored_transposed = GetParam().axis == Transpose::Trans;
            const Layout layout = GetParam().layout;
            auto A = a_stored_transposed
                         ? create_initialized_tensor<float>(
                               {3, 2}, stored_values({1, 2, 3, 4, 5, 6}, 2, 3, layout, true))
                         : create_initialized_tensor<float>(
                               {2, 3}, stored_values({1, 2, 3, 4, 5, 6}, 2, 3, layout, false));
            auto B = create_initialized_tensor<float>(
                {3, 2}, stored_values({1, 0, 0, 1, 1, 1}, 3, 2, layout, false));
            auto C = create_initialized_tensor<float>({2, 2}, stored_values({1, 1, 1, 1}, 2, 2, layout, false));

            SushiBLAS::BLASOps(recorder()).gemm(A, B, C, GetParam().axis, Transpose::NoTrans, 2.0, -1.0);
            recording->run().value();

            expect_tensor_equal(C, stored_values({7, 9, 19, 21}, 2, 2, layout, false));
        }

        INSTANTIATE_TEST_SUITE_P(
            , Medium_GemmHandComputed,
            ::testing::ValuesIn(rows_of({DataType::Float32},
                                        {ExecutionMode::ForceSYCL, ExecutionMode::ForceReference},
                                        std::vector<Core::Transpose>{Transpose::NoTrans,
                                                                     Transpose::Trans})),
            row_name<Core::Transpose>);

        /** @brief Runs a product whose result has no element, so that its C has no storage. */
        class Medium_GemmEmpty : public BlasRowCase<BlasEngineStart, NoAxis>
        {

        };

        TEST_P(Medium_GemmEmpty, AProductWithoutElementsRecordsAndRuns)
        {
            const auto A = engine->create_tensor({0, 3}, DataType::Float32);
            const auto B = engine->create_tensor({3, 2}, DataType::Float32);
            auto C = engine->create_tensor({0, 2}, DataType::Float32);

            EXPECT_NO_THROW(SushiBLAS::BLASOps(recorder()).gemm(A, B, C));
            EXPECT_TRUE(recording->run().has_value());
        }

        INSTANTIATE_TEST_SUITE_P(
            , Medium_GemmEmpty,
            ::testing::ValuesIn(plain_rows({DataType::Float32}, {ExecutionMode::ForceSYCL,
                                                                 ExecutionMode::ForceReference})),
            row_name<NoAxis>);

        namespace
        {
            /**
             * @brief Returns the n x n matrix scale * (1 + i % row_cycle) * (1 + j % col_cycle),
             *        row by row.
             */
            [[nodiscard]] std::vector<float> cyclic_outer(int64_t n, int64_t row_cycle,
                                                          int64_t col_cycle, float scale)
            {
                std::vector<float> values(static_cast<std::size_t>(n * n));
                for (int64_t i = 0; i < n; ++i)
                    for (int64_t j = 0; j < n; ++j)
                        values[static_cast<std::size_t>(i * n + j)] =
                            scale * static_cast<float>((1 + i % row_cycle) * (1 + j % col_cycle));
                return values;
            }
        } // namespace

        /** @brief Runs a call big enough that a GPU shares its K tiles among resident workers. */
        class Medium_GemmWaveFill : public BlasRowCase<BlasEngineStart, NoAxis>
        {

        };

        TEST_P(Medium_GemmWaveFill, ACallWhoseTilesAreSharedGivesTheClosedForm)
        {
            // C(i, j) = (1 + i % 7) * (1 + j % 5) * 2047, the sum of 1 + l % 3 over 1024 terms.
            constexpr int64_t K_ORDER = 1024;
            const Layout layout = GetParam().layout;
            auto A = create_initialized_tensor<float>(
                {K_ORDER, K_ORDER},
                stored_values(cyclic_outer(K_ORDER, 7, 1, 1.0f), K_ORDER, K_ORDER, layout, false));
            auto B = create_initialized_tensor<float>(
                {K_ORDER, K_ORDER},
                stored_values(cyclic_outer(K_ORDER, 3, 5, 1.0f), K_ORDER, K_ORDER, layout, false));
            auto C = engine->create_tensor({K_ORDER, K_ORDER}, DataType::Float32);

            SushiBLAS::BLASOps(recorder()).gemm(A, B, C);
            recording->run().value();

            expect_tensor_equal(C, stored_values(cyclic_outer(K_ORDER, 7, 5, 2047.0f), K_ORDER,
                                                 K_ORDER, layout, false));
        }

        INSTANTIATE_TEST_SUITE_P(
            , Medium_GemmWaveFill,
            ::testing::ValuesIn(plain_rows({DataType::Float32}, {ExecutionMode::ForceSYCL})),
            row_name<NoAxis>);
    } // namespace Test
} // namespace SushiBLAS
