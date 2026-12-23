/**************************************************************************/
/* test_sptrsv_by_columns.cpp                                             */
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
 * @file test_sptrsv_by_columns.cpp
 * @brief Tests that the transposed sparse solve over a column view gives the serial solve's bits.
 * @author Mustafa Garip
 */

#include <complex>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/blas_test_oracle/blas_flags.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>
#include <SushiBLAS/sparse_fixtures/integer_csr.hpp>

#include <SushiBLAS/sparse_kernels/csr_pattern.hpp>
#include <SushiBLAS/sparse_kernels/sycl/csc_view.hpp>
#include <SushiBLAS/sparse_kernels/sycl/sptrsv.hpp>
#include <SushiBLAS/sparse_kernels/sycl/sptrsv_by_columns.hpp>
#include <SushiBLAS/sparse_kernels/sycl/sptrsv_sweep.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief Holds the order of the solved systems: three windows, the last one partial.
            constexpr int64_t K_ORDER = 80;

            /** @brief Returns @p value as a fraction no binary format holds. */
            [[nodiscard]] float fraction(double value, float)
            {
                return static_cast<float>(value) * 0.013F + 0.007F;
            }

            /** @brief Returns a complex value whose parts are such fractions. */
            [[nodiscard]] std::complex<float> fraction(double value, std::complex<float>)
            {
                return {fraction(value, 0.0F), fraction(1.0 - value, 0.0F)};
            }

            /** @brief Returns the stored values as fractions, a diagonal one near three. */
            template<typename T>
            [[nodiscard]] std::vector<T> fractional_values(const IntegerCsr& a)
            {
                std::vector<T> values;
                for (int64_t i = 0; i < a.rows; ++i)
                    for (int64_t e = a.offsets[static_cast<std::size_t>(i)];
                         e < a.offsets[static_cast<std::size_t>(i + 1)]; ++e)
                    {
                        const auto entry = static_cast<std::size_t>(e);
                        values.push_back(fraction(a.values[entry], T{}) +
                                         (a.columns[entry] == i ? T(3) : T(0)));
                    }
                return values;
            }
        } // namespace

        /** @brief Solves one triangle and diagonal transposed on the host CPU queue. */
        class Medium_SYCLSptrsvByColumns
            : public HostDeviceTest,
              public ::testing::WithParamInterface<std::tuple<bool, bool>>
        {
            protected:
                /** @brief Compares the column sweep of op(A) with the one-item solve. */
                template<typename T>
                void expect_serial_bits(Core::Transpose trans)
                {
                    const IntegerCsr a = integer_csr(K_ORDER, K_ORDER, 7, true);
                    const SharedArray<int64_t> offsets(queue(), a.offsets);
                    const SharedArray<int64_t> columns(queue(), a.columns);
                    const SharedArray<T> values(queue(), fractional_values<T>(a));
                    const Kernels::CsrPattern<int64_t> pattern{
                        K_ORDER, K_ORDER, a.nnz(), 0, offsets.get(), columns.get()};
                    const std::vector<T> b =
                        small_integers<T>(static_cast<std::size_t>(K_ORDER), 9);
                    SharedArray<T> serial(queue(), b);
                    SharedArray<T> swept(queue(), b);
                    const Kernels::SYCL::CscViewLayout layout =
                        Kernels::SYCL::csc_view_layout<T>(K_ORDER, K_ORDER, a.nnz());
                    SharedArray<std::uint64_t> scratch(queue(), layout.bytes / 8 + 2);
                    const Kernels::SYCL::SptrsvSweepPlan plan{
                        32, static_cast<std::size_t>(32 * 33 + 64) * sizeof(T)};
                    const Core::Uplo uplo = uplo_of(std::get<0>(GetParam()));
                    const Core::Diag diag = diag_of(std::get<1>(GetParam()));

                    Kernels::SYCL::sptrsv<T, int64_t>(queue(), uplo, trans, diag, pattern,
                                                      values.get(), serial.get(), nullptr, {})
                        .wait();
                    Kernels::SYCL::sptrsv_by_columns<T, int64_t>(
                        queue(), plan, uplo, trans, diag, pattern, values.get(), swept.get(),
                        nullptr, scratch.get(), layout, {})
                        .wait();

                    EXPECT_EQ(swept.values(), serial.values());
                }
        };

        /// @brief Tests that the transposed solve has the bits of the one-item solve.
        TEST_P(Medium_SYCLSptrsvByColumns, ATransposedSolveHasTheSerialBits)
        {
            expect_serial_bits<float>(Core::Transpose::Trans);
        }

        /// @brief Tests that the conjugate-transposed solve has the bits of the one-item solve.
        TEST_P(Medium_SYCLSptrsvByColumns, AConjugateTransposedSolveHasTheSerialBits)
        {
            expect_serial_bits<std::complex<float>>(Core::Transpose::ConjTrans);
        }

        INSTANTIATE_TEST_SUITE_P(TrianglesAndDiagonals, Medium_SYCLSptrsvByColumns,
                                 ::testing::Combine(::testing::Bool(), ::testing::Bool()));
    } // namespace Test
} // namespace SushiBLAS
