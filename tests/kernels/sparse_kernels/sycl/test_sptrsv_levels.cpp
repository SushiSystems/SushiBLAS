/**************************************************************************/
/* test_sptrsv_levels.cpp                                                 */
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
 * @file test_sptrsv_levels.cpp
 * @brief Tests SptrsvLevelSchedule and the SYCL level-set solve against the reference sptrsv.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <string>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/blas_test_oracle/blas_flags.hpp>
#include <SushiBLAS/blas_test_oracle/dense_oracle.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>
#include <SushiBLAS/sparse_fixtures/integer_csr.hpp>

#include <SushiBLAS/sparse_kernels/csr_pattern.hpp>
#include <SushiBLAS/sparse_kernels/reference/sptrsv.hpp>
#include <SushiBLAS/sparse_kernels/sycl/sptrsv_levels.hpp>

#include "support/sptrsv_flag_rows.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Builds level schedules of hand-written patterns on the host CPU queue. */
        class Medium_SYCLSptrsvLevelSchedule : public HostDeviceTest
        {

        };

        TEST_F(Medium_SYCLSptrsvLevelSchedule, ALowerBidiagonalOfFourRowsTakesFourLevels)
        {
            const std::vector<int64_t> offsets{0, 1, 3, 5, 7};
            const std::vector<int64_t> columns{0, 0, 1, 1, 2, 2, 3};
            const Kernels::CsrPattern<int64_t> pattern{4, 4, 7, 0, offsets.data(),
                                                       columns.data()};

            const Kernels::SYCL::SptrsvLevelSchedule schedule(queue(), true, pattern);

            EXPECT_EQ(schedule.level_count(), std::size_t{4});
        }

        TEST_F(Medium_SYCLSptrsvLevelSchedule, ADiagonalOfFourRowsTakesOneLevel)
        {
            const std::vector<int64_t> offsets{0, 1, 2, 3, 4};
            const std::vector<int64_t> columns{0, 1, 2, 3};
            const Kernels::CsrPattern<int64_t> pattern{4, 4, 4, 0, offsets.data(),
                                                       columns.data()};

            const Kernels::SYCL::SptrsvLevelSchedule schedule(queue(), true, pattern);

            EXPECT_EQ(schedule.level_count(), std::size_t{1});
        }

        /** @brief Runs the level-set solve on the host CPU queue over a held schedule. */
        class Medium_SYCLSptrsvLevels : public HostDeviceTest,
                                        public ::testing::WithParamInterface<SptrsvFlagRow>
        {

        };

        TEST_P(Medium_SYCLSptrsvLevels, MatchesTheReferenceOverAHeldSchedule)
        {
            const SptrsvFlagRow& row = GetParam();
            const int64_t n = 64;
            // A stored unit diagonal keeps every substitution exact in integers.
            const IntegerCsr a = integer_csr(n, n, 11, true);
            const SharedArray<int64_t> offsets(queue(), a.offsets);
            const SharedArray<int64_t> columns(queue(), a.columns);
            const SharedArray<double> values(queue(), a.values);
            const Kernels::CsrPattern<int64_t> device_pattern{n, n, a.nnz(), 0, offsets.get(),
                                                              columns.get()};
            const Kernels::CsrPattern<int64_t> host_pattern{n, n, a.nnz(), 0, a.offsets.data(),
                                                            a.columns.data()};
            SharedArray<Kernels::Accumulator<double>> work(queue(), static_cast<std::size_t>(n));
            const std::vector<double> solution = small_integers<double>(n, 10);
            std::vector<double> b = dense_matvec(triangle_of(a.dense(), n, row.upper, row.unit), n,
                                                 n, false, 1.0, solution, 0.0, solution);
            SharedArray<double> device_b(queue(), b);
            Kernels::SYCL::SptrsvLevelSchedule schedule(queue(), !row.upper, host_pattern);

            Kernels::SYCL::sptrsv_by_levels<double, int64_t>(queue(), schedule, !row.upper,
                                                             row.unit, device_pattern,
                                                             values.get(), device_b.get(),
                                                             work.get(), {})
                .wait();
            Kernels::Reference::sptrsv(uplo_of(row.upper), transpose_of(false), diag_of(row.unit),
                                       host_pattern, a.values.data(), b.data());

            EXPECT_EQ(device_b.values(), b);
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_SYCLSptrsvLevels,
                                 ::testing::ValuesIn(untransposed_sptrsv_rows()),
                                 sptrsv_flag_row_name);
    } // namespace Test
} // namespace SushiBLAS
