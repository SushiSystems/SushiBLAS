/**************************************************************************/
/* test_sptrsv_sweep.cpp                                                  */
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
 * @file test_sptrsv_sweep.cpp
 * @brief Tests plan_sptrsv_sweep and the SYCL window sweep against the reference sptrsv.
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
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/blas_test_oracle/blas_flags.hpp>
#include <SushiBLAS/blas_test_oracle/dense_oracle.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>
#include <SushiBLAS/sparse_fixtures/integer_csr.hpp>

#include <SushiBLAS/sparse_kernels/csr_pattern.hpp>
#include <SushiBLAS/sparse_kernels/reference/sptrsv.hpp>
#include <SushiBLAS/sparse_kernels/sycl/csr_solve_rows.hpp>
#include <SushiBLAS/sparse_kernels/sycl/sptrsv_sweep.hpp>

#include "support/sptrsv_flag_rows.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns a GPU profile of 32-lane sub-groups and @p local_bytes a group. */
            Device::Profile thirty_two_lane_gpu(std::size_t local_bytes)
            {
                Device::Profile p;
                p.is_cpu = false;
                p.sub_group_size = 32;
                p.max_work_group_size = 1024;
                p.local_mem_bytes = local_bytes;
                return p;
            }

        } // namespace

        /** @brief Plans the window sweep for a profile built in the test. */
        class Small_SptrsvSweepPlan : public ::testing::Test
        {

        };

        TEST_F(Small_SptrsvSweepPlan, AGpuOfThirtyTwoLanesSweepsWindowsOfThirtyTwoRows)
        {
            const Kernels::SYCL::SptrsvSweepPlan plan =
                Kernels::SYCL::plan_sptrsv_sweep(thirty_two_lane_gpu(48 * 1024), 4096, 8);

            EXPECT_EQ(plan.rows, 32);
        }

        TEST_F(Small_SptrsvSweepPlan, AWindowOfThirtyTwoRowsHoldsItsTermsAndTwoRowsOfValues)
        {
            const Kernels::SYCL::SptrsvSweepPlan plan =
                Kernels::SYCL::plan_sptrsv_sweep(thirty_two_lane_gpu(48 * 1024), 4096, 8);

            EXPECT_EQ(plan.local_bytes, std::size_t{(32 * 33 + 32) * 8});
        }

        TEST_F(Small_SptrsvSweepPlan, ACpuRunsNoSweep)
        {
            Device::Profile cpu = thirty_two_lane_gpu(48 * 1024);
            cpu.is_cpu = true;

            EXPECT_FALSE(Kernels::SYCL::plan_sptrsv_sweep(cpu, 4096, 8).runs());
        }

        TEST_F(Small_SptrsvSweepPlan, AWindowPastTheLocalMemoryRunsNoSweep)
        {
            const Device::Profile small = thirty_two_lane_gpu((32 * 33 + 32) * 8 - 1);

            EXPECT_FALSE(Kernels::SYCL::plan_sptrsv_sweep(small, 4096, 8).runs());
        }

        /** @brief Runs the window sweep on the host CPU queue under a plan of 32-row windows. */
        class Medium_SYCLSptrsvSweep : public HostDeviceTest,
                                       public ::testing::WithParamInterface<SptrsvFlagRow>
        {

        };

        TEST_P(Medium_SYCLSptrsvSweep, MatchesTheReferenceAcrossThreeWindows)
        {
            const SptrsvFlagRow& row = GetParam();
            const int64_t n = 80;
            // A stored unit diagonal keeps every substitution exact in integers.
            const IntegerCsr a = integer_csr(n, n, 7, true);
            const SharedArray<int64_t> offsets(queue(), a.offsets);
            const SharedArray<int64_t> columns(queue(), a.columns);
            const SharedArray<double> values(queue(), a.values);
            const Kernels::CsrPattern<int64_t> device_pattern{n, n, a.nnz(), 0, offsets.get(),
                                                              columns.get()};
            const Kernels::CsrPattern<int64_t> host_pattern{n, n, a.nnz(), 0, a.offsets.data(),
                                                            a.columns.data()};
            SharedArray<Kernels::Accumulator<double>> work(queue(), static_cast<std::size_t>(n));
            const std::vector<double> solution = small_integers<double>(n, 9);
            std::vector<double> b = dense_matvec(triangle_of(a.dense(), n, row.upper, row.unit), n,
                                                 n, false, 1.0, solution, 0.0, solution);
            SharedArray<double> device_b(queue(), b);
            const Kernels::SYCL::SptrsvSweepPlan plan{
                32, static_cast<std::size_t>(32 * 33 + 64) * sizeof(double)};

            Kernels::SYCL::sweep_sptrsv<double>(
                queue(), plan, !row.upper, row.unit,
                Kernels::SYCL::CsrSolveRows<double, int64_t>{device_pattern, values.get()},
                device_b.get(), work.get(), {})
                .wait();
            Kernels::Reference::sptrsv(uplo_of(row.upper), transpose_of(false), diag_of(row.unit),
                                       host_pattern, a.values.data(), b.data());

            EXPECT_EQ(device_b.values(), b);
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_SYCLSptrsvSweep,
                                 ::testing::ValuesIn(untransposed_sptrsv_rows()),
                                 sptrsv_flag_row_name);
    } // namespace Test
} // namespace SushiBLAS
