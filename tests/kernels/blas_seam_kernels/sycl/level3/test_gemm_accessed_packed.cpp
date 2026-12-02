/**************************************************************************/
/* test_gemm_accessed_packed.cpp                                          */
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
 * @file test_gemm_accessed_packed.cpp
 * @brief Tests the accessed SYCL gemm, with and without scratch, against the reference gemm.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/reference/level3/gemm.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_accessed_packed.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Runs the accessed gemm on the host CPU queue, with one scratch size at a time. */
        class Medium_SYCLGemmAccessedPacked : public HostDeviceTest,
                                              public ::testing::WithParamInterface<std::size_t>
        {

        };

        TEST_P(Medium_SYCLGemmAccessedPacked, BothPathsMatchTheReference)
        {
            // Every operand is a small integer, so both kernels compute without rounding.
            const int64_t m = 61;
            const int64_t n = 47;
            const int64_t k = 39;
            const std::vector<double> a = small_integers<double>(k * m, 1);
            const std::vector<double> b = small_integers<double>(k * n, 2);
            const SharedArray<double> device_a(queue(), a);
            const SharedArray<double> device_b(queue(), b);
            // A is stored k x m and read transposed; B is k x n, read as stored.
            const Kernels::OperandAccess a_access =
                Kernels::operand_access(Core::Layout::RowMajor, Core::Transpose::Trans, m);
            const Kernels::OperandAccess b_access =
                Kernels::operand_access(Core::Layout::RowMajor, Core::Transpose::NoTrans, n);
            const Kernels::OperandAccess c_access =
                Kernels::operand_access(Core::Layout::RowMajor, Core::Transpose::NoTrans, n);
            const std::size_t bytes = GetParam();
            SharedArray<std::byte> scratch(queue(), std::size_t{16} << 20);
            std::vector<double> c = small_integers<double>(m * n, 3);
            SharedArray<double> device_c(queue(), c);

            Kernels::SYCL::gemm_accessed<double>(
                queue(), m, n, k, 2.0, device_a.get(), a_access, 0, device_b.get(), b_access, 0,
                -1.0, device_c.get(), c_access, 0, 1, bytes ? scratch.get() : nullptr, bytes, {})
                .wait();
            Kernels::Reference::gemm_accessed<double>(m, n, k, 2.0, a.data(), a_access, b.data(),
                                                      b_access, -1.0, c.data(), c_access);

            EXPECT_EQ(device_c.values(), c);
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_SYCLGemmAccessedPacked,
                                 ::testing::Values(std::size_t{0}, std::size_t{16} << 20),
                                 [](const ::testing::TestParamInfo<std::size_t>& info)
                                 { return info.param == 0 ? "NoScratch" : "WithScratch"; });
    } // namespace Test
} // namespace SushiBLAS
