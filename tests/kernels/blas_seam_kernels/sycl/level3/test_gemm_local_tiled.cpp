/**************************************************************************/
/* test_gemm_local_tiled.cpp                                              */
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
 * @file test_gemm_local_tiled.cpp
 * @brief Tests the GEMM kernel that tiles its operands through local memory, on the host CPU queue.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_local_tiled.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief Rows of C: one whole 64-row tile and an edge.
            constexpr int64_t K_M = 70;

            /// @brief Columns of C: an edge tile alone.
            constexpr int64_t K_N = 45;

            /// @brief The summed extent: a whole K tile and an edge.
            constexpr int64_t K_K = 23;

            /** @brief Returns a small integer, so every sum below is exact in double. */
            [[nodiscard]] double pattern(int64_t i, int64_t salt)
            {
                return static_cast<double>((i * 7 + salt) % 5 - 2);
            }

            /** @brief Returns count patterned elements drawn with salt. */
            [[nodiscard]] std::vector<double> patterned(int64_t count, int64_t salt)
            {
                std::vector<double> values(static_cast<std::size_t>(count));
                for (int64_t i = 0; i < count; ++i)
                    values[static_cast<std::size_t>(i)] = pattern(i, salt);
                return values;
            }

            /** @brief Returns `2 * A * B` of row-major matrices by a triple loop. */
            [[nodiscard]] std::vector<double> doubled_product(const std::vector<double>& a,
                                                              const std::vector<double>& b)
            {
                std::vector<double> out(static_cast<std::size_t>(K_M * K_N));
                for (int64_t r = 0; r < K_M; ++r)
                    for (int64_t col = 0; col < K_N; ++col)
                    {
                        double sum = 0.0;
                        for (int64_t p = 0; p < K_K; ++p)
                            sum += a[static_cast<std::size_t>(r * K_K + p)] *
                                   b[static_cast<std::size_t>(p * K_N + col)];
                        out[static_cast<std::size_t>(r * K_N + col)] = 2.0 * sum;
                    }
                return out;
            }
        } // namespace

        /** @brief Runs the local-tiled GEMM on the host CPU queue. */
        class Medium_GemmLocalTiled : public HostDeviceTest
        {

        };

        TEST_F(Medium_GemmLocalTiled, ARaggedRowMajorProductOfTheBalancedShapeIsTheHandSummedOne)
        {
            using Balanced = Kernels::GemmTile<double, Kernels::GemmTileRole::Balanced>;
            if (!Device::hosts_local_tile(Device::profile_for(queue()),
                                          {Balanced::local_mem_bytes(),
                                           static_cast<std::size_t>(Balanced::K_WG_ITEMS)}))
            {
                GTEST_SKIP() << "the CPU device cannot host the "
                             << Kernels::to_string(Kernels::GemmTileRole::Balanced)
                             << " work-group";
            }

            const std::vector<double> a = patterned(K_M * K_K, 1);
            const std::vector<double> b = patterned(K_K * K_N, 3);
            const std::vector<double> want = doubled_product(a, b);

            double* da = sycl::malloc_shared<double>(a.size(), queue());
            double* db = sycl::malloc_shared<double>(b.size(), queue());
            double* dc = sycl::malloc_shared<double>(want.size(), queue());
            queue().memcpy(da, a.data(), a.size() * sizeof(double)).wait();
            queue().memcpy(db, b.data(), b.size() * sizeof(double)).wait();

            Kernels::SYCL::Detail::gemm_local_tiled<double, Balanced>(
                queue(), K_M, K_N, K_K, 2.0, da, Kernels::OperandAccess{K_K, 1, false}, 0, db,
                Kernels::OperandAccess{K_N, 1, false}, 0, 0.0, dc,
                Kernels::OperandAccess{K_N, 1, false}, 0, 1, {},
                Kernels::GemmIdentityEpilogue{}).wait();

            const std::vector<double> got(dc, dc + want.size());
            sycl::free(da, queue());
            sycl::free(db, queue());
            sycl::free(dc, queue());
            EXPECT_EQ(got, want);
        }
    } // namespace Test
} // namespace SushiBLAS
