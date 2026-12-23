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

#include <algorithm>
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
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/tiled_launch.hpp>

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

            /// @brief The FLOAT32 Large shape.
            using Large = Kernels::GemmTile<float, Kernels::GemmTileRole::Large>;

            /// @brief The FLOAT32 Dense shape.
            using Dense = Kernels::GemmTile<float, Kernels::GemmTileRole::Dense>;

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

            /** @brief Returns `2 * A * B` of m x k and k x n FLOAT32 matrices, row-major. */
            [[nodiscard]] std::vector<float> doubled_float_product(
                const std::vector<float>& a, const Kernels::OperandAccess& a_access,
                const std::vector<float>& b, const Kernels::OperandAccess& b_access, int64_t m,
                int64_t n, int64_t k)
            {
                std::vector<float> out(static_cast<std::size_t>(m * n));
                for (int64_t r = 0; r < m; ++r)
                    for (int64_t col = 0; col < n; ++col)
                    {
                        double sum = 0.0;
                        for (int64_t p = 0; p < k; ++p)
                        {
                            const float left = a_access.at(a.data(), r, p);
                            const float right = b_access.at(b.data(), p, col);
                            sum += static_cast<double>(left) * static_cast<double>(right);
                        }
                        out[static_cast<std::size_t>(r * n + col)] = static_cast<float>(2.0 * sum);
                    }
                return out;
            }

            /** @brief Returns count patterned FLOAT32 elements drawn with salt. */
            [[nodiscard]] std::vector<float> patterned_floats(int64_t count, int64_t salt)
            {
                std::vector<float> values(static_cast<std::size_t>(count));
                for (int64_t i = 0; i < count; ++i)
                    values[static_cast<std::size_t>(i)] = static_cast<float>(pattern(i, salt));
                return values;
            }

            /** @brief Holds a FLOAT32 product whose last blocks and last K tile are cut. */
            struct RaggedProduct
            {
                int64_t m = 152; /**< Rows of C. */
                int64_t n = 136; /**< Columns of C. */
                int64_t k = 40;  /**< The summed extent. */
                std::vector<float> a = patterned_floats(m * k, 1); /**< A, its lines adjacent. */
                std::vector<float> b = patterned_floats(k * n, 3); /**< B, its lines adjacent. */
                Kernels::OperandAccess a_rows{k, 1, false};        /**< A as row-major. */
                Kernels::OperandAccess b_rows{n, 1, false};        /**< B as row-major. */
                Kernels::OperandAccess a_columns{1, m, false};     /**< A as column-major. */
                Kernels::OperandAccess b_columns{1, k, false};     /**< B as column-major. */
            };
        } // namespace

        /** @brief Runs the local-tiled GEMM on the host CPU queue. */
        class Medium_GemmLocalTiled : public HostDeviceTest
        {
            protected:
                /**
                 * @brief Returns `2 * A * B` of m x k and k x n FLOAT32 matrices, row-major,
                 *        through a shape at a sub-group width, or an empty vector when the device
                 *        cannot run it.
                 */
                template<typename Shape, int Lanes = Kernels::SYCL::Detail::K_DEVICE_LANES>
                std::vector<float> float_product(const std::vector<float>& a,
                                                 const Kernels::OperandAccess& a_access,
                                                 const std::vector<float>& b,
                                                 const Kernels::OperandAccess& b_access, int64_t m,
                                                 int64_t n, int64_t k)
                {
                    using Store = Kernels::SYCL::Detail::GemmStore<float,
                                                                   Kernels::GemmIdentityEpilogue>;
                    if (!Kernels::SYCL::Detail::hosts_double_tile<Shape>(
                            Device::profile_for(queue())) ||
                        !runs_lanes(Lanes))
                        return {};

                    float* da = sycl::malloc_shared<float>(a.size(), queue());
                    float* db = sycl::malloc_shared<float>(b.size(), queue());
                    float* dc = sycl::malloc_shared<float>(static_cast<std::size_t>(m * n),
                                                           queue());
                    queue().memcpy(da, a.data(), a.size() * sizeof(float)).wait();
                    queue().memcpy(db, b.data(), b.size() * sizeof(float)).wait();

                    Kernels::SYCL::Detail::gemm_local_tiled_at<Lanes, float, Shape>(
                        queue(), m, n, k, da, a_access, 0, db, b_access, 0, dc, 0, 1, {},
                        Store(2.0f, 0.0f, Kernels::OperandAccess{n, 1, false},
                              Kernels::GemmIdentityEpilogue{}),
                        Kernels::SYCL::Detail::DepthSlices{}).wait();

                    const std::vector<float> got(dc, dc + m * n);
                    sycl::free(da, queue());
                    sycl::free(db, queue());
                    sycl::free(dc, queue());
                    return got;
                }

                /** @brief Returns whether the CPU device runs sub-groups of a pinned width. */
                static bool runs_lanes(int lanes)
                {
                    const std::vector<std::size_t> widths =
                        queue().get_device().get_info<sycl::info::device::sub_group_sizes>();
                    return lanes == Kernels::SYCL::Detail::K_DEVICE_LANES ||
                           std::find(widths.begin(), widths.end(),
                                     static_cast<std::size_t>(lanes)) != widths.end();
                }
        };

        TEST_F(Medium_GemmLocalTiled, AFloatProductWhoseRowsHoldPairsIsTheHandSummedOne)
        {
            // 46 and 22 columns are even but no multiple of 4: both operands load pairs.
            const std::vector<float> a = patterned_floats(70 * 22, 1);
            const std::vector<float> b = patterned_floats(22 * 46, 3);
            const Kernels::OperandAccess a_rows{22, 1, false};
            const Kernels::OperandAccess b_rows{46, 1, false};
            const std::vector<float> got = float_product<Large>(a, a_rows, b, b_rows, 70, 46, 22);
            if (got.empty())
                GTEST_SKIP() << "the CPU device cannot host the Large work-group";

            EXPECT_EQ(got, doubled_float_product(a, a_rows, b, b_rows, 70, 46, 22));
        }

        TEST_F(Medium_GemmLocalTiled, AFloatProductWhoseRowsAreOddIsTheHandSummedOne)
        {
            // 45 and 23 columns are odd: both operands load single floats.
            const std::vector<float> a = patterned_floats(70 * 23, 1);
            const std::vector<float> b = patterned_floats(23 * 45, 3);
            const Kernels::OperandAccess a_rows{23, 1, false};
            const Kernels::OperandAccess b_rows{45, 1, false};
            const std::vector<float> got = float_product<Large>(a, a_rows, b, b_rows, 70, 45, 23);
            if (got.empty())
                GTEST_SKIP() << "the CPU device cannot host the Large work-group";

            EXPECT_EQ(got, doubled_float_product(a, a_rows, b, b_rows, 70, 45, 23));
        }

        TEST_F(Medium_GemmLocalTiled, AColumnMajorProductOfTheLargeShapeIsTheHandSummedOne)
        {
            const RaggedProduct p;
            const std::vector<float> got =
                float_product<Large>(p.a, p.a_columns, p.b, p.b_columns, p.m, p.n, p.k);
            if (got.empty())
                GTEST_SKIP() << "the CPU device cannot host the Large work-group";

            EXPECT_EQ(got,
                      doubled_float_product(p.a, p.a_columns, p.b, p.b_columns, p.m, p.n, p.k));
        }

        TEST_F(Medium_GemmLocalTiled, AProductOfTheTallShapeIsTheHandSummedOne)
        {
            using Tall = Kernels::GemmTile<float, Kernels::GemmTileRole::DenseTall>;
            const RaggedProduct p;
            const std::vector<float> got =
                float_product<Tall>(p.a, p.a_columns, p.b, p.b_rows, p.m, p.n, p.k);
            if (got.empty())
                GTEST_SKIP() << "the CPU device cannot host the DenseTall work-group";

            EXPECT_EQ(got, doubled_float_product(p.a, p.a_columns, p.b, p.b_rows, p.m, p.n, p.k));
        }

        TEST_F(Medium_GemmLocalTiled, AProductOfTheWideShapeIsTheHandSummedOne)
        {
            using Wide = Kernels::GemmTile<float, Kernels::GemmTileRole::DenseWide>;
            const RaggedProduct p;
            const std::vector<float> got =
                float_product<Wide>(p.a, p.a_rows, p.b, p.b_columns, p.m, p.n, p.k);
            if (got.empty())
                GTEST_SKIP() << "the CPU device cannot host the DenseWide work-group";

            EXPECT_EQ(got, doubled_float_product(p.a, p.a_rows, p.b, p.b_columns, p.m, p.n, p.k));
        }

        TEST_F(Medium_GemmLocalTiled, ATilePinnedToSixteenLanesIsTheHandSummedOne)
        {
            const RaggedProduct p;
            const std::vector<float> got =
                float_product<Dense, Kernels::SYCL::Detail::K_INTEL_TILE_LANES>(
                    p.a, p.a_rows, p.b, p.b_rows, p.m, p.n, p.k);
            if (got.empty())
                GTEST_SKIP() << "the CPU device cannot run the Dense work-group at 16 lanes";

            EXPECT_EQ(got, doubled_float_product(p.a, p.a_rows, p.b, p.b_rows, p.m, p.n, p.k));
        }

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
