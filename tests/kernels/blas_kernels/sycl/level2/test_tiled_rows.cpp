/**************************************************************************/
/* test_tiled_rows.cpp                                                    */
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
 * @file test_tiled_rows.cpp
 * @brief Tests that TiledRows folds every row of a dense, band, packed or triangular brick to its sum, over partial blocks and partial slices, in a fixed order, and stores each row once.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/blas_seam_kernels/band_access.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/packed_access.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>

#include <SushiBLAS/blas_kernels/band_brick.hpp>
#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/overwrite_store.hpp>
#include <SushiBLAS/blas_kernels/packed_brick.hpp>
#include <SushiBLAS/blas_kernels/row_span.hpp>
#include <SushiBLAS/blas_kernels/triangle_window.hpp>
#include <SushiBLAS/blas_kernels/unit_diagonal.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/row_product.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/tiled_rows.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::SYCL::Detail::TiledRows;

            /// @brief Holds the lower and upper off-diagonals of the band brick the tests read.
            constexpr int64_t K_LOWER = 2;

            /// @brief Holds the upper off-diagonals of the band brick the tests read.
            constexpr int64_t K_UPPER = 3;

            /// @brief Returns each row's sum of brick(row, k) * x(k) over its window, on the host.
            template<typename Brick>
            [[nodiscard]] std::vector<double> host_products(const Brick& brick,
                                                            const std::vector<double>& a,
                                                            const std::vector<double>& x,
                                                            int64_t n)
            {
                std::vector<double> sums(static_cast<std::size_t>(n), 0.0);
                for (int64_t row = 0; row < n; ++row)
                {
                    const auto span = brick.window(row, n);
                    for (int64_t k = span.first; k < span.last(); ++k)
                        sums[static_cast<std::size_t>(row)] +=
                            brick.at(a.data(), row, k) * x[static_cast<std::size_t>(k)];
                }
                return sums;
            }

            /// @brief Stores a row's sum at y(row) and counts the calls per row.
            struct CountingStore
            {
                int* hits; /**< Calls per row. */

                /// @brief Writes the sum of a row and counts the call.
                void operator()(double* y, int64_t row, int64_t, double sum) const
                {
                    y[row] = sum;
                    hits[row] += 1;
                }
            };

            /// @brief Returns terms of both signs and of magnitudes 1e7 and below 1.3, in which every order of the sum gives other bits.
            [[nodiscard]] std::vector<float> ill_conditioned(std::size_t count)
            {
                std::vector<float> values(count);
                for (std::size_t i = 0; i < count; ++i)
                {
                    const float magnitude =
                        (i % 7 == 0) ? 1.0e7f : 0.1f * static_cast<float>(i % 13);
                    values[i] = (i % 2 == 0) ? magnitude : -magnitude;
                }
                return values;
            }

            /// @brief Names a row after its order.
            std::string order_name(const ::testing::TestParamInfo<int64_t>& info)
            {
                return "Order" + std::to_string(static_cast<std::size_t>(info.param));
            }
        } // namespace

        /// @brief Runs TiledRows on the host CPU queue, one order at a time.
        class Medium_TiledRows : public HostDeviceTest, public ::testing::WithParamInterface<int64_t>
        {
            protected:
                /**
                 * @brief Checks that the planned TiledRows and a fixed one of 16 lanes and 4
                 *        slices fold every row of brick to the host's sum.
                 */
                template<typename Brick>
                void expect_rows_match_the_host(const Brick& brick, std::size_t stored)
                {
                    const int64_t n = GetParam();
                    const std::vector<double> a = small_integers<double>(stored, 1);
                    const std::vector<double> x = small_integers<double>(n, 2);
                    const SharedArray<double> device_a(queue(), a);
                    const SharedArray<double> device_x(queue(), x);
                    SharedArray<double> planned(queue(), static_cast<std::size_t>(n));
                    SharedArray<double> fixed(queue(), static_cast<std::size_t>(n));
                    const Kernels::OverwriteStore<double> store{Kernels::OperandAccess{1, 0, false}};
                    const TiledRows plan = Kernels::SYCL::Detail::tiled_rows_for(
                        Device::profile_for(queue()), n, n, sizeof(double));
                    const TiledRows fixed_shape{16, 4};

                    queue().submit([&](sycl::handler& h)
                    {
                        Kernels::SYCL::Detail::row_product<double>(h, plan, n, n, brick,
                                                                   device_a.get(), device_x.get(),
                                                                   1, store, planned.get());
                    }).wait();
                    queue().submit([&](sycl::handler& h)
                    {
                        Kernels::SYCL::Detail::row_product<double>(h, fixed_shape, n, n, brick,
                                                                   device_a.get(), device_x.get(),
                                                                   1, store, fixed.get());
                    }).wait();

                    const std::vector<double> expected = host_products(brick, a, x, n);
                    EXPECT_EQ(planned.values(), expected);
                    EXPECT_EQ(fixed.values(), expected);
                }
        };

        TEST_P(Medium_TiledRows, FoldsEveryRowOfAColumnMajorDenseBrick)
        {
            const int64_t n = GetParam();
            expect_rows_match_the_host(Kernels::DenseBrick{Kernels::OperandAccess{1, n, false}},
                                       static_cast<std::size_t>(n * n));
        }

        TEST_P(Medium_TiledRows, FoldsEveryRowOfARowMajorDenseBrick)
        {
            const int64_t n = GetParam();
            expect_rows_match_the_host(Kernels::DenseBrick{Kernels::OperandAccess{n, 1, false}},
                                       static_cast<std::size_t>(n * n));
        }

        TEST_P(Medium_TiledRows, FoldsEveryRowOfABandBrick)
        {
            const int64_t n = GetParam();
            const int64_t ld = K_LOWER + K_UPPER + 1;
            expect_rows_match_the_host(
                Kernels::BandBrick{Kernels::band_access(Core::Layout::ColumnMajor,
                                                        Core::Transpose::NoTrans, K_LOWER,
                                                        K_UPPER, ld)},
                static_cast<std::size_t>(n * ld));
        }

        TEST_P(Medium_TiledRows, FoldsEveryRowOfAPackedBrick)
        {
            const int64_t n = GetParam();
            expect_rows_match_the_host(
                Kernels::PackedBrick{Kernels::packed_access(Core::Layout::ColumnMajor,
                                                            Core::Uplo::Upper,
                                                            Core::Transpose::NoTrans, n)},
                static_cast<std::size_t>(n * (n + 1) / 2));
        }

        TEST_P(Medium_TiledRows, FoldsEveryRowOfAUnitLowerTriangle)
        {
            const int64_t n = GetParam();
            using Unit = Kernels::UnitDiagonal<Kernels::DenseBrick>;
            expect_rows_match_the_host(
                Kernels::TriangleWindow<Unit>{
                    Unit{Kernels::DenseBrick{Kernels::OperandAccess{1, n, false}}}, false},
                static_cast<std::size_t>(n * n));
        }

        TEST_P(Medium_TiledRows, TwoRunsGiveTheSameBitsOnTermsThatRoundingMakesOrderDependent)
        {
            const int64_t n = GetParam();
            const SharedArray<float> device_a(
                queue(), std::vector<float>(static_cast<std::size_t>(n * n), 1.0f));
            const SharedArray<float> device_x(queue(), ill_conditioned(static_cast<std::size_t>(n)));
            SharedArray<float> first(queue(), static_cast<std::size_t>(n));
            SharedArray<float> second(queue(), static_cast<std::size_t>(n));
            const Kernels::DenseBrick brick{Kernels::OperandAccess{1, n, false}};
            const Kernels::OverwriteStore<float> store{Kernels::OperandAccess{1, 0, false}};
            const TiledRows shape{16, 4};

            queue().submit([&](sycl::handler& h)
            {
                Kernels::SYCL::Detail::row_product<float>(h, shape, n, n, brick, device_a.get(),
                                                          device_x.get(), 1, store, first.get());
            }).wait();
            queue().submit([&](sycl::handler& h)
            {
                Kernels::SYCL::Detail::row_product<float>(h, shape, n, n, brick, device_a.get(),
                                                          device_x.get(), 1, store, second.get());
            }).wait();

            EXPECT_EQ(first.values(), second.values());
        }

        INSTANTIATE_TEST_SUITE_P(Orders, Medium_TiledRows,
                                 ::testing::Values(int64_t{1}, int64_t{31}, int64_t{33},
                                                   int64_t{127}, int64_t{129}),
                                 order_name);

        /// @brief Runs TiledRows on the host CPU queue.
        class Medium_TiledRowsStore : public HostDeviceTest
        {

        };

        TEST_F(Medium_TiledRowsStore, EachLiveRowIsStoredOnceAndNoRowPastTheEnd)
        {
            const int64_t n = 21;
            const SharedArray<double> device_a(
                queue(), std::vector<double>(static_cast<std::size_t>(n * n), 1.0));
            const SharedArray<double> device_x(queue(),
                                               std::vector<double>(static_cast<std::size_t>(n), 1.0));
            SharedArray<double> device_y(queue(), static_cast<std::size_t>(n));
            SharedArray<int> hits(queue(), std::vector<int>(static_cast<std::size_t>(n + 11), 0));
            const Kernels::DenseBrick brick{Kernels::OperandAccess{1, n, false}};
            const CountingStore store{hits.get()};
            const TiledRows shape{16, 4};

            queue().submit([&](sycl::handler& h)
            {
                Kernels::SYCL::Detail::row_product<double>(h, shape, n, n, brick, device_a.get(),
                                                           device_x.get(), 1, store,
                                                           device_y.get());
            }).wait();

            std::vector<int> expected(static_cast<std::size_t>(n), 1);
            expected.resize(static_cast<std::size_t>(n + 11), 0);
            EXPECT_EQ(hits.values(), expected);
            EXPECT_EQ(device_y.values(), std::vector<double>(static_cast<std::size_t>(n), 21.0));
        }
    } // namespace Test
} // namespace SushiBLAS
