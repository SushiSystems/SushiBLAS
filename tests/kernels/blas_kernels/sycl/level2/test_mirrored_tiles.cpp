/**************************************************************************/
/* test_mirrored_tiles.cpp                                                */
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
 * @file test_mirrored_tiles.cpp
 * @brief Tests that the tile-once symv, hemv, spmv and sbmv match the reference for every layout and triangle over partial tiles and bands narrower and wider than a tile, repeat their bits, and size their workspace by the widest window.
 * @author Mustafa Garip
 */

#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/blas_test_oracle/blas_flags.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>

#include <SushiBLAS/blas_kernels/matrix_vector_index.hpp>
#include <SushiBLAS/blas_kernels/reference/level2/sbmv.hpp>
#include <SushiBLAS/blas_kernels/reference/level2/spmv.hpp>
#include <SushiBLAS/blas_kernels/reference/level2/symv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/mirrored_tiles.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/sbmv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/spmv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/symv.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief Holds a layout, a triangle and an order.
            using Row = std::tuple<bool, bool, int64_t>;

            /// @brief Holds the off-diagonals of a band narrower than one tile.
            constexpr int64_t K_BAND = 4;

            /// @brief Holds the off-diagonals of a band whose rows span several tiles.
            constexpr int64_t K_WIDE_BAND = 40;

            /// @brief Names a row after its layout, its triangle and its order.
            std::string row_name(const ::testing::TestParamInfo<Row>& info)
            {
                return layout_uplo_label(std::get<0>(info.param), std::get<1>(info.param)) +
                       "Order" + std::to_string(static_cast<std::size_t>(std::get<2>(info.param)));
            }

            /// @brief Returns terms of both signs and of magnitudes 1e7 and below 1.1, in which every order of the sum gives other bits.
            [[nodiscard]] std::vector<float> ill_conditioned(std::size_t count)
            {
                std::vector<float> values(count);
                for (std::size_t i = 0; i < count; ++i)
                    values[i] = (i % 3 == 0) ? 1.0e7f : -0.1f * static_cast<float>(i % 11);
                return values;
            }

            /// @brief Returns the workspace elements the tile-once product of order n takes.
            template<typename T>
            [[nodiscard]] std::size_t workspace_of(int64_t n, int64_t longest_row)
            {
                return static_cast<std::size_t>(
                    Kernels::SYCL::mirrored_product_workspace<T>(n, longest_row));
            }
        } // namespace

        /// @brief Runs the tile-once products on the host CPU queue, one layout, triangle and order at a time.
        class Medium_MirroredTiles : public HostDeviceTest, public ::testing::WithParamInterface<Row>
        {
            protected:
                /// @brief Returns the layout of the row.
                [[nodiscard]] static Core::Layout layout()
                {
                    return layout_of(std::get<0>(GetParam()));
                }

                /// @brief Returns the triangle of the row.
                [[nodiscard]] static Core::Uplo uplo()
                {
                    return uplo_of(std::get<1>(GetParam()));
                }

                /// @brief Returns the order of the row.
                [[nodiscard]] static int64_t order()
                {
                    return std::get<2>(GetParam());
                }

                /// @brief Checks the tile-once sbmv of a band of k off-diagonals against the reference.
                void expect_sbmv_matches_the_reference(int64_t k)
                {
                    const int64_t n = order();
                    const int64_t ld = k + 1;
                    const std::vector<double> band = small_integers<double>(n * ld, 1);
                    const std::vector<double> x = small_integers<double>(n, 2);
                    std::vector<double> y = small_integers<double>(n, 3);
                    const SharedArray<double> device_band(queue(), band);
                    const SharedArray<double> device_x(queue(), x);
                    SharedArray<double> device_y(queue(), y);
                    SharedArray<double> workspace(
                        queue(), workspace_of<double>(n, Kernels::Indexing::band_row_length(n, k, k)));

                    Kernels::SYCL::sbmv(queue(), layout(), uplo(), n, k, -1.0, device_band.get(),
                                        ld, device_x.get(), 1, 2.0, device_y.get(), 1,
                                        workspace.get(), {})
                        .wait();
                    Kernels::Reference::sbmv(layout(), uplo(), n, k, -1.0, band.data(), ld,
                                             x.data(), 1, 2.0, y.data(), 1);

                    EXPECT_EQ(device_y.values(), y);
                }
        };

        TEST_P(Medium_MirroredTiles, SymvMatchesTheReference)
        {
            const int64_t n = order();
            const std::vector<double> a = small_integers<double>(n * n, 1);
            const std::vector<double> x = small_integers<double>(2 * n, 2);
            std::vector<double> y = small_integers<double>(n, 3);
            const SharedArray<double> device_a(queue(), a);
            const SharedArray<double> device_x(queue(), x);
            SharedArray<double> device_y(queue(), y);
            SharedArray<double> workspace(queue(), workspace_of<double>(n, n));

            Kernels::SYCL::symv(queue(), layout(), uplo(), n, 2.0, device_a.get(), n,
                                device_x.get(), 2, -1.0, device_y.get(), 1, workspace.get(), {})
                .wait();
            Kernels::Reference::symv(layout(), uplo(), n, 2.0, a.data(), n, x.data(), 2, -1.0,
                                     y.data(), 1);

            EXPECT_EQ(device_y.values(), y);
        }

        TEST_P(Medium_MirroredTiles, HemvMatchesTheReference)
        {
            using Complex = std::complex<double>;
            const int64_t n = order();
            const std::vector<Complex> a = gaussian_integers<double>(n * n, 1);
            const std::vector<Complex> x = gaussian_integers<double>(n, 2);
            std::vector<Complex> y = gaussian_integers<double>(n, 3);
            const SharedArray<Complex> device_a(queue(), a);
            const SharedArray<Complex> device_x(queue(), x);
            SharedArray<Complex> device_y(queue(), y);
            SharedArray<Complex> workspace(queue(), workspace_of<Complex>(n, n));

            Kernels::SYCL::symv<Complex, Kernels::Conjugated>(
                queue(), layout(), uplo(), n, Complex(1, 2), device_a.get(), n, device_x.get(), 1,
                Complex(-1, 1), device_y.get(), 1, workspace.get(), {})
                .wait();
            Kernels::Reference::symv<Complex, Kernels::Conjugated>(
                layout(), uplo(), n, Complex(1, 2), a.data(), n, x.data(), 1, Complex(-1, 1),
                y.data(), 1);

            EXPECT_EQ(device_y.values(), y);
        }

        TEST_P(Medium_MirroredTiles, SpmvMatchesTheReference)
        {
            const int64_t n = order();
            const std::vector<double> ap = small_integers<double>(n * (n + 1) / 2, 1);
            const std::vector<double> x = small_integers<double>(n, 2);
            std::vector<double> y = small_integers<double>(2 * n, 3);
            const SharedArray<double> device_ap(queue(), ap);
            const SharedArray<double> device_x(queue(), x);
            SharedArray<double> device_y(queue(), y);
            SharedArray<double> workspace(queue(), workspace_of<double>(n, n));

            Kernels::SYCL::spmv(queue(), layout(), uplo(), n, 3.0, device_ap.get(), device_x.get(),
                                1, 2.0, device_y.get(), 2, workspace.get(), {})
                .wait();
            Kernels::Reference::spmv(layout(), uplo(), n, 3.0, ap.data(), x.data(), 1, 2.0,
                                     y.data(), 2);

            EXPECT_EQ(device_y.values(), y);
        }

        TEST_P(Medium_MirroredTiles, SbmvOfABandNarrowerThanATileMatchesTheReference)
        {
            expect_sbmv_matches_the_reference(K_BAND);
        }

        TEST_P(Medium_MirroredTiles, SbmvOfABandSpanningSeveralTilesMatchesTheReference)
        {
            expect_sbmv_matches_the_reference(K_WIDE_BAND);
        }
        TEST_P(Medium_MirroredTiles, TwoRunsGiveTheSameBits)
        {
            const int64_t n = order();
            const std::vector<float> a(static_cast<std::size_t>(n * n), 0.3f);
            const std::vector<float> x = ill_conditioned(static_cast<std::size_t>(n));
            const SharedArray<float> device_a(queue(), a);
            const SharedArray<float> device_x(queue(), x);
            SharedArray<float> first(queue(), static_cast<std::size_t>(n));
            SharedArray<float> second(queue(), static_cast<std::size_t>(n));
            SharedArray<float> workspace(queue(), workspace_of<float>(n, n));

            Kernels::SYCL::symv(queue(), layout(), uplo(), n, 1.0f, device_a.get(), n,
                                device_x.get(), 1, 0.0f, first.get(), 1, workspace.get(), {})
                .wait();
            Kernels::SYCL::symv(queue(), layout(), uplo(), n, 1.0f, device_a.get(), n,
                                device_x.get(), 1, 0.0f, second.get(), 1, workspace.get(), {})
                .wait();

            EXPECT_EQ(first.values(), second.values());
        }

        INSTANTIATE_TEST_SUITE_P(LayoutsTrianglesAndOrders, Medium_MirroredTiles,
                                 ::testing::Combine(::testing::Bool(), ::testing::Bool(),
                                                    ::testing::Values(int64_t{1}, int64_t{31},
                                                                      int64_t{33}, int64_t{127},
                                                                      int64_t{129})),
                                 row_name);

        TEST(Small_MirroredProductWorkspace, AStoredTriangleOfAtMostOneMebibyteTakesTheRowProduct)
        {
            // 724 rows of 362 FLOAT32 elements store 1048352 bytes; 725 rows of 363 store 1052700.
            EXPECT_TRUE(Kernels::SYCL::mirrored_takes_row_product<float>(724, 724));
            EXPECT_FALSE(Kernels::SYCL::mirrored_takes_row_product<float>(725, 725));
        }

        TEST(Small_MirroredProductWorkspace, AnSbmvOfOrder8192AndBand8TakesTheRowProduct)
        {
            // 8192 rows of 9 FLOAT32 elements store 294912 bytes.
            EXPECT_TRUE(Kernels::SYCL::mirrored_takes_row_product<float>(8192, 17));
        }

        TEST(Small_MirroredProductWorkspace, AnOperationLeasesNothingForTheRowProduct)
        {
            EXPECT_EQ(Kernels::SYCL::mirrored_product_lease<float>(724, 724), 0);
        }

        TEST(Small_MirroredProductWorkspace, AnOperationLeasesTheTileWorkspaceForTheTileProduct)
        {
            // 1000 rows of 500 FLOAT64 elements store 4 MB; a row reaches 32 tiles of 32.
            EXPECT_EQ(Kernels::SYCL::mirrored_product_lease<double>(1000, 1000), 1000 * 32);
        }

        TEST(Small_MirroredProductWorkspace, HoldsOneColumnOfTheOrderPerTileADenseRowReaches)
        {
            EXPECT_EQ(Kernels::SYCL::mirrored_product_workspace<double>(0, 0), 0);
            EXPECT_EQ(Kernels::SYCL::mirrored_product_workspace<double>(1, 1), 1);
            EXPECT_EQ(Kernels::SYCL::mirrored_product_workspace<double>(32, 32), 32);
            EXPECT_EQ(Kernels::SYCL::mirrored_product_workspace<double>(33, 33), 66);
            EXPECT_EQ(Kernels::SYCL::mirrored_product_workspace<double>(129, 129), 645);
        }

        TEST(Small_MirroredProductWorkspace, IsLinearInTheOrderForANarrowBand)
        {
            // A window of 2 * 8 + 1 = 17 columns reaches at most two tiles of 32.
            const int64_t width = 17;
            EXPECT_EQ(Kernels::SYCL::mirrored_product_workspace<double>(1000000, width),
                      2 * 1000000);
            EXPECT_EQ(Kernels::SYCL::mirrored_product_workspace<double>(2000000, width),
                      2 * 2000000);
        }

        TEST(Small_MirroredProductWorkspace, IsZeroPastTheByteCapSoTheProductNeedsNone)
        {
            // Order 32768 of FLOAT64 takes 32768 * 1024 * 8 bytes, the 256 MiB cap exactly.
            EXPECT_EQ(Kernels::SYCL::mirrored_product_workspace<double>(32768, 32768),
                      int64_t{32768} * 1024);
            EXPECT_EQ(Kernels::SYCL::mirrored_product_workspace<double>(32769, 32769), 0);
            EXPECT_EQ(Kernels::SYCL::mirrored_product_workspace<double>(1000000, 1000000), 0);
        }
    } // namespace Test
} // namespace SushiBLAS
