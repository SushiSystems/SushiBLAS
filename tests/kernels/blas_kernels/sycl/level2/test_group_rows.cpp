/**************************************************************************/
/* test_group_rows.cpp                                                    */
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
 * @file test_group_rows.cpp
 * @brief Tests that GroupRows folds each row in one work-group over the window of the row, in a fixed order, and stores each sum once at column zero.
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
#include <SushiBLAS/reduction/reduce_1d.hpp>
#include <SushiBLAS/blas_seam_kernels/band_access.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>

#include <SushiBLAS/blas_kernels/band_brick.hpp>
#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/overwrite_store.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/group_rows.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/row_terms.hpp>
#include <SushiBLAS/blas_kernels/triangle_window.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief The rows of the dense matrix every test multiplies.
            constexpr int64_t K_ROWS = 6;

            /// @brief Stores a row's sum at y(row) and records how often and at which column it was called.
            struct RecordingStore
            {
                int* hits;     /**< Calls per row. */
                int64_t* cols; /**< The column of the last call per row. */

                /// @brief Writes the sum of a row and records the call.
                void operator()(double* y, int64_t row, int64_t col, double sum) const
                {
                    y[row] = sum;
                    hits[row] += 1;
                    cols[row] = col;
                }
            };

            /// @brief Returns the sum of each row of a matrix stored row by row, from column first(row) on.
            [[nodiscard]] std::vector<double> row_sums(const std::vector<double>& a, int64_t rows,
                                                       int64_t cols, bool from_diagonal)
            {
                std::vector<double> sums(static_cast<std::size_t>(rows), 0.0);
                for (int64_t row = 0; row < rows; ++row)
                    for (int64_t k = from_diagonal ? row : 0; k < cols; ++k)
                        sums[static_cast<std::size_t>(row)] +=
                            a[static_cast<std::size_t>(row * cols + k)];
                return sums;
            }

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

            /// @brief Names a row after its length.
            std::string length_name(const ::testing::TestParamInfo<int64_t>& info)
            {
                return "Length" + std::to_string(static_cast<std::size_t>(info.param));
            }
        } // namespace

        /// @brief Runs GroupRows on the host CPU queue, one row length at a time.
        class Medium_GroupRows : public HostDeviceTest, public ::testing::WithParamInterface<int64_t>
        {
            protected:
                /// @brief Returns the work-group width the queue's device gives a row reduction.
                [[nodiscard]] static Kernels::SYCL::Detail::GroupRows shape()
                {
                    return Kernels::SYCL::Detail::GroupRows{
                        Reduce::group_width(Device::profile_for(queue()))};
                }
        };

        TEST_P(Medium_GroupRows, FoldsEveryWholeRowToItsSum)
        {
            const int64_t cols = GetParam();
            const std::vector<double> a = small_integers<double>(K_ROWS * cols, 1);
            const SharedArray<double> device_a(queue(), a);
            const SharedArray<double> device_x(queue(), std::vector<double>(cols, 1.0));
            SharedArray<double> device_y(queue(), static_cast<std::size_t>(K_ROWS));
            const Kernels::SYCL::Detail::RowTerms<double, Kernels::DenseBrick, double> terms{
                Kernels::DenseBrick{Kernels::OperandAccess{cols, 1, false}}, device_a.get(),
                device_x.get(), 1, cols};
            const Kernels::OverwriteStore<double> store{Kernels::OperandAccess{1, 0, false}};
            const Kernels::SYCL::Detail::GroupRows shape = Medium_GroupRows::shape();

            queue().submit([&](sycl::handler& h)
            {
                shape.launch<double>(h, K_ROWS, terms, store, device_y.get());
            }).wait();

            EXPECT_EQ(device_y.values(), row_sums(a, K_ROWS, cols, false));
        }

        TEST_P(Medium_GroupRows, TheLanesStartAtTheFirstColumnOfTheWindow)
        {
            const int64_t cols = GetParam();
            const std::vector<double> a = small_integers<double>(cols * cols, 3);
            const SharedArray<double> device_a(queue(), a);
            const SharedArray<double> device_x(queue(), std::vector<double>(cols, 1.0));
            SharedArray<double> device_y(queue(), static_cast<std::size_t>(cols));
            const Kernels::SYCL::Detail::RowTerms<
                double, Kernels::TriangleWindow<Kernels::DenseBrick>, double> terms{
                Kernels::TriangleWindow<Kernels::DenseBrick>{
                    Kernels::DenseBrick{Kernels::OperandAccess{cols, 1, false}}, true},
                device_a.get(), device_x.get(), 1, cols};
            const Kernels::OverwriteStore<double> store{Kernels::OperandAccess{1, 0, false}};
            const Kernels::SYCL::Detail::GroupRows shape = Medium_GroupRows::shape();

            queue().submit([&](sycl::handler& h)
            {
                shape.launch<double>(h, cols, terms, store, device_y.get());
            }).wait();

            EXPECT_EQ(device_y.values(), row_sums(a, cols, cols, true));
        }

        TEST_P(Medium_GroupRows, TwoRunsGiveTheSameBitsOnTermsThatRoundingMakesOrderDependent)
        {
            const int64_t cols = GetParam();
            const SharedArray<float> device_a(
                queue(), std::vector<float>(static_cast<std::size_t>(K_ROWS * cols), 1.0f));
            const SharedArray<float> device_x(queue(),
                                              ill_conditioned(static_cast<std::size_t>(cols)));
            SharedArray<float> first(queue(), static_cast<std::size_t>(K_ROWS));
            SharedArray<float> second(queue(), static_cast<std::size_t>(K_ROWS));
            const Kernels::SYCL::Detail::RowTerms<float, Kernels::DenseBrick, float> terms{
                Kernels::DenseBrick{Kernels::OperandAccess{cols, 1, false}}, device_a.get(),
                device_x.get(), 1, cols};
            const Kernels::OverwriteStore<float> store{Kernels::OperandAccess{1, 0, false}};
            const Kernels::SYCL::Detail::GroupRows shape = Medium_GroupRows::shape();

            queue().submit([&](sycl::handler& h)
            {
                shape.launch<float>(h, K_ROWS, terms, store, first.get());
            }).wait();
            queue().submit([&](sycl::handler& h)
            {
                shape.launch<float>(h, K_ROWS, terms, store, second.get());
            }).wait();

            EXPECT_EQ(first.values(), second.values());
        }

        INSTANTIATE_TEST_SUITE_P(Lengths, Medium_GroupRows,
                                 ::testing::Values(int64_t{7}, int64_t{100}, int64_t{1000}),
                                 length_name);

        /// @brief Runs GroupRows on the host CPU queue.
        class Medium_GroupRowsStore : public HostDeviceTest
        {

        };

        TEST_F(Medium_GroupRowsStore, EachRowIsStoredOnceAtColumnZero)
        {
            const SharedArray<double> device_a(queue(), std::vector<double>{1, 2, 3, 4, 5, 6});
            const SharedArray<double> device_x(queue(), std::vector<double>{1, 1, 1});
            SharedArray<double> device_y(queue(), std::size_t{2});
            SharedArray<int> hits(queue(), std::vector<int>{0, 0});
            SharedArray<int64_t> cols(queue(), std::vector<int64_t>{-1, -1});
            const Kernels::SYCL::Detail::RowTerms<double, Kernels::DenseBrick, double> terms{
                Kernels::DenseBrick{Kernels::OperandAccess{3, 1, false}}, device_a.get(),
                device_x.get(), 1, 3};
            const RecordingStore store{hits.get(), cols.get()};
            const Kernels::SYCL::Detail::GroupRows shape{
                Reduce::group_width(Device::profile_for(queue()))};

            queue().submit([&](sycl::handler& h)
            {
                shape.launch<double>(h, 2, terms, store, device_y.get());
            }).wait();

            EXPECT_EQ(device_y.values(), (std::vector<double>{6, 15}));
            EXPECT_EQ(hits.values(), (std::vector<int>{1, 1}));
            EXPECT_EQ(cols.values(), (std::vector<int64_t>{0, 0}));
        }

        TEST_F(Medium_GroupRowsStore, ARowWithAnEmptyWindowStoresZero)
        {
            // A diagonal band of three rows over one column: rows 1 and 2 store nothing.
            const SharedArray<double> device_a(queue(), std::vector<double>{6});
            const SharedArray<double> device_x(queue(), std::vector<double>{7});
            SharedArray<double> device_y(queue(), std::vector<double>{55, 55, 55});
            const Kernels::SYCL::Detail::RowTerms<double, Kernels::BandBrick, double> terms{
                Kernels::BandBrick{Kernels::band_access(Core::Layout::ColumnMajor,
                                                        Core::Transpose::NoTrans, 0, 0, 1)},
                device_a.get(), device_x.get(), 1, 1};
            const Kernels::OverwriteStore<double> store{Kernels::OperandAccess{1, 0, false}};
            const Kernels::SYCL::Detail::GroupRows shape{
                Reduce::group_width(Device::profile_for(queue()))};

            queue().submit([&](sycl::handler& h)
            {
                shape.launch<double>(h, 3, terms, store, device_y.get());
            }).wait();

            EXPECT_EQ(device_y.values(), (std::vector<double>{42, 0, 0}));
        }
    } // namespace Test
} // namespace SushiBLAS
