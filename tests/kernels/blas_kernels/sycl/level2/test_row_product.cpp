/**************************************************************************/
/* test_row_product.cpp                                                   */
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
 * @file test_row_product.cpp
 * @brief Tests that row_product records y(row) = store(sum over the row's window of op(A)(row, k) * x(k)) in each launch shape, against a host loop and a hand-worked band.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>
#include <SushiBLAS/blas_seam_kernels/band_access.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>

#include <SushiBLAS/blas_kernels/band_brick.hpp>
#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/overwrite_store.hpp>
#include <SushiBLAS/blas_kernels/subtract_store.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/group_rows.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/padded_group_rows.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/per_item_rows.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/row_product.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief The rows of the dense matrix every shape multiplies.
            constexpr int64_t K_ROWS = 5;

            /// @brief The columns of the dense matrix, more than one work-group lane count on a host CPU.
            constexpr int64_t K_COLUMNS = 200;

            /// @brief The stride of x in the dense product.
            constexpr int64_t K_INCX = 2;

            /// @brief Returns y(row) = sum over k of a(row, k) * x(k * incx) for a matrix stored row by row.
            [[nodiscard]] std::vector<double> host_product(const std::vector<double>& a,
                                                           const std::vector<double>& x,
                                                           int64_t rows, int64_t cols,
                                                           int64_t incx)
            {
                std::vector<double> y(static_cast<std::size_t>(rows), 0.0);
                for (int64_t row = 0; row < rows; ++row)
                    for (int64_t k = 0; k < cols; ++k)
                        y[static_cast<std::size_t>(row)] +=
                            a[static_cast<std::size_t>(row * cols + k)] *
                            x[static_cast<std::size_t>(k * incx)];
                return y;
            }

            /// @brief Returns the band of [1 2 3 0; 4 5 6 7; 0 8 9 10; 0 0 11 12], column by column.
            [[nodiscard]] std::vector<double> band_values()
            {
                return {99, 99, 1, 4, 99, 2, 5, 8, 3, 6, 9, 11, 7, 10, 12, 99};
            }

            /// @brief Returns the brick of that band.
            [[nodiscard]] Kernels::BandBrick band_brick()
            {
                return Kernels::BandBrick{Kernels::band_access(
                    Core::Layout::ColumnMajor, Core::Transpose::NoTrans, 1, 2, 4)};
            }

            /// @brief Returns the work-group width the queue's device gives a row reduction.
            [[nodiscard]] std::size_t group_width_of(sycl::queue& queue)
            {
                return Reduce::group_width(Device::profile_for(queue));
            }

            /// @brief Runs row_product in a shape over a brick, overwriting y, and returns y.
            template<typename Shape, typename Brick>
            [[nodiscard]] std::vector<double> run_product(sycl::queue& queue, const Shape& shape,
                                                          const Brick& brick,
                                                          const std::vector<double>& a,
                                                          const std::vector<double>& x,
                                                          int64_t rows, int64_t cols,
                                                          int64_t incx)
            {
                const SharedArray<double> device_a(queue, a);
                const SharedArray<double> device_x(queue, x);
                SharedArray<double> device_y(queue, static_cast<std::size_t>(rows));
                const Kernels::OverwriteStore<double> store{Kernels::OperandAccess{1, 0, false}};

                queue.submit([&](sycl::handler& h)
                {
                    Kernels::SYCL::Detail::row_product<double>(h, shape, rows, cols, brick,
                                                               device_a.get(), device_x.get(),
                                                               incx, store, device_y.get());
                }).wait();

                return device_y.values();
            }

            /// @brief Returns the dense row-major brick of K_COLUMNS columns.
            [[nodiscard]] Kernels::DenseBrick dense_brick()
            {
                return Kernels::DenseBrick{Kernels::OperandAccess{K_COLUMNS, 1, false}};
            }
        } // namespace

        /// @brief Runs row_product on the host CPU queue.
        class Medium_RowProduct : public HostDeviceTest
        {

        };

        TEST_F(Medium_RowProduct, OneWorkItemPerRowGivesTheHostLoopOfADenseMatrix)
        {
            const std::vector<double> a = small_integers<double>(K_ROWS * K_COLUMNS, 1);
            const std::vector<double> x = small_integers<double>((K_COLUMNS - 1) * K_INCX + 1, 2);
            const Kernels::SYCL::Detail::PerItemRows shape{
                Launch::plan_scalar(queue(), static_cast<std::size_t>(K_ROWS))};

            const std::vector<double> y =
                run_product(queue(), shape, dense_brick(), a, x, K_ROWS, K_COLUMNS, K_INCX);

            EXPECT_EQ(y, host_product(a, x, K_ROWS, K_COLUMNS, K_INCX));
        }

        TEST_F(Medium_RowProduct, OneWorkGroupPerRowGivesTheHostLoopOfADenseMatrix)
        {
            const std::vector<double> a = small_integers<double>(K_ROWS * K_COLUMNS, 1);
            const std::vector<double> x = small_integers<double>((K_COLUMNS - 1) * K_INCX + 1, 2);
            const Kernels::SYCL::Detail::GroupRows shape{group_width_of(queue())};

            const std::vector<double> y =
                run_product(queue(), shape, dense_brick(), a, x, K_ROWS, K_COLUMNS, K_INCX);

            EXPECT_EQ(y, host_product(a, x, K_ROWS, K_COLUMNS, K_INCX));
        }

        TEST_F(Medium_RowProduct, PaddedWorkGroupsGiveTheHostLoopOfADenseMatrix)
        {
            const std::vector<double> a = small_integers<double>(K_ROWS * K_COLUMNS, 1);
            const std::vector<double> x = small_integers<double>((K_COLUMNS - 1) * K_INCX + 1, 2);
            const Kernels::SYCL::Detail::PaddedGroupRows shape{group_width_of(queue()), K_COLUMNS};

            const std::vector<double> y =
                run_product(queue(), shape, dense_brick(), a, x, K_ROWS, K_COLUMNS, K_INCX);

            EXPECT_EQ(y, host_product(a, x, K_ROWS, K_COLUMNS, K_INCX));
        }

        TEST_F(Medium_RowProduct, OneWorkItemPerRowSumsOnlyTheStoredBandOfEachRow)
        {
            const Kernels::SYCL::Detail::PerItemRows shape{
                Launch::plan_scalar(queue(), std::size_t{4})};

            const std::vector<double> y = run_product(queue(), shape, band_brick(), band_values(),
                                                      {1, 2, 3, 4}, 4, 4, 1);

            EXPECT_EQ(y, (std::vector<double>{14, 60, 83, 81}));
        }

        TEST_F(Medium_RowProduct, OneWorkGroupPerRowSumsOnlyTheStoredBandOfEachRow)
        {
            const Kernels::SYCL::Detail::GroupRows shape{group_width_of(queue())};

            const std::vector<double> y = run_product(queue(), shape, band_brick(), band_values(),
                                                      {1, 2, 3, 4}, 4, 4, 1);

            EXPECT_EQ(y, (std::vector<double>{14, 60, 83, 81}));
        }

        TEST_F(Medium_RowProduct, PaddedWorkGroupsSumOnlyTheStoredBandOfEachRow)
        {
            const Kernels::SYCL::Detail::PaddedGroupRows shape{group_width_of(queue()), 4};

            const std::vector<double> y = run_product(queue(), shape, band_brick(), band_values(),
                                                      {1, 2, 3, 4}, 4, 4, 1);

            EXPECT_EQ(y, (std::vector<double>{14, 60, 83, 81}));
        }

        TEST_F(Medium_RowProduct, TheStoreReceivesEachRowsSumAtColumnZero)
        {
            const std::vector<double> a = {1, 2, 3, 4, 5, 6, 7, 8, 9};
            const SharedArray<double> device_a(queue(), a);
            const SharedArray<double> device_x(queue(), std::vector<double>{1, -1, 2});
            SharedArray<double> device_y(queue(), std::vector<double>{100, 100, 100});
            const Kernels::SubtractStore<double> store{Kernels::OperandAccess{1, 0, false}};
            const Kernels::DenseBrick brick{Kernels::OperandAccess{3, 1, false}};
            const Kernels::SYCL::Detail::PerItemRows shape{
                Launch::plan_scalar(queue(), std::size_t{3})};

            queue().submit([&](sycl::handler& h)
            {
                Kernels::SYCL::Detail::row_product<double>(h, shape, 3, 3, brick, device_a.get(),
                                                           device_x.get(), 1, store,
                                                           device_y.get());
            }).wait();

            EXPECT_EQ(device_y.values(), (std::vector<double>{95, 89, 83}));
        }
    } // namespace Test
} // namespace SushiBLAS
