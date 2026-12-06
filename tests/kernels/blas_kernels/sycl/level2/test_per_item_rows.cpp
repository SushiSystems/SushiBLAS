/**************************************************************************/
/* test_per_item_rows.cpp                                                 */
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
 * @file test_per_item_rows.cpp
 * @brief Tests that PerItemRows folds each row in one work-item, ascending over its window from zero, and stores each sum once at column zero.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/blas_seam_kernels/band_access.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>

#include <SushiBLAS/blas_kernels/band_brick.hpp>
#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/overwrite_store.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/per_item_rows.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/row_terms.hpp>
#include <SushiBLAS/blas_kernels/triangle_window.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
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

            /// @brief Returns the sum of x in ascending order, in float, from zero.
            [[nodiscard]] float ascending_sum(const std::vector<float>& x)
            {
                float sum = 0.0f;
                for (const float value : x)
                    sum += value;
                return sum;
            }

            /// @brief Returns the shape of that many rows on the queue.
            [[nodiscard]] Kernels::SYCL::Detail::PerItemRows shape_of(sycl::queue& queue,
                                                                      std::size_t rows)
            {
                return Kernels::SYCL::Detail::PerItemRows{Launch::plan_scalar(queue, rows)};
            }
        } // namespace

        /// @brief Runs PerItemRows on the host CPU queue.
        class Medium_PerItemRows : public HostDeviceTest
        {

        };

        TEST_F(Medium_PerItemRows, FoldsARowAscendingFromZeroSoTheBitsAreTheHostAscendingSum)
        {
            const std::size_t cols = 64;
            const std::vector<float> x = ill_conditioned(cols);
            const SharedArray<float> device_a(queue(), std::vector<float>(2 * cols, 1.0f));
            const SharedArray<float> device_x(queue(), x);
            SharedArray<float> device_y(queue(), std::size_t{2});
            const Kernels::SYCL::Detail::RowTerms<float, Kernels::DenseBrick, float> terms{
                Kernels::DenseBrick{Kernels::OperandAccess{static_cast<int64_t>(cols), 1, false}},
                device_a.get(), device_x.get(), 1, static_cast<int64_t>(cols)};
            const Kernels::OverwriteStore<float> store{Kernels::OperandAccess{1, 0, false}};
            const Kernels::SYCL::Detail::PerItemRows shape = shape_of(queue(), 2);

            queue().submit([&](sycl::handler& h)
            {
                shape.launch<float>(h, 2, terms, store, device_y.get());
            }).wait();

            EXPECT_EQ(device_y.values(), (std::vector<float>{ascending_sum(x), ascending_sum(x)}));
        }

        TEST_F(Medium_PerItemRows, StoresEachRowOnceAtColumnZero)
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
            const Kernels::SYCL::Detail::PerItemRows shape = shape_of(queue(), 2);

            queue().submit([&](sycl::handler& h)
            {
                shape.launch<double>(h, 2, terms, store, device_y.get());
            }).wait();

            EXPECT_EQ(device_y.values(), (std::vector<double>{6, 15}));
            EXPECT_EQ(hits.values(), (std::vector<int>{1, 1}));
            EXPECT_EQ(cols.values(), (std::vector<int64_t>{0, 0}));
        }

        TEST_F(Medium_PerItemRows, ARowWithAnEmptyWindowStoresZero)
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
            const Kernels::SYCL::Detail::PerItemRows shape = shape_of(queue(), 3);

            queue().submit([&](sycl::handler& h)
            {
                shape.launch<double>(h, 3, terms, store, device_y.get());
            }).wait();

            EXPECT_EQ(device_y.values(), (std::vector<double>{42, 0, 0}));
        }

        TEST_F(Medium_PerItemRows, WalksTheClippedWindowOfATriangleBrick)
        {
            const SharedArray<double> device_a(
                queue(), std::vector<double>{1, 2, 3, 4, 5, 6, 7, 8, 9});
            const SharedArray<double> device_x(queue(), std::vector<double>{1, 1, 1});
            SharedArray<double> device_y(queue(), std::size_t{3});
            const Kernels::SYCL::Detail::RowTerms<
                double, Kernels::TriangleWindow<Kernels::DenseBrick>, double> terms{
                Kernels::TriangleWindow<Kernels::DenseBrick>{
                    Kernels::DenseBrick{Kernels::OperandAccess{3, 1, false}}, true},
                device_a.get(), device_x.get(), 1, 3};
            const Kernels::OverwriteStore<double> store{Kernels::OperandAccess{1, 0, false}};
            const Kernels::SYCL::Detail::PerItemRows shape = shape_of(queue(), 3);

            queue().submit([&](sycl::handler& h)
            {
                shape.launch<double>(h, 3, terms, store, device_y.get());
            }).wait();

            EXPECT_EQ(device_y.values(), (std::vector<double>{6, 11, 9}));
        }
    } // namespace Test
} // namespace SushiBLAS
