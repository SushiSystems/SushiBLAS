/**************************************************************************/
/* test_csc_view.cpp                                                      */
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
 * @file test_csc_view.cpp
 * @brief Tests csc_view_layout and build_csc_view against column views written by hand.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>

#include <SushiBLAS/sparse_kernels/csr_pattern.hpp>
#include <SushiBLAS/sparse_kernels/sycl/csc_view.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Holds the starts, rows and values a built column view reads back. */
            struct ReadView
            {
                std::vector<std::uint32_t> starts; /**< cols + 1 column starts. */
                std::vector<std::uint32_t> rows;   /**< Each entry's row, column by column. */
                std::vector<double> values;        /**< Each entry's value, column by column. */
            };

            /** @brief Builds the column view of a CSR matrix on @p queue and reads it back. */
            ReadView built_view(sycl::queue& queue, int64_t rows, int64_t cols,
                                const std::vector<int64_t>& offsets,
                                const std::vector<int64_t>& columns,
                                const std::vector<double>& values)
            {
                const auto nnz = static_cast<int64_t>(values.size());
                const SharedArray<int64_t> device_offsets(queue, offsets);
                const SharedArray<int64_t> device_columns(queue, columns);
                const SharedArray<double> device_values(queue, values);
                const Kernels::CsrPattern<int64_t> pattern{rows, cols, nnz, 0,
                                                           device_offsets.get(),
                                                           device_columns.get()};
                const Kernels::SYCL::CscViewLayout layout =
                    Kernels::SYCL::csc_view_layout<double>(rows, cols, nnz);
                SharedArray<unsigned char> scratch(queue, layout.bytes);
                Device::SubmittedEvents submitted;
                const Kernels::SYCL::CscView<double> view =
                    Kernels::SYCL::build_csc_view<double, int64_t>(
                        queue, pattern, device_values.get(), scratch.get(), layout, {}, submitted);
                submitted.wait();
                ReadView read;
                read.starts.assign(view.starts, view.starts + cols + 1);
                for (int64_t k = 0; k < nnz; ++k)
                {
                    read.rows.push_back(view.entries[k].row);
                    read.values.push_back(view.entries[k].value);
                }
                return read;
            }

            /** @brief Returns the view of a 3 x 4 matrix of six entries, its column 2 empty. */
            ReadView three_by_four_view(sycl::queue& queue)
            {
                return built_view(queue, 3, 4, {0, 2, 4, 6}, {1, 3, 0, 1, 1, 3},
                                  {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
            }

            /** @brief Returns the view of one column of 40 rows, row r holding r + 1. */
            ReadView forty_row_column_view(sycl::queue& queue)
            {
                std::vector<int64_t> offsets{0};
                std::vector<double> values;
                for (int64_t r = 0; r < 40; ++r)
                {
                    offsets.push_back(r + 1);
                    values.push_back(static_cast<double>(r + 1));
                }
                return built_view(queue, 40, 1, offsets, std::vector<int64_t>(40, 0), values);
            }
        } // namespace

        /** @brief Lays out column views on the host. */
        class Small_CscViewLayout : public ::testing::Test
        {

        };

        TEST_F(Small_CscViewLayout, ALayoutOfFourColumnsAndSixEntriesStartsEachArrayOn16Bytes)
        {
            const Kernels::SYCL::CscViewLayout layout =
                Kernels::SYCL::csc_view_layout<double>(3, 4, 6);

            EXPECT_EQ(std::vector<std::size_t>({layout.starts, layout.cursor, layout.sums,
                                                layout.entries, layout.bytes}),
                      std::vector<std::size_t>({0, 32, 48, 64, 160}));
        }

        TEST_F(Small_CscViewLayout, ALayoutOfTwoToThe32EntriesBuildsNoView)
        {
            const Kernels::SYCL::CscViewLayout layout =
                Kernels::SYCL::csc_view_layout<double>(8, 8, int64_t{1} << 32);

            EXPECT_EQ(layout.bytes, std::size_t{0});
        }

        /** @brief Builds column views on the host CPU queue. */
        class Medium_SYCLCscView : public HostDeviceTest
        {

        };

        TEST_F(Medium_SYCLCscView, AViewStartsEachColumnAfterThePreviousColumnsEntries)
        {
            EXPECT_EQ(three_by_four_view(queue()).starts,
                      std::vector<std::uint32_t>({0, 1, 4, 4, 6}));
        }

        TEST_F(Medium_SYCLCscView, AViewListsEachColumnsEntriesByAscendingRow)
        {
            EXPECT_EQ(three_by_four_view(queue()).rows,
                      std::vector<std::uint32_t>({1, 0, 1, 2, 0, 2}));
        }

        TEST_F(Medium_SYCLCscView, AViewCarriesEachEntrysValueWithItsRow)
        {
            EXPECT_EQ(three_by_four_view(queue()).values,
                      std::vector<double>({3.0, 1.0, 4.0, 5.0, 2.0, 6.0}));
        }

        TEST_F(Medium_SYCLCscView, AColumnOfFortyEntriesSortsByAscendingRow)
        {
            const ReadView view = forty_row_column_view(queue());

            EXPECT_EQ(view.values, std::vector<double>({1,  2,  3,  4,  5,  6,  7,  8,  9,  10,
                                                        11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
                                                        21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
                                                        31, 32, 33, 34, 35, 36, 37, 38, 39, 40}));
        }
    } // namespace Test
} // namespace SushiBLAS
