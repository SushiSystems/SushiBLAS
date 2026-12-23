/**************************************************************************/
/* test_csc_gather.cpp                                                    */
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
 * @file test_csc_gather.cpp
 * @brief Tests gather_columns over a column view written by hand against products worked out
 *        by hand.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_kernels/blend_store.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>

#include <SushiBLAS/sparse_kernels/sycl/csc_gather.hpp>
#include <SushiBLAS/sparse_kernels/sycl/csc_view.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /**
             * @brief Returns the row-major 4 x 2 product A^T B for the 3 x 4 A of entries
             *        (0,1)=1 (0,3)=2 (1,0)=3 (1,1)=4 (2,1)=5 (2,3)=6 and B = [1 2; 3 4; 5 6].
             */
            std::vector<double> gathered_product(sycl::queue& queue, bool rhs_fastest)
            {
                using Entry = Kernels::SYCL::CscEntry<double>;
                const SharedArray<std::uint32_t> starts(queue, {0, 1, 4, 4, 6});
                const SharedArray<Entry> entries(
                    queue, {Entry{1, 3.0}, Entry{0, 1.0}, Entry{1, 4.0}, Entry{2, 5.0},
                            Entry{0, 2.0}, Entry{2, 6.0}});
                const SharedArray<double> b(queue, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
                SharedArray<double> c(queue, std::vector<double>(8, -1.0));
                const Kernels::SYCL::CscView<double> view{4, starts.get(), entries.get()};
                const Kernels::OperandAccess row_major{2, 1, false};
                using Store = Kernels::BlendStore<double>;
                const Kernels::SYCL::CscGatherOperands<double, Store> operands{
                    2, b.get(), row_major, false, rhs_fastest, Store{1.0, 0.0, row_major},
                    c.get()};
                Kernels::SYCL::gather_columns(queue, view, operands, sycl::event{}).wait();
                return c.values();
            }
        } // namespace

        /** @brief Runs gather_columns on the host CPU queue. */
        class Medium_SYCLCscGather : public HostDeviceTest
        {

        };

        TEST_F(Medium_SYCLCscGather, AGatherGivesEachColumnItsProductWithEveryRightHandSide)
        {
            EXPECT_EQ(gathered_product(queue(), true),
                      std::vector<double>({9.0, 12.0, 38.0, 48.0, 0.0, 0.0, 32.0, 40.0}));
        }

        TEST_F(Medium_SYCLCscGather, AGatherWithColumnsFastestGivesTheSameProduct)
        {
            EXPECT_EQ(gathered_product(queue(), false),
                      std::vector<double>({9.0, 12.0, 38.0, 48.0, 0.0, 0.0, 32.0, 40.0}));
        }
    } // namespace Test
} // namespace SushiBLAS
