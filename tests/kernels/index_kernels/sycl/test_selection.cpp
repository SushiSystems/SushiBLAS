/**************************************************************************/
/* test_selection.cpp                                                     */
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
 * @file test_selection.cpp
 * @brief Tests the SYCL top_k_mask and select_rows against the reference ones.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>

#include <SushiBLAS/index_kernels/reference/selection.hpp>
#include <SushiBLAS/index_kernels/sycl/selection.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Runs the kernel on the host CPU queue. */
        class Medium_SYCLSelection : public HostDeviceTest
        {

        };

        TEST_F(Medium_SYCLSelection, TopKMaskMatchesTheReference)
        {
            const Kernels::MatrixSpan span{3, 4, 4, 1};
            const std::vector<double> values{2, 2, 1, 7, 0, -3, 5, 5, 9, 8, 7, 6};
            const SharedArray<double> device_values(queue(), values);
            SharedArray<double> device_mask(queue(), static_cast<std::size_t>(12));
            std::vector<double> mask(12);

            Kernels::SYCL::top_k_mask<double>(queue(), span, device_values.get(), 2, span,
                                              device_mask.get(), {}).wait();
            Kernels::Reference::top_k_mask<double>(span, values.data(), 2, span, mask.data());

            EXPECT_EQ(device_mask.values(), mask);
        }

        TEST_F(Medium_SYCLSelection, SelectRowsMatchesTheReference)
        {
            const std::vector<double> mask{0, 1, 1, 0, 1, 0};
            const SharedArray<double> device_mask(queue(), mask);
            SharedArray<int32_t> device_index(queue(), static_cast<std::size_t>(4));
            SharedArray<int32_t> device_count(queue(), static_cast<std::size_t>(1));
            std::vector<int32_t> index(4);
            int32_t count = 0;

            Kernels::SYCL::select_rows<double>(queue(), device_mask.get(), 6, 1,
                                               device_index.get(), 4, 1, device_count.get(),
                                               {}).wait();
            Kernels::Reference::select_rows<double>(mask.data(), 6, 1, index.data(), 4, 1,
                                                    &count);

            EXPECT_EQ(device_index.values(), index);
            EXPECT_EQ(device_count.values()[0], count);
        }
    } // namespace Test
} // namespace SushiBLAS
