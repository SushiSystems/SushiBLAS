/**************************************************************************/
/* test_level1.cpp                                                        */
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
 * @file test_level1.cpp
 * @brief Tests the SYCL sparse-dense level 1 kernels against the reference ones on the host device.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>

#include <SushiBLAS/sparse_kernels/index_list.hpp>
#include <SushiBLAS/sparse_kernels/reference/level1.hpp>
#include <SushiBLAS/sparse_kernels/sycl/level1.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief The dense length; the stored positions are every third one.
        constexpr int64_t K_EXTENT = 30000;

        /// @brief The stored entries.
        constexpr int64_t K_COUNT = K_EXTENT / 3;

        /** @brief Runs the level 1 kernels on the host CPU queue. */
        class Medium_SYCLSparseLevel1 : public HostDeviceTest
        {
            protected:
                /** @brief Returns positions 0, 3, 6, ... in a shared array. */
                SharedArray<int64_t> positions()
                {
                    std::vector<int64_t> host(static_cast<std::size_t>(K_COUNT));
                    for (int64_t k = 0; k < K_COUNT; ++k)
                        host[static_cast<std::size_t>(k)] = 3 * k;
                    return SharedArray<int64_t>(queue(), host);
                }
        };

        TEST_F(Medium_SYCLSparseLevel1, AxpyiMatchesTheReference)
        {
            const SharedArray<int64_t> stored = positions();
            const Kernels::IndexList<int64_t> list{K_COUNT, K_EXTENT, 0, stored.get()};
            const std::vector<double> x = small_integers<double>(K_COUNT, 1);
            std::vector<double> y = small_integers<double>(K_EXTENT, 2);
            const SharedArray<double> device_x(queue(), x);
            SharedArray<double> device_y(queue(), y);

            Kernels::SYCL::axpyi(queue(), 3.0, device_x.get(), list, device_y.get(), 1, {}).wait();
            Kernels::Reference::axpyi(3.0, x.data(), list, y.data(), 1);

            EXPECT_EQ(device_y.values(), y);
        }

        TEST_F(Medium_SYCLSparseLevel1, RotiMatchesTheReferenceWithBothCoefficientsNonZero)
        {
            const SharedArray<int64_t> stored = positions();
            const Kernels::IndexList<int64_t> list{K_COUNT, K_EXTENT, 0, stored.get()};
            std::vector<double> x = small_integers<double>(K_COUNT, 1);
            std::vector<double> y = small_integers<double>(K_EXTENT, 2);
            SharedArray<double> device_x(queue(), x);
            SharedArray<double> device_y(queue(), y);

            Kernels::SYCL::roti(queue(), device_x.get(), list, device_y.get(), 1, 2.0, 1.0, {})
                .wait();
            Kernels::Reference::roti(x.data(), list, y.data(), 1, 2.0, 1.0);

            EXPECT_EQ(device_x.values(), x);
            EXPECT_EQ(device_y.values(), y);
        }

        TEST_F(Medium_SYCLSparseLevel1, GthrzMatchesTheReference)
        {
            const SharedArray<int64_t> stored = positions();
            const Kernels::IndexList<int64_t> list{K_COUNT, K_EXTENT, 0, stored.get()};
            std::vector<double> x = small_integers<double>(K_COUNT, 1);
            std::vector<double> y = small_integers<double>(K_EXTENT, 2);
            SharedArray<double> device_x(queue(), x);
            SharedArray<double> device_y(queue(), y);

            Kernels::SYCL::gthrz(queue(), device_y.get(), 1, list, device_x.get(), {}).wait();
            Kernels::Reference::gthrz(y.data(), 1, list, x.data());

            EXPECT_EQ(device_x.values(), x);
            EXPECT_EQ(device_y.values(), y);
        }

        TEST_F(Medium_SYCLSparseLevel1, SctrMatchesTheReference)
        {
            const SharedArray<int64_t> stored = positions();
            const Kernels::IndexList<int64_t> list{K_COUNT, K_EXTENT, 0, stored.get()};
            const std::vector<double> x = small_integers<double>(K_COUNT, 1);
            std::vector<double> y = small_integers<double>(K_EXTENT, 2);
            const SharedArray<double> device_x(queue(), x);
            SharedArray<double> device_y(queue(), y);

            Kernels::SYCL::sctr(queue(), device_x.get(), list, device_y.get(), 1, {}).wait();
            Kernels::Reference::sctr(x.data(), list, y.data(), 1);

            EXPECT_EQ(device_y.values(), y);
        }

        TEST_F(Medium_SYCLSparseLevel1, GthrMatchesTheReference)
        {
            const SharedArray<int64_t> stored = positions();
            const Kernels::IndexList<int64_t> list{K_COUNT, K_EXTENT, 0, stored.get()};
            const std::vector<double> y = small_integers<double>(K_EXTENT, 4);
            const SharedArray<double> device_y(queue(), y);
            SharedArray<double> gathered(queue(), static_cast<std::size_t>(K_COUNT));
            std::vector<double> expected(static_cast<std::size_t>(K_COUNT));

            Kernels::SYCL::gthr(queue(), device_y.get(), 1, list, gathered.get(), {}).wait();
            Kernels::Reference::gthr(y.data(), 1, list, expected.data());

            EXPECT_EQ(gathered.values(), expected);
        }

        TEST_F(Medium_SYCLSparseLevel1, DotiMatchesTheReference)
        {
            const SharedArray<int64_t> stored = positions();
            const Kernels::IndexList<int64_t> list{K_COUNT, K_EXTENT, 0, stored.get()};
            const std::vector<double> x = small_integers<double>(K_COUNT, 3);
            const std::vector<double> y = small_integers<double>(K_EXTENT, 4);
            const SharedArray<double> device_x(queue(), x);
            const SharedArray<double> device_y(queue(), y);
            SharedArray<double> dot(queue(), 1);
            const std::size_t scratch_bytes = 4096;
            SharedArray<std::byte> scratch(queue(), scratch_bytes);
            double expected = 0.0;

            Kernels::SYCL::doti(queue(), device_x.get(), list, device_y.get(), 1, dot.get(),
                                scratch.get(), scratch_bytes, {}).wait();
            Kernels::Reference::doti(x.data(), list, y.data(), 1, &expected);

            EXPECT_EQ(dot.get()[0], expected);
        }

        /// @brief The stored entries of the fold-counter case: past the CPU's two-stage threshold.
        constexpr int64_t K_FOLD_COUNT = 20000;

        /// @brief Tests that doti with a fold counter submits one command and matches the reference.
        TEST_F(Medium_SYCLSparseLevel1, DotiWithAFoldCounterSubmitsOneCommand)
        {
            const bool one_launch =
                Reduce::staged_fold_of(queue().get_device()) == Reduce::StagedFold::OneLaunch &&
                Reduce::planned_groups(Device::profile_for(queue()),
                                       static_cast<std::size_t>(K_FOLD_COUNT)) > 0;
            if (!one_launch)
                GTEST_SKIP() << "the queue does not take the staged one-launch fold";

            std::vector<int64_t> every_third(static_cast<std::size_t>(K_FOLD_COUNT));
            for (int64_t k = 0; k < K_FOLD_COUNT; ++k)
                every_third[static_cast<std::size_t>(k)] = 3 * k;
            const SharedArray<int64_t> stored(queue(), every_third);
            const Kernels::IndexList<int64_t> list{K_FOLD_COUNT, 3 * K_FOLD_COUNT, 0, stored.get()};
            const std::vector<double> x = small_integers<double>(K_FOLD_COUNT, 3);
            const std::vector<double> y = small_integers<double>(3 * K_FOLD_COUNT, 4);
            const SharedArray<double> device_x(queue(), x);
            const SharedArray<double> device_y(queue(), y);
            SharedArray<double> dot(queue(), 1);
            const std::size_t scratch_bytes = 4096;
            SharedArray<std::byte> scratch(queue(), scratch_bytes);
            SharedArray<std::uint32_t> cell(queue(), std::vector<std::uint32_t>{0u});
            double expected = 0.0;

            const Device::SubmittedEvents submitted = Kernels::SYCL::doti(
                queue(), device_x.get(), list, device_y.get(), 1, dot.get(), scratch.get(),
                scratch_bytes, {}, Reduce::FoldCounter{cell.get()});
            submitted.wait();
            Kernels::Reference::doti(x.data(), list, y.data(), 1, &expected);

            EXPECT_EQ(submitted.events().size(), std::size_t{1});
            EXPECT_EQ(dot.get()[0], expected);
            EXPECT_EQ(cell.get()[0], 0u);
        }
    } // namespace Test
} // namespace SushiBLAS
