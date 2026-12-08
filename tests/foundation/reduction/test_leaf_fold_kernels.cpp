/**************************************************************************/
/* test_leaf_fold_kernels.cpp                                             */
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
 * @file test_leaf_fold_kernels.cpp
 * @brief Tests that a range of leaves writes exactly its slots on the host device and that the join folds them.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>

#include <SushiBLAS/reduction/leaf_fold_kernels.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief The element count: six whole leaves and a ragged one.
        constexpr std::size_t K_KERNEL_LEAF_INPUT = 6 * Reduce::K_FOLD_LEAF + 77;

        /// @brief The value a slot no part wrote keeps.
        constexpr float K_UNWRITTEN = 12345.0f;

        /** @brief Runs the leaf kernels on the host CPU queue. */
        class Medium_LeafFoldOnDevice : public HostDeviceTest
        {
            protected:
                /** @brief Returns terms of mixed sign, the same on every call. */
                static std::vector<float> terms()
                {
                    std::vector<float> values(K_KERNEL_LEAF_INPUT);
                    for (std::size_t i = 0; i < values.size(); ++i)
                        values[i] = static_cast<float>(static_cast<int>((i * 131u) % 997u) - 498) / 13.0f;
                    return values;
                }
        };

        TEST_F(Medium_LeafFoldOnDevice, ALeafAlignedPartWritesExactlyItsSlots)
        {
            const std::vector<float> values = terms();
            const std::size_t n = values.size();
            const SharedArray<float> in(queue(), values);
            SharedArray<float> slots(queue(), std::vector<float>(Reduce::leaf_count(n), K_UNWRITTEN));
            const float* source = in.get();

            const Reduce::LeafRange part = Reduce::leaves_of(2 * Reduce::K_FOLD_LEAF, n, n);
            Reduce::submit_leaf_results<Reduce::CompensatedSum, float>(
                queue(), part, n, [=](std::size_t i) { return source[i]; }, slots.get(), {}).wait();

            for (std::size_t leaf = 0; leaf < Reduce::leaf_count(n); ++leaf)
            {
                const float expected = leaf < part.first
                    ? K_UNWRITTEN
                    : Reduce::fold_leaf<Reduce::CompensatedSum, float>(
                          leaf, n, [&](std::size_t i) { return values[i]; });
                EXPECT_EQ(std::memcmp(&slots.get()[leaf], &expected, sizeof(float)), 0) << "leaf " << leaf;
            }
        }

        TEST_F(Medium_LeafFoldOnDevice, TheJoinFoldsEverySlotInAscendingOrder)
        {
            const std::vector<float> values = terms();
            const std::size_t n = values.size();
            const std::size_t leaves = Reduce::leaf_count(n);
            const SharedArray<float> in(queue(), values);
            SharedArray<float> slots(queue(), std::vector<float>(leaves, K_UNWRITTEN));
            SharedArray<float> out(queue(), 1);
            const float* source = in.get();
            const auto read = [=](std::size_t i) { return source[i]; };

            const sycl::event low = Reduce::submit_leaf_results<Reduce::CompensatedSum, float>(
                queue(), Reduce::leaves_of(0, 3 * Reduce::K_FOLD_LEAF, n), n, read, slots.get(), {});
            const sycl::event high = Reduce::submit_leaf_results<Reduce::CompensatedSum, float>(
                queue(), Reduce::leaves_of(3 * Reduce::K_FOLD_LEAF, n, n), n, read, slots.get(), {});
            Reduce::submit_leaf_join<Reduce::CompensatedSum, float>(
                queue(), slots.get(), leaves, n, out.get(),
                [](float value, std::size_t) { return value; }, {low, high}).wait();

            std::vector<float> host(leaves);
            for (std::size_t leaf = 0; leaf < leaves; ++leaf)
                host[leaf] = Reduce::fold_leaf<Reduce::CompensatedSum, float>(
                    leaf, n, [&](std::size_t i) { return values[i]; });
            const float expected =
                Reduce::fold_leaf_results<Reduce::CompensatedSum, float>(host.data(), leaves);

            EXPECT_EQ(std::memcmp(out.get(), &expected, sizeof(float)), 0);
        }
    } // namespace Test
} // namespace SushiBLAS
