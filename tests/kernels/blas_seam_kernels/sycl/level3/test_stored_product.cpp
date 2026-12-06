/**************************************************************************/
/* test_stored_product.cpp                                                */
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
 * @file test_stored_product.cpp
 * @brief Tests that stored_product hands each sum of the product to its store and skips the blocks the store refuses.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/memory_store.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/stored_product.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief Rows of C: past one block of every shape, with an edge.
            constexpr int64_t K_M = 70;

            /// @brief Columns of C: an edge block alone in the larger shapes.
            constexpr int64_t K_N = 45;

            /// @brief The summed extent: a whole K tile and an edge.
            constexpr int64_t K_K = 23;

            /** @brief Returns the row-major product of row-major a (K_M x K_K) and b (K_K x K_N) by a triple loop. */
            [[nodiscard]] std::vector<double> hand_product(const std::vector<double>& a,
                                                           const std::vector<double>& b)
            {
                std::vector<double> out(static_cast<std::size_t>(K_M * K_N));
                for (int64_t r = 0; r < K_M; ++r)
                    for (int64_t col = 0; col < K_N; ++col)
                    {
                        double sum = 0.0;
                        for (int64_t p = 0; p < K_K; ++p)
                            sum += a[static_cast<std::size_t>(r * K_K + p)] *
                                   b[static_cast<std::size_t>(p * K_N + col)];
                        out[static_cast<std::size_t>(r * K_N + col)] = sum;
                    }
                return out;
            }
        } // namespace

        /// @brief Runs stored_product on the host CPU queue into a memory store.
        class Medium_StoredProduct : public HostDeviceTest
        {
            protected:
                /** @brief Runs the product of a and b into c through a store that wants the blocks below wanted_rows. */
                static void run(const SharedArray<double>& a, const SharedArray<double>& b,
                                SharedArray<double>& c, SharedArray<unsigned>& calls,
                                int64_t wanted_rows)
                {
                    Kernels::SYCL::stored_product<double>(
                        queue(), Device::profile_for(queue()), K_M, K_N, K_K, a.get(),
                        Kernels::OperandAccess{K_K, 1, false}, 0, b.get(),
                        Kernels::OperandAccess{K_N, 1, false}, 0, c.get(), 0, 1, {},
                        Kernels::SYCL::Detail::MemoryStore<double>(K_N, calls.get(), wanted_rows))
                        .wait();
                }
        };

        /// @brief Tests that every sum the store receives is the hand-summed element of the product.
        TEST_F(Medium_StoredProduct, TheStoreReceivesTheHandSummedProduct)
        {
            const std::vector<double> a = small_integers<double>(K_M * K_K, 1);
            const std::vector<double> b = small_integers<double>(K_K * K_N, 2);
            const SharedArray<double> device_a(queue(), a);
            const SharedArray<double> device_b(queue(), b);
            SharedArray<double> device_c(queue(), std::vector<double>(K_M * K_N, 0.0));
            SharedArray<unsigned> calls(queue(), std::vector<unsigned>(K_M * K_N, 0u));

            run(device_a, device_b, device_c, calls, K_M);

            EXPECT_EQ(device_c.values(), hand_product(a, b));
        }

        /// @brief Tests that a store that wants no block receives no element, so the kernel leaves its groups before any store.
        TEST_F(Medium_StoredProduct, AStoreThatWantsNoBlockReceivesNoElement)
        {
            const std::vector<double> a = small_integers<double>(K_M * K_K, 1);
            const std::vector<double> b = small_integers<double>(K_K * K_N, 2);
            const SharedArray<double> device_a(queue(), a);
            const SharedArray<double> device_b(queue(), b);
            SharedArray<double> device_c(queue(), std::vector<double>(K_M * K_N, 0.0));
            SharedArray<unsigned> calls(queue(), std::vector<unsigned>(K_M * K_N, 0u));

            run(device_a, device_b, device_c, calls, 0);

            EXPECT_EQ(calls.values(), std::vector<unsigned>(K_M * K_N, 0u));
        }
    } // namespace Test
} // namespace SushiBLAS
