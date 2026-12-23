/**************************************************************************/
/* test_run_unscratched_product.cpp                                       */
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
 * @file test_run_unscratched_product.cpp
 * @brief Tests that run_unscratched_product hands each sum of C to its store once.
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
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/reference/level3/gemm.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/memory_store.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/run_unscratched_product.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::GemmTileRole;
            using Kernels::OperandAccess;
            using Kernels::ProductPlan;

            /// @brief Rows of C: past one block of every shape, with an edge.
            constexpr int64_t K_M = 70;

            /// @brief Columns of C.
            constexpr int64_t K_N = 45;

            /// @brief The summed extent: a whole K tile and an edge.
            constexpr int64_t K_K = 23;

            /// @brief Elements of C.
            constexpr std::size_t K_ELEMENTS = static_cast<std::size_t>(K_M * K_N);

            /** @brief Holds what a run left in C and how often it wrote each element. */
            struct Written
            {
                std::vector<double> c;       /**< The elements of C, row by row. */
                std::vector<unsigned> calls; /**< The writes of each element. */
            };
        } // namespace

        /// @brief Runs run_unscratched_product on the host CPU queue into a counting store.
        class Medium_RunUnscratchedProduct : public HostDeviceTest
        {
            protected:
                /** @brief Runs plan over the product of a_ and b_. */
                [[nodiscard]] Written run(const ProductPlan& plan) const
                {
                    const SharedArray<double> a(queue(), a_);
                    const SharedArray<double> b(queue(), b_);
                    SharedArray<double> c(queue(), std::vector<double>(K_ELEMENTS, 0.0));
                    SharedArray<unsigned> calls(queue(), std::vector<unsigned>(K_ELEMENTS, 0u));

                    Kernels::SYCL::run_unscratched_product<double>(
                        queue(), plan, K_M, K_N, K_K, a.get(), OperandAccess{K_K, 1, false}, 0,
                        b.get(), OperandAccess{K_N, 1, false}, 0, c.get(), 0, 1, {},
                        Kernels::SYCL::Detail::MemoryStore<double>(K_N, calls.get(), K_M))
                        .wait();

                    return Written{c.values(), calls.values()};
                }

                /** @brief Returns the product of a_ and b_ from the host reference. */
                [[nodiscard]] std::vector<double> reference_product() const
                {
                    std::vector<double> c(K_ELEMENTS);
                    Kernels::Reference::gemm_accessed<double>(
                        K_M, K_N, K_K, 1.0, a_.data(), OperandAccess{K_K, 1, false}, b_.data(),
                        OperandAccess{K_N, 1, false}, 0.0, c.data(), OperandAccess{K_N, 1, false});
                    return c;
                }

            private:
                /// @brief The left factor, K_M x K_K.
                std::vector<double> a_ = small_integers<double>(K_M * K_K, 1);

                /// @brief The right factor, K_K x K_N.
                std::vector<double> b_ = small_integers<double>(K_K * K_N, 2);
        };

        TEST_F(Medium_RunUnscratchedProduct, ANoLocalPlanStoresEachReferenceSumOnce)
        {
            const Written written = run(ProductPlan{});

            EXPECT_EQ(written.c, reference_product());
            EXPECT_EQ(written.calls, std::vector<unsigned>(K_ELEMENTS, 1u));
        }

        TEST_F(Medium_RunUnscratchedProduct, ATiledPlanStoresEachReferenceSumOnce)
        {
            using Shape = Kernels::GemmTile<double, GemmTileRole::Balanced>;
            if (!Device::hosts_local_tile(Device::profile_for(queue()),
                                          {Shape::local_mem_bytes(),
                                           static_cast<std::size_t>(Shape::K_WG_ITEMS)}))
            {
                GTEST_SKIP() << "the CPU device cannot host the Balanced work-group";
            }
            ProductPlan plan;
            plan.kind = ProductPlan::Kind::Tiled;
            plan.role = GemmTileRole::Balanced;

            const Written written = run(plan);

            EXPECT_EQ(written.c, reference_product());
            EXPECT_EQ(written.calls, std::vector<unsigned>(K_ELEMENTS, 1u));
        }
    } // namespace Test
} // namespace SushiBLAS
