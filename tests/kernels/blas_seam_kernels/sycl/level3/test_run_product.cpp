/**************************************************************************/
/* test_run_product.cpp                                                   */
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
 * @file test_run_product.cpp
 * @brief Tests that run_product launches the kernel each ProductPlan kind names and gets the hand-summed product, and that a triangle store keeps its triangle.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/packed_product_harness/packed_product_harness.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_depth_slice_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/packed_product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/run_product.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::GemmTileRole;
            using Kernels::ProductPlan;
            using Kind = Kernels::ProductPlan::Kind;

            /// @brief Rows of C: one block of the smaller shapes and an edge.
            constexpr int64_t K_M = 29;

            /// @brief Columns of C.
            constexpr int64_t K_N = 31;

            /// @brief The summed extent: three slices of 48, the last one of 4, and deep enough for a split of four work-items.
            constexpr int64_t K_K = 100;

            /// @brief The value C holds before a run, which a store that skips an element leaves.
            constexpr double K_UNTOUCHED = -1000.0;

            /** @brief Writes every sum it receives into a row-major C and declares that it writes every block. */
            class FullStore final
            {
                public:
                    /** @brief Declares that every block of C is written. */
                    static constexpr bool K_WRITES_EVERY_BLOCK = true;

                    /** @brief Binds the store to a C of width columns. */
                    explicit FullStore(int64_t width) noexcept
                        : width_(width)
                    {

                    }

                    /** @brief Returns true: every block is wanted. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE bool wants(int64_t, int64_t, int64_t,
                                                                     int64_t) const noexcept
                    {
                        return true;
                    }

                    /** @brief Writes sum at (row, col). */
                    SUSHIBLAS_ALWAYS_INLINE void operator()(double* c, int64_t row, int64_t col,
                                                           double sum) const
                    {
                        c[row * width_ + col] = sum;
                    }

                private:
                    /// @brief Columns of C.
                    int64_t width_;
            };

            /** @brief Writes the sums on and above the diagonal of a row-major C and skips the blocks below it. */
            class UpperTriangleStore final
            {
                public:
                    /** @brief Binds the store to a C of width columns. */
                    explicit UpperTriangleStore(int64_t width) noexcept
                        : width_(width)
                    {

                    }

                    /** @brief Returns whether the block holds an element on or above the diagonal. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE bool wants(int64_t row0, int64_t,
                                                                     int64_t col0,
                                                                     int64_t cols) const noexcept
                    {
                        return col0 + cols - 1 >= row0;
                    }

                    /** @brief Writes sum at (row, col) when col is not left of row. */
                    SUSHIBLAS_ALWAYS_INLINE void operator()(double* c, int64_t row, int64_t col,
                                                           double sum) const
                    {
                        if (col < row)
                            return;
                        c[row * width_ + col] = sum;
                    }

                private:
                    /// @brief Columns of C.
                    int64_t width_;
            };

            /** @brief Returns the row-major product of the m x K_K and K_K x n matrices a run draws, by a triple loop. */
            [[nodiscard]] std::vector<double> hand_product(int64_t m, int64_t n)
            {
                const std::vector<double> a = small_integers<double>(m * K_K, 1);
                const std::vector<double> b = small_integers<double>(K_K * n, 2);
                std::vector<double> out(static_cast<std::size_t>(m * n));
                for (int64_t r = 0; r < m; ++r)
                    for (int64_t col = 0; col < n; ++col)
                    {
                        double sum = 0.0;
                        for (int64_t p = 0; p < K_K; ++p)
                            sum += a[static_cast<std::size_t>(r * K_K + p)] *
                                   b[static_cast<std::size_t>(p * n + col)];
                        out[static_cast<std::size_t>(r * n + col)] = sum;
                    }
                return out;
            }

            /** @brief Returns the matrix whose elements on and above the diagonal are product's and the others fill. */
            [[nodiscard]] std::vector<double> keep_upper_triangle(const std::vector<double>& product,
                                                                  int64_t n, double fill)
            {
                std::vector<double> out(product.size(), fill);
                for (int64_t r = 0; r < n; ++r)
                    for (int64_t col = r; col < n; ++col)
                        out[static_cast<std::size_t>(r * n + col)] =
                            product[static_cast<std::size_t>(r * n + col)];
                return out;
            }

            /** @brief Returns a GPU profile whose largest group is four work-items, so a split of K_K steps has a width. */
            [[nodiscard]] Device::Profile narrow_gpu()
            {
                Device::Profile p;
                p.is_cpu = false;
                p.has_dedicated_local_memory = true;
                p.compute_units = 100;
                p.local_mem_bytes = 48 * 1024;
                p.local_mem_per_compute_unit = 100 * 1024;
                p.max_work_group_size = 4;
                p.sub_group_size = 1;
                return p;
            }
        } // namespace

        /// @brief Runs run_product on the host CPU queue.
        class Medium_RunProduct : public HostDeviceTest
        {
            protected:
                /** @brief Returns whether the host CPU queue hosts the Balanced work-group of double. */
                [[nodiscard]] static bool hosts_balanced_tile()
                {
                    using Shape = Kernels::GemmTile<double, GemmTileRole::Balanced>;
                    return Device::hosts_local_tile(Device::profile_for(queue()),
                                                    {Shape::local_mem_bytes(),
                                                     static_cast<std::size_t>(Shape::K_WG_ITEMS)});
                }

                /** @brief Returns the plan of one Tiled launch in the Balanced shape. */
                [[nodiscard]] static ProductPlan tiled_plan()
                {
                    ProductPlan plan;
                    plan.kind = Kind::Tiled;
                    plan.role = GemmTileRole::Balanced;
                    return plan;
                }

                /** @brief Runs plan over the m x n product of the matrices small_integers draws and returns C, which held fill. */
                template<typename Store>
                [[nodiscard]] std::vector<double> run(const ProductPlan& plan, int64_t m, int64_t n,
                                                      double fill, const Store& store)
                {
                    const SharedArray<double> a(queue(), small_integers<double>(m * K_K, 1));
                    const SharedArray<double> b(queue(), small_integers<double>(K_K * n, 2));
                    SharedArray<double> c(queue(), std::vector<double>(
                                                       static_cast<std::size_t>(m * n), fill));
                    SharedArray<std::byte> scratch(queue(), std::max(plan.scratch_bytes,
                                                                     std::size_t{1}));

                    Kernels::SYCL::run_product<double>(
                        queue(), plan, m, n, K_K, a.get(), Kernels::OperandAccess{K_K, 1, false}, 0,
                        b.get(), Kernels::OperandAccess{n, 1, false}, 0, c.get(), 0, 1,
                        scratch.get(), {}, store)
                        .wait();

                    return c.values();
                }
        };

        TEST_F(Medium_RunProduct, ANoLocalPlanGivesTheHandSummedProduct)
        {
            const ProductPlan plan;

            EXPECT_EQ(run(plan, K_M, K_N, 0.0, FullStore(K_N)), hand_product(K_M, K_N));
        }

        TEST_F(Medium_RunProduct, ATiledPlanGivesTheHandSummedProduct)
        {
            if (!hosts_balanced_tile())
            {
                GTEST_SKIP() << "the CPU device cannot host the Balanced work-group";
            }

            EXPECT_EQ(run(tiled_plan(), K_M, K_N, 0.0, FullStore(K_N)), hand_product(K_M, K_N));
        }

        TEST_F(Medium_RunProduct, APackedPlanGivesTheHandSummedProduct)
        {
            ProductPlan plan;
            plan.kind = Kind::Packed;
            plan.packed = Kernels::plan_packed_blocks<double>(ragged_blocking<double>(), 4, K_M,
                                                              K_N, K_K, 1);
            plan.scratch_bytes = plan.packed.scratch_bytes;
            ASSERT_GT(plan.packed.blocks, 0);

            EXPECT_EQ(run(plan, K_M, K_N, 0.0, FullStore(K_N)), hand_product(K_M, K_N));
        }

        TEST_F(Medium_RunProduct, ADepthSlicedPlanOfThreeSlicesGivesTheHandSummedProduct)
        {
            if (!hosts_balanced_tile())
            {
                GTEST_SKIP() << "the CPU device cannot host the Balanced work-group";
            }
            ProductPlan plan;
            plan.kind = Kind::DepthSliced;
            plan.slices = Kernels::GemmDepthSlicePlan{
                3, 48, static_cast<std::size_t>(3 * K_M * K_N) * sizeof(double),
                GemmTileRole::Balanced};
            plan.scratch_bytes = plan.slices.scratch_bytes;

            EXPECT_EQ(run(plan, K_M, K_N, 0.0, FullStore(K_N)), hand_product(K_M, K_N));
        }

        TEST_F(Medium_RunProduct, ADepthSplitPlanOfFourWorkItemsGivesTheHandSummedProduct)
        {
            ProductPlan plan;
            plan.kind = Kind::DepthSplit;
            plan.split = Kernels::plan_depth_split<double>(
                narrow_gpu(), K_M, K_N, K_K, 1, false,
                Kernels::gemm_tile_traits_of<double, GemmTileRole::Balanced>());
            ASSERT_EQ(plan.split.width, std::size_t{4});

            EXPECT_EQ(run(plan, K_M, K_N, 0.0, FullStore(K_N)), hand_product(K_M, K_N));
        }

        TEST_F(Medium_RunProduct, ANoLocalProductIntoATriangleStoreWritesOnlyItsTriangle)
        {
            const ProductPlan plan;

            const std::vector<double> c = run(plan, K_M, K_M, K_UNTOUCHED, UpperTriangleStore(K_M));

            EXPECT_EQ(c, keep_upper_triangle(hand_product(K_M, K_M), K_M, K_UNTOUCHED));
        }

        TEST_F(Medium_RunProduct, ATiledProductIntoATriangleStoreWritesOnlyItsTriangle)
        {
            if (!hosts_balanced_tile())
            {
                GTEST_SKIP() << "the CPU device cannot host the Balanced work-group";
            }

            const std::vector<double> c =
                run(tiled_plan(), K_M, K_M, K_UNTOUCHED, UpperTriangleStore(K_M));

            EXPECT_EQ(c, keep_upper_triangle(hand_product(K_M, K_M), K_M, K_UNTOUCHED));
        }
    } // namespace Test
} // namespace SushiBLAS
