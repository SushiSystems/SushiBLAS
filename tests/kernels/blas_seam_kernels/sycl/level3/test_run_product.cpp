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
#include <cstring>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/host_device/held_event.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/packed_product_harness/packed_product_harness.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_depth_slice_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/packed_product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_strategy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/plan_product.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/stream_k_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/reference/level3/gemm.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>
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

        namespace
        {
            /** @brief Returns the profile of an RTX 3080 Ti: 80 units, 48 KiB of local memory. */
            [[nodiscard]] Device::Profile sm_86()
            {
                Device::Profile p = narrow_gpu();
                p.architecture = Device::Architecture::NvidiaSm86;
                p.compute_units = 80;
                p.max_work_group_size = 1024;
                p.sub_group_size = 32;
                return p;
            }
        } // namespace

        /** @brief Holds the extents of a reduced analogue of one convolution product. */
        struct TileSliceShape
        {
            int64_t m;
            int64_t n;
            int64_t k;
        };

        /// @brief Runs run_product on the plan plan_product draws for an RTX 3080 Ti, on the host CPU queue.
        class Medium_RunProductTileSlices : public HostDeviceTest,
                                            public ::testing::WithParamInterface<TileSliceShape>
        {
            protected:
                /** @brief Returns whether the host CPU queue hosts the work-group of role for double. */
                [[nodiscard]] static bool hosts_tile_of(GemmTileRole role)
                {
                    return Kernels::visit_gemm_tile<double>(role, [](auto tile)
                    {
                        using Shape = typename decltype(tile)::Shape;
                        return Device::hosts_local_tile(Device::profile_for(queue()),
                                                        {Shape::local_mem_bytes(),
                                                         static_cast<std::size_t>(Shape::K_WG_ITEMS)});
                    });
                }

                /** @brief Runs plan over the m x n x k product of a and b and returns C. */
                [[nodiscard]] std::vector<double> run_sliced(const ProductPlan& plan,
                                                             const TileSliceShape& shape,
                                                             const SharedArray<double>& a,
                                                             const SharedArray<double>& b)
                {
                    SharedArray<double> c(queue(), std::vector<double>(
                                                       static_cast<std::size_t>(shape.m * shape.n),
                                                       K_UNTOUCHED));
                    SharedArray<std::byte> scratch(queue(), plan.scratch_bytes);

                    Kernels::SYCL::run_product<double>(
                        queue(), plan, shape.m, shape.n, shape.k, a.get(),
                        Kernels::OperandAccess{shape.k, 1, false}, 0, b.get(),
                        Kernels::OperandAccess{shape.n, 1, false}, 0, c.get(), 0, 1,
                        scratch.get(), {}, FullStore(shape.n))
                        .wait();

                    return c.values();
                }
        };

        TEST_P(Medium_RunProductTileSlices, ATileCutInDepthGivesTheReferenceProductTwiceAlike)
        {
            const TileSliceShape shape = GetParam();
            const ProductPlan plan = Kernels::plan_product<double>(
                sm_86(), Kernels::ProductProblem{shape.m, shape.n, shape.k, 1, {}},
                Kernels::OperandTraits{}, Kernels::OperandTraits{}, Kernels::StoreTraits{}, true,
                "", Kernels::GemmStrategy::automatic());
            ASSERT_EQ(plan.kind, Kind::DepthSliced);
            ASSERT_GE(plan.slices.slices, 2);
            ASSERT_LE(plan.slices.slices, Kernels::K_MAX_DEPTH_SLICES);
            if (!hosts_tile_of(plan.slices.role))
            {
                GTEST_SKIP() << "the CPU device cannot host the "
                             << Kernels::to_string(plan.slices.role) << " work-group";
            }
            const std::vector<double> a_values = small_integers<double>(shape.m * shape.k, 1);
            const std::vector<double> b_values = small_integers<double>(shape.k * shape.n, 2);
            std::vector<double> want(static_cast<std::size_t>(shape.m * shape.n), 0.0);
            Kernels::Reference::gemm<double>(Core::Layout::RowMajor, Core::Transpose::NoTrans,
                                             Core::Transpose::NoTrans, shape.m, shape.n, shape.k,
                                             1.0, a_values.data(), shape.k, 0, b_values.data(),
                                             shape.n, 0, 0.0, want.data(), shape.n, 0, 1);
            const SharedArray<double> a(queue(), a_values);
            const SharedArray<double> b(queue(), b_values);

            const std::vector<double> first = run_sliced(plan, shape, a, b);
            const std::vector<double> second = run_sliced(plan, shape, a, b);

            // Every product and sum is a small integer, so the reference's order gives the same bits.
            EXPECT_EQ(first, want);
            EXPECT_EQ(std::memcmp(first.data(), second.data(), first.size() * sizeof(double)), 0);
        }

        // Analogues of 256x1152x11552, 64x288x184832, 256x2304x2888, 512x2304x2888, 32x64x184832.
        INSTANTIATE_TEST_SUITE_P(, Medium_RunProductTileSlices,
                                 ::testing::Values(TileSliceShape{64, 320, 1536},
                                                   TileSliceShape{16, 72, 4096},
                                                   TileSliceShape{64, 576, 768},
                                                   TileSliceShape{128, 576, 768},
                                                   TileSliceShape{16, 32, 4096}));

        namespace
        {
            /// @brief Rows of C of the shared product: part of one Large block.
            constexpr int64_t K_SHARED_M = 64;

            /// @brief Columns of C of the shared product: three Large blocks.
            constexpr int64_t K_SHARED_N = 320;

            /// @brief The summed extent: 256 K tiles of 16 a block, enough for 80 workers.
            constexpr int64_t K_SHARED_K = 4096;
        } // namespace

        /// @brief Runs run_product on a FLOAT32 stream-K plan on the host CPU queue.
        class Medium_RunProductStreamK : public HostDeviceTest
        {
            protected:
                /** @brief Returns whether the host CPU queue hosts the float work-group of role. */
                [[nodiscard]] static bool hosts_float_tile_of(GemmTileRole role)
                {
                    return Kernels::visit_gemm_tile<float>(role, [](auto tile)
                    {
                        using Shape = typename decltype(tile)::Shape;
                        const auto items = static_cast<std::size_t>(Shape::K_WG_ITEMS);
                        return Device::hosts_local_tile(Device::profile_for(queue()),
                                                        {Shape::local_mem_bytes(), items});
                    });
                }

                /** @brief Returns the stream-K plan of the shared product with its depth slices. */
                [[nodiscard]] static ProductPlan shared_plan()
                {
                    Device::Profile folding = sm_86();
                    folding.supports_device_scope_fold = true;
                    ProductPlan plan;
                    plan.kind = Kind::StreamK;
                    plan.role = GemmTileRole::Large;
                    plan.stream_k = Kernels::plan_stream_k(
                        folding, K_SHARED_M, K_SHARED_N, K_SHARED_K, 1,
                        Kernels::gemm_tile_traits<float>()[static_cast<std::size_t>(
                            GemmTileRole::Large)],
                        sizeof(float));
                    plan.slices = Kernels::plan_gemm_depth_slices<float>(
                        sm_86(), K_SHARED_M, K_SHARED_N, K_SHARED_K, 1, "");
                    plan.scratch_bytes =
                        std::max(plan.stream_k.scratch_bytes, plan.slices.scratch_bytes);
                    return plan;
                }
        };

        TEST_F(Medium_RunProductStreamK, APlanRunWithoutTicketCellsGivesTheProductOfItsSlices)
        {
            const ProductPlan plan = shared_plan();
            ASSERT_TRUE(plan.stream_k.runs());
            ASSERT_GE(plan.slices.slices, 2);
            if (!hosts_float_tile_of(plan.slices.role))
            {
                GTEST_SKIP() << "the CPU device cannot host the "
                             << Kernels::to_string(plan.slices.role) << " work-group";
            }
            const std::vector<float> a_values =
                small_integers<float>(K_SHARED_M * K_SHARED_K, 1);
            const std::vector<float> b_values =
                small_integers<float>(K_SHARED_K * K_SHARED_N, 2);
            std::vector<float> want(static_cast<std::size_t>(K_SHARED_M * K_SHARED_N), 0.0F);
            Kernels::Reference::gemm<float>(Core::Layout::RowMajor, Core::Transpose::NoTrans,
                                            Core::Transpose::NoTrans, K_SHARED_M, K_SHARED_N,
                                            K_SHARED_K, 1.0F, a_values.data(), K_SHARED_K, 0,
                                            b_values.data(), K_SHARED_N, 0, 0.0F, want.data(),
                                            K_SHARED_N, 0, 1);
            const SharedArray<float> a(queue(), a_values);
            const SharedArray<float> b(queue(), b_values);
            SharedArray<float> c(queue(), std::vector<float>(want.size(), -1000.0F));
            SharedArray<std::byte> scratch(queue(), plan.scratch_bytes);

            Kernels::SYCL::run_product<float>(
                queue(), plan, K_SHARED_M, K_SHARED_N, K_SHARED_K, a.get(),
                Kernels::OperandAccess{K_SHARED_K, 1, false}, 0, b.get(),
                Kernels::OperandAccess{K_SHARED_N, 1, false}, 0, c.get(), 0, 1, scratch.get(), {},
                Kernels::SYCL::Detail::GemmStore<float, Kernels::GemmIdentityEpilogue>(
                    1.0F, 0.0F, Kernels::OperandAccess{K_SHARED_N, 1, false},
                    Kernels::GemmIdentityEpilogue{}))
                .wait();

            // Every product and sum is a small integer, so any order of the sum gives these bits.
            EXPECT_EQ(c.values(), want);
        }

        namespace
        {
            /// @brief The entries of the batch: one more than a CUDA grid takes groups on its first axis.
            constexpr int64_t K_ENTRIES = 65536;

            /// @brief The rows, the columns and the depth of an entry.
            constexpr int64_t K_SIDE = 4;

            /** @brief Returns a plan of kind in the Balanced shape. */
            [[nodiscard]] ProductPlan plan_of(Kind kind)
            {
                ProductPlan plan;
                plan.kind = kind;
                plan.role = GemmTileRole::Balanced;
                return plan;
            }

            /** @brief Expects a batch of K_ENTRIES products run on queue by a plan of kind to be the reference's. */
            void expect_the_reference_batch(sycl::queue& queue, Kind kind)
            {
                constexpr int64_t K_ELEMENTS = K_SIDE * K_SIDE;
                const std::vector<float> a_values = small_integers<float>(K_ENTRIES * K_ELEMENTS, 1);
                const std::vector<float> b_values = small_integers<float>(K_ENTRIES * K_ELEMENTS, 2);
                std::vector<float> want(a_values.size(), 0.0F);
                Kernels::Reference::gemm<float>(
                    Core::Layout::RowMajor, Core::Transpose::NoTrans, Core::Transpose::NoTrans,
                    K_SIDE, K_SIDE, K_SIDE, 1.0F, a_values.data(), K_SIDE, K_ELEMENTS,
                    b_values.data(), K_SIDE, K_ELEMENTS, 0.0F, want.data(), K_SIDE, K_ELEMENTS,
                    K_ENTRIES);
                const SharedArray<float> a(queue, a_values);
                const SharedArray<float> b(queue, b_values);
                SharedArray<float> c(queue, std::vector<float>(want.size(), -1000.0F));
                const Kernels::OperandAccess rows{K_SIDE, 1, false};

                Kernels::SYCL::run_unscratched_product<float>(
                    queue, plan_of(kind), K_SIDE, K_SIDE, K_SIDE, a.get(), rows, K_ELEMENTS,
                    b.get(), rows, K_ELEMENTS, c.get(), K_ELEMENTS, K_ENTRIES, {},
                    Kernels::SYCL::Detail::GemmStore<float, Kernels::GemmIdentityEpilogue>(
                        1.0F, 0.0F, rows, Kernels::GemmIdentityEpilogue{}))
                    .wait();

                // Every product and sum is a small integer, so any order of the sum gives these bits.
                EXPECT_TRUE(c.values() == want);
            }
        } // namespace

        TEST_F(Medium_RunProduct, ANoLocalBatchPastTheOuterAxisGivesTheReferenceProducts)
        {
            expect_the_reference_batch(queue(), Kind::NoLocal);
        }

        TEST(Large_RunProduct, ANoLocalBatchPastTheOuterAxisGivesTheReferenceProducts)
        {
            expect_the_reference_batch(TestEnvironment::queue(), Kind::NoLocal);
        }

        TEST(Large_RunProduct, ATiledBatchPastTheOuterAxisGivesTheReferenceProducts)
        {
            expect_the_reference_batch(TestEnvironment::queue(), Kind::Tiled);
        }

        TEST_F(Medium_RunProduct, AProductOfNoEntryWaitsForItsDependencies)
        {
            HeldEvent held(queue());

            sycl::event product = Kernels::SYCL::run_product<double>(
                queue(), tiled_plan(), K_M, K_N, K_K, nullptr, Kernels::OperandAccess{K_K, 1, false},
                0, nullptr, Kernels::OperandAccess{K_N, 1, false}, 0, nullptr, 0, 0, nullptr,
                {held.event()}, FullStore(K_N));
            const bool complete_before = is_complete(product);
            held.release();
            product.wait();

            EXPECT_FALSE(complete_before);
            EXPECT_TRUE(is_complete(held.event()));
        }
    } // namespace Test
} // namespace SushiBLAS
