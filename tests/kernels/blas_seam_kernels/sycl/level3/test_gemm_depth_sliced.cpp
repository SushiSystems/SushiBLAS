/**************************************************************************/
/* test_gemm_depth_sliced.cpp                                             */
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
 * @file test_gemm_depth_sliced.cpp
 * @brief Tests the depth-sliced GEMM and its fold on the host CPU queue.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>

#include <SushiBLAS/blas_seam_kernels/extent_index.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_depth_slice_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/reference/level3/gemm.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_depth_sliced.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::GemmTileRole;

            /// @brief Rows of C: one whole 64-row tile and an edge.
            constexpr int64_t K_M = 70;

            /// @brief Columns of C: an edge tile alone.
            constexpr int64_t K_N = 45;

            /// @brief The summed extent: three slices of 48, the last one of 4.
            constexpr int64_t K_K = 100;

            /// @brief K-steps per slice, three whole K tiles.
            constexpr int64_t K_SLICE_DEPTH = 48;

            /// @brief Products in the batch.
            constexpr int64_t K_BATCH = 2;

            /// @brief The partial sums a fold case adds, per element: one large, one small, one large and opposite.
            constexpr float K_FOLD_TERMS[3] = {1.0e8F, 1.0F, -1.0e8F};

            /** @brief Returns a small integer, so every sum below is exact in double. */
            [[nodiscard]] double pattern(int64_t i, int64_t salt)
            {
                return static_cast<double>((i * 7 + salt) % 5 - 2);
            }

            /** @brief Owns one shared allocation of T on a queue. */
            template<typename T>
            class SharedArray final
            {
                public:
                    /** @brief Allocates count elements shared with the device of q. */
                    SharedArray(sycl::queue& q, std::size_t count)
                        : queue_(q), data_(sycl::malloc_shared<T>(count, q))
                    {

                    }

                    SharedArray(const SharedArray&) = delete;
                    SharedArray& operator=(const SharedArray&) = delete;
                    SharedArray(SharedArray&&) = delete;
                    SharedArray& operator=(SharedArray&&) = delete;

                    /** @brief Frees the allocation. */
                    ~SharedArray() { sycl::free(data_, queue_); }

                    /** @brief Returns the first element. */
                    [[nodiscard]] T* get() const noexcept { return data_; }

                private:
                    /// @brief The queue the allocation belongs to.
                    sycl::queue& queue_;
                    /// @brief The allocation.
                    T* data_;
            };

            /** @brief Fills count elements of p from the pattern of salt. */
            void fill_pattern(double* p, int64_t count, int64_t salt)
            {
                for (int64_t i = 0; i < count; ++i)
                    p[i] = pattern(i, salt);
            }

            /** @brief Returns `alpha * A * B + beta * C` of row-major batches by a triple loop. */
            [[nodiscard]] std::vector<double> naive_product(const double* a, const double* b,
                                                            const double* c, double alpha,
                                                            double beta)
            {
                std::vector<double> out(static_cast<std::size_t>(K_BATCH * K_M * K_N));
                for (int64_t e = 0; e < K_BATCH; ++e)
                    for (int64_t r = 0; r < K_M; ++r)
                        for (int64_t col = 0; col < K_N; ++col)
                        {
                            double sum = 0.0;
                            for (int64_t p = 0; p < K_K; ++p)
                                sum += a[(e * K_M + r) * K_K + p] * b[(e * K_K + p) * K_N + col];
                            const int64_t at = (e * K_M + r) * K_N + col;
                            out[static_cast<std::size_t>(at)] = alpha * sum + beta * c[at];
                        }
                return out;
            }

            /** @brief Returns the plan of three slices of K_SLICE_DEPTH that role sums. */
            [[nodiscard]] Kernels::GemmDepthSlicePlan three_slices_of(GemmTileRole role)
            {
                const int64_t slices = Kernels::Indexing::ceil_div(K_K, K_SLICE_DEPTH);
                const std::size_t partials = static_cast<std::size_t>(slices * K_BATCH * K_M * K_N);
                return Kernels::GemmDepthSlicePlan{slices, K_SLICE_DEPTH,
                                                   partials * sizeof(double), role};
            }
        } // namespace

        TEST(Small_GemmDepthSlicedRole, TheVisitorSeesTheShapeOfTheRoleOfThePlan)
        {
            const Kernels::GemmDepthSlicePlan compact{3, K_SLICE_DEPTH, 0, GemmTileRole::Compact};
            const Kernels::GemmDepthSlicePlan large{3, K_SLICE_DEPTH, 0, GemmTileRole::Large};
            const auto role_of = [](auto tile) { return decltype(tile)::K_ROLE; };

            EXPECT_EQ(Kernels::SYCL::Detail::visit_slice_tile<double>(compact, role_of),
                      GemmTileRole::Compact);
            EXPECT_EQ(Kernels::SYCL::Detail::visit_slice_tile<double>(large, role_of),
                      GemmTileRole::Large);
        }

        /** @brief Runs the depth-sliced GEMM on the host CPU queue. */
        class Medium_GemmDepthSliced : public HostDeviceTest
        {
            protected:
                /** @brief Returns whether the host CPU queue hosts the work-group of the role's shape. */
                template<GemmTileRole Role>
                [[nodiscard]] static bool hosts_double_tile()
                {
                    using Shape = Kernels::GemmTile<double, Role>;
                    return Device::hosts_local_tile(Device::profile_for(queue()),
                                                    {Shape::local_mem_bytes(),
                                                     static_cast<std::size_t>(Shape::K_WG_ITEMS)});
                }
        };

        TEST_F(Medium_GemmDepthSliced, ThreeSlicesFoldToTheRowMajorProductUnderAlphaAndBeta)
        {
            if (!hosts_double_tile<GemmTileRole::Balanced>())
            {
                GTEST_SKIP() << "the CPU device cannot host the Balanced work-group";
            }

            const int64_t str_a = K_M * K_K;
            const int64_t str_b = K_K * K_N;
            const int64_t str_c = K_M * K_N;
            const Kernels::GemmDepthSlicePlan plan = three_slices_of(GemmTileRole::Balanced);
            SharedArray<double> a(queue(), static_cast<std::size_t>(K_BATCH * str_a));
            SharedArray<double> b(queue(), static_cast<std::size_t>(K_BATCH * str_b));
            SharedArray<double> c(queue(), static_cast<std::size_t>(K_BATCH * str_c));
            SharedArray<double> scratch(queue(), plan.scratch_bytes / sizeof(double));
            fill_pattern(a.get(), K_BATCH * str_a, 1);
            fill_pattern(b.get(), K_BATCH * str_b, 3);
            fill_pattern(c.get(), K_BATCH * str_c, 2);
            const std::vector<double> want = naive_product(a.get(), b.get(), c.get(), 2.0, -1.0);

            const Device::SubmittedEvents submitted =
                Kernels::SYCL::Detail::gemm_depth_sliced<double>(
                queue(), plan, K_M, K_N, K_K, 2.0, a.get(), Kernels::OperandAccess{K_K, 1, false},
                str_a, b.get(), Kernels::OperandAccess{K_N, 1, false}, str_b, -1.0, c.get(),
                Kernels::OperandAccess{K_N, 1, false}, str_c, K_BATCH, scratch.get(), {},
                Kernels::GemmIdentityEpilogue{});
            submitted.wait();

            EXPECT_EQ(std::vector<double>(c.get(), c.get() + K_BATCH * str_c), want);
            // The slice kernel and the fold kernel, so a node is timed across both.
            EXPECT_EQ(submitted.events().size(), 2U);
        }

        TEST_F(Medium_GemmDepthSliced, ALargePlanOfThreeSlicesGivesTheBitsOfTheReferenceKernel)
        {
            if (!hosts_double_tile<GemmTileRole::Large>())
            {
                GTEST_SKIP() << "the CPU device cannot host the "
                             << Kernels::to_string(GemmTileRole::Large) << " work-group";
            }

            const int64_t str_a = K_M * K_K;
            const int64_t str_b = K_K * K_N;
            const int64_t str_c = K_M * K_N;
            const Kernels::GemmDepthSlicePlan plan = three_slices_of(GemmTileRole::Large);
            SharedArray<double> a(queue(), static_cast<std::size_t>(K_BATCH * str_a));
            SharedArray<double> b(queue(), static_cast<std::size_t>(K_BATCH * str_b));
            SharedArray<double> c(queue(), static_cast<std::size_t>(K_BATCH * str_c));
            SharedArray<double> scratch(queue(), plan.scratch_bytes / sizeof(double));
            fill_pattern(a.get(), K_BATCH * str_a, 1);
            fill_pattern(b.get(), K_BATCH * str_b, 3);
            fill_pattern(c.get(), K_BATCH * str_c, 2);
            std::vector<double> want(c.get(), c.get() + K_BATCH * str_c);
            Kernels::Reference::gemm<double>(Core::Layout::RowMajor, Core::Transpose::NoTrans,
                                             Core::Transpose::NoTrans, K_M, K_N, K_K, 2.0,
                                             a.get(), K_K, str_a, b.get(), K_N, str_b, -1.0,
                                             want.data(), K_N, str_c, K_BATCH);

            Kernels::SYCL::Detail::gemm_depth_sliced<double>(
                queue(), plan, K_M, K_N, K_K, 2.0, a.get(), Kernels::OperandAccess{K_K, 1, false},
                str_a, b.get(), Kernels::OperandAccess{K_N, 1, false}, str_b, -1.0, c.get(),
                Kernels::OperandAccess{K_N, 1, false}, str_c, K_BATCH, scratch.get(), {},
                Kernels::GemmIdentityEpilogue{}).wait();

            // Every product and sum is a small integer, so the bits do not depend on the order.
            EXPECT_EQ(std::memcmp(c.get(), want.data(), want.size() * sizeof(double)), 0);
        }

        TEST_F(Medium_GemmDepthSliced, TheFoldAddsTheSlicesInSliceOrder)
        {
            constexpr int64_t K_ROWS = 2;
            constexpr int64_t K_COLS = 3;
            constexpr int64_t K_SLICES = 3;
            constexpr int64_t K_ELEMENTS = K_ROWS * K_COLS;
            SharedArray<float> partials(queue(), static_cast<std::size_t>(K_SLICES * K_ELEMENTS));
            SharedArray<float> c(queue(), static_cast<std::size_t>(K_ELEMENTS));

            // Element e meets the terms in the order rotated by e, so each order is tried.
            std::vector<float> want(static_cast<std::size_t>(K_ELEMENTS));
            for (int64_t e = 0; e < K_ELEMENTS; ++e)
            {
                for (int64_t s = 0; s < K_SLICES; ++s)
                    partials.get()[s * K_ELEMENTS + e] = K_FOLD_TERMS[(s + e) % K_SLICES];

                float in_slice_order = K_FOLD_TERMS[e % K_SLICES];
                for (int64_t s = 1; s < K_SLICES; ++s)
                    in_slice_order = in_slice_order + K_FOLD_TERMS[(s + e) % K_SLICES];
                want[static_cast<std::size_t>(e)] = in_slice_order;
            }
            // Adding the first and the last term first gives 1, so the data does tell the orders apart.
            ASSERT_NE((K_FOLD_TERMS[0] + K_FOLD_TERMS[2]) + K_FOLD_TERMS[1], want[0]);

            Kernels::SYCL::Detail::fold_depth_slices<float>(
                queue(), K_SLICES, K_ROWS, K_COLS, partials.get(), 1.0F, 0.0F, c.get(),
                Kernels::OperandAccess{K_COLS, 1, false}, K_ELEMENTS, 1, {},
                Kernels::GemmIdentityEpilogue{}).wait();

            EXPECT_EQ(std::memcmp(c.get(), want.data(), want.size() * sizeof(float)), 0);
        }
    } // namespace Test
} // namespace SushiBLAS
