/**************************************************************************/
/* test_gemm_stream_k.cpp                                                 */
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
 * @file test_gemm_stream_k.cpp
 * @brief Tests the stream-K launch of the fast FLOAT32 tile against an exact product.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/group_tickets.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/stream_k_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_stream_k.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::GemmTileRole;
            using Kernels::StreamKPlan;
            using LargeFloat = Kernels::GemmTile<float, GemmTileRole::Large>;

            /// @brief Rows of C: one whole 128-row block and an edge.
            constexpr int64_t K_M = 200;

            /// @brief Columns of C: one whole 128-column block and an edge, in whole vectors.
            constexpr int64_t K_N = 152;

            /// @brief The summed extent: six whole K tiles of 16 and one of 4.
            constexpr int64_t K_K = 100;

            /// @brief Products in the batch, so eight tiles of seven K tiles in all.
            constexpr int64_t K_BATCH = 2;

            /** @brief Returns a small integer, so every sum below is exact in float. */
            [[nodiscard]] float integer_at(int64_t i, int64_t salt)
            {
                return static_cast<float>((i * 7 + salt) % 5 - 2);
            }

            /** @brief Returns a sevenths fraction, so the sums below round. */
            [[nodiscard]] float fraction_at(int64_t i, int64_t salt)
            {
                return static_cast<float>((i * 7 + salt) % 13) / 7.0F;
            }

            /** @brief Returns @p count values of @p value_at for @p salt. */
            template<typename ValueAt>
            [[nodiscard]] std::vector<float> values(int64_t count, int64_t salt, ValueAt value_at)
            {
                std::vector<float> out(static_cast<std::size_t>(count));
                for (int64_t i = 0; i < count; ++i)
                    out[static_cast<std::size_t>(i)] = value_at(i, salt);
                return out;
            }

            /** @brief Holds the row-major batches of A, B and C of one product. */
            struct Operands
            {
                std::vector<float> a; /**< K_BATCH matrices of K_M x K_K. */
                std::vector<float> b; /**< K_BATCH matrices of K_K x K_N. */
                std::vector<float> c; /**< K_BATCH matrices of K_M x K_N. */
            };

            /** @brief Returns the operands @p value_at fills. */
            template<typename ValueAt>
            [[nodiscard]] Operands operands_of(ValueAt value_at)
            {
                return Operands{values(K_BATCH * K_M * K_K, 1, value_at),
                                values(K_BATCH * K_K * K_N, 3, value_at),
                                values(K_BATCH * K_M * K_N, 2, value_at)};
            }

            /** @brief Returns `2 * A * B - C` of integer operands by a triple loop in double. */
            [[nodiscard]] std::vector<float> naive_product(const Operands& in)
            {
                std::vector<float> out(in.c.size());
                for (int64_t e = 0; e < K_BATCH; ++e)
                    for (int64_t r = 0; r < K_M; ++r)
                        for (int64_t col = 0; col < K_N; ++col)
                        {
                            const float* a_row = in.a.data() + (e * K_M + r) * K_K;
                            const float* b_col = in.b.data() + e * K_K * K_N + col;
                            double sum = 0.0;
                            for (int64_t p = 0; p < K_K; ++p)
                                sum += static_cast<double>(a_row[p]) * b_col[p * K_N];
                            const auto at = static_cast<std::size_t>((e * K_M + r) * K_N + col);
                            out[at] = static_cast<float>(2.0 * sum - in.c[at]);
                        }
                return out;
            }

            /** @brief Returns the plan of @p workers workers on the Large FLOAT32 tile. */
            [[nodiscard]] StreamKPlan plan_of(int64_t workers)
            {
                StreamKPlan plan;
                plan.workers = workers;
                plan.role = GemmTileRole::Large;
                plan.tile_bytes =
                    static_cast<std::size_t>(LargeFloat::K_BLOCK_M * LargeFloat::K_BLOCK_N) *
                    sizeof(float);
                plan.scratch_bytes = plan.cells_offset() +
                                     Launch::group_ticket_bytes(static_cast<std::size_t>(workers));
                return plan;
            }

            /** @brief Holds the device memory of one stream-K product and runs it. */
            class StreamKProduct final
            {
                public:
                    /** @brief Copies @p in to the device and leases the scratch of @p plan. */
                    StreamKProduct(sycl::queue& queue, const StreamKPlan& plan, const Operands& in)
                        : queue_(queue), plan_(plan), c_initial_(in.c), a_(queue, in.a),
                          b_(queue, in.b), c_(queue, in.c),
                          scratch_(queue, std::vector<float>(plan.scratch_bytes / 4 + 4, 0.0F)),
                          counter_(queue, std::vector<std::uint32_t>(1, 0U))
                    {

                    }

                    /** @brief Returns `2 * A * B - C` from the launch, or nothing if none ran. */
                    [[nodiscard]] std::optional<std::vector<float>> run()
                    {
                        std::copy(c_initial_.begin(), c_initial_.end(), c_.get());
                        const Kernels::OperandAccess a_access{K_K, 1, false};
                        const Kernels::OperandAccess b_access{K_N, 1, false};
                        const Kernels::OperandAccess c_access{K_N, 1, false};
                        std::optional<sycl::event> done =
                            Kernels::SYCL::Detail::gemm_stream_k_shaped<LargeFloat>(
                                queue_, plan_, K_M, K_N, K_K, a_.get(), a_access, K_M * K_K,
                                b_.get(), b_access, K_K * K_N, c_.get(), K_M * K_N, K_BATCH,
                                scratch_.get(), counter_.get(), {},
                                Kernels::SYCL::Detail::GemmStore<float,
                                                                 Kernels::GemmIdentityEpilogue>(
                                    2.0F, -1.0F, c_access, Kernels::GemmIdentityEpilogue{}));
                        if (!done)
                            return std::nullopt;
                        done->wait();
                        return std::vector<float>(c_.get(), c_.get() + c_initial_.size());
                    }

                private:
                    sycl::queue& queue_;             ///< The queue the launch runs on.
                    StreamKPlan plan_;               ///< The workers and scratch of the launch.
                    std::vector<float> c_initial_;   ///< C before the product, restored each run.
                    SharedArray<float> a_;           ///< The A batches.
                    SharedArray<float> b_;           ///< The B batches.
                    SharedArray<float> c_;           ///< The C batches.
                    SharedArray<float> scratch_;     ///< The partial tiles and ticket cells.
                    SharedArray<std::uint32_t> counter_; ///< The ticket counter, zero at a start.
            };
        } // namespace

        /** @brief Runs the stream-K launch on one, three or seven workers over eight tiles. */
        class Medium_GemmStreamK : public ::testing::TestWithParam<int64_t>
        {

        };

        TEST_P(Medium_GemmStreamK, SharedAndWholeTilesGiveTheIntegerProduct)
        {
            const Operands in = operands_of(integer_at);
            StreamKProduct product(TestEnvironment::queue(), plan_of(GetParam()), in);

            const std::optional<std::vector<float>> got = product.run();
            if (!got)
            {
                GTEST_SKIP() << "the device runs no stream-K launch of the Large tile";
            }

            EXPECT_EQ(*got, naive_product(in));
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_GemmStreamK, ::testing::Values(1, 3, 7));

        TEST(Medium_GemmStreamKCells, ASecondLaunchOnTheSameCellsGivesTheProductAgain)
        {
            const Operands in = operands_of(integer_at);
            StreamKProduct product(TestEnvironment::queue(), plan_of(7), in);
            if (!product.run())
            {
                GTEST_SKIP() << "the device runs no stream-K launch of the Large tile";
            }

            const std::optional<std::vector<float>> again = product.run();

            ASSERT_TRUE(again.has_value());
            EXPECT_EQ(*again, naive_product(in));
        }

        TEST(Medium_GemmStreamKCells, TwoLaunchesOfFractionsGiveTheSameBits)
        {
            StreamKProduct product(TestEnvironment::queue(), plan_of(7), operands_of(fraction_at));
            const std::optional<std::vector<float>> first = product.run();
            if (!first)
            {
                GTEST_SKIP() << "the device runs no stream-K launch of the Large tile";
            }

            const std::optional<std::vector<float>> second = product.run();

            ASSERT_TRUE(second.has_value());
            EXPECT_EQ(*second, *first);
        }
    } // namespace Test
} // namespace SushiBLAS
